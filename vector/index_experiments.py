"""Offline-only Faiss experiments. Never selected by application providers.

Inputs are finite FP32 unit vectors; native inner product approximates original cosine.
Quantized reconstructions need not have unit norm, and native scores can exceed one.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Literal, TypedDict, cast

import faiss
import numpy as np
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

Matrix = NDArray[np.float32]
IndexKind = Literal["flat", "hnsw", "fp16", "sq8", "hnsw_sq8"]


class IndexResources(TypedDict):
    config: dict[str, Any]
    build_ms: float
    serialized_index_bytes: int
    retained_fp32_rerank_bytes: int
    index_plus_rerank_bytes: int
    reconstruction_rmse: float
    reconstruction_max_absolute_error: float
    not_process_peak_rss: bool


def unit_vectors(values: object) -> Matrix:
    matrix = np.asarray(values, dtype=np.float32)
    if (
        matrix.ndim != 2
        or not 1 <= matrix.shape[0] <= 20000
        or not 1 <= matrix.shape[1] <= 4096
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("vectors require a bounded nonempty finite matrix")
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero vectors are not cosine inputs")
    return np.ascontiguousarray(matrix / norms, dtype=np.float32)


def checked_units(values: Matrix) -> Matrix:
    matrix = np.asarray(values, dtype=np.float32)
    if (
        matrix.ndim != 2
        or not 1 <= matrix.shape[0] <= 20000
        or not 1 <= matrix.shape[1] <= 4096
        or not np.isfinite(matrix).all()
        or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError("expected a bounded finite FP32 unit-vector matrix")
    return np.ascontiguousarray(matrix)


@contextmanager
def native_threads(count: int = 1) -> Iterator[None]:
    if type(count) is not int or not 1 <= count <= 8:
        raise ValueError("invalid offline native thread count")
    previous = faiss.omp_get_max_threads()
    with threadpool_limits(limits=count):
        faiss.omp_set_num_threads(count)
        try:
            yield
        finally:
            faiss.omp_set_num_threads(previous)


@dataclass(frozen=True)
class IndexConfig:
    kind: IndexKind
    m: int = 16
    ef_construction: int = 80
    ef_search: int = 32
    seed: int = 20261220
    rerank_factor: int = 1

    def __post_init__(self) -> None:
        if (
            self.kind not in {"flat", "hnsw", "fp16", "sq8", "hnsw_sq8"}
            or type(self.m) is not int
            or not 4 <= self.m <= 64
            or type(self.ef_construction) is not int
            or not self.m <= self.ef_construction <= 512
            or type(self.ef_search) is not int
            or not 1 <= self.ef_search <= 512
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**31
            or type(self.rerank_factor) is not int
            or not 1 <= self.rerank_factor <= 8
            or (self.rerank_factor != 1 and self.kind not in {"sq8", "hnsw_sq8"})
        ):
            raise ValueError("invalid offline index configuration")

    @property
    def name(self) -> str:
        graph = (
            f"_m{self.m}_efc{self.ef_construction}_efs{self.ef_search}"
            if "hnsw" in self.kind
            else ""
        )
        suffix = f"_rerank{self.rerank_factor}x" if self.rerank_factor > 1 else ""
        return self.kind + graph + suffix


class ExperimentalIndex:
    def __init__(self, documents: Matrix, config: IndexConfig) -> None:
        documents = checked_units(documents)
        self.count, self.dimensions = documents.shape
        self.config = config
        started = perf_counter()
        # Faiss is untyped at this native boundary; public methods validate typed arrays.
        native = cast(Any, faiss)  # Two valid runtime APIs have incomplete 1.16.1 stubs.
        index: Any
        if config.kind == "flat":
            index = faiss.IndexFlatIP(self.dimensions)
        elif config.kind == "hnsw":
            index = faiss.IndexHNSWFlat(self.dimensions, config.m, faiss.METRIC_INNER_PRODUCT)
        elif config.kind == "hnsw_sq8":
            index = native.IndexHNSWSQ(
                self.dimensions, faiss.ScalarQuantizer.QT_8bit, config.m, faiss.METRIC_INNER_PRODUCT
            )
        else:
            quantizer = (
                faiss.ScalarQuantizer.QT_fp16
                if config.kind == "fp16"
                else faiss.ScalarQuantizer.QT_8bit
            )
            index = faiss.IndexScalarQuantizer(
                self.dimensions, quantizer, faiss.METRIC_INNER_PRODUCT
            )
        if "hnsw" in config.kind:
            index.hnsw.efConstruction = config.ef_construction
            index.hnsw.efSearch = config.ef_search
            index.hnsw.rng = native.RandomGenerator(config.seed)
        if not index.is_trained:
            index.train(documents)
        index.add(documents)
        self._native = index
        self._original = documents.copy() if config.rerank_factor > 1 else None
        self.build_ms = (perf_counter() - started) * 1000

    def search(self, queries: Matrix, k: int) -> tuple[NDArray[np.int64], Matrix]:
        queries = checked_units(queries)
        if (
            queries.shape[1] != self.dimensions
            or len(queries) > 512
            or type(k) is not int
            or not 1 <= k <= min(self.count, 128)
        ):
            raise ValueError("query dimensions or result count differ from the index")
        count = min(self.count, k * self.config.rerank_factor)
        if self._original is not None and len(queries) * count * self.dimensions * 4 > 64000000:
            raise ValueError("exact reranking temporary-matrix budget exceeded")
        scores, ids = self._native.search(queries, count)
        ids = np.asarray(ids, dtype=np.int64)
        scores = np.asarray(scores, dtype=np.float32)
        if (
            ids.shape != (len(queries), count)
            or scores.shape != ids.shape
            or np.any(ids < 0)
            or np.any(ids >= self.count)
            or not np.isfinite(scores).all()
            or any(len(set(row.tolist())) != count for row in ids)
        ):
            raise ValueError("native search returned malformed results")
        if self._original is not None:
            rescored = np.einsum("qkd,qd->qk", self._original[ids], queries)
            order = np.argsort(-rescored, axis=1, kind="stable")[:, :k]
            ids = np.take_along_axis(ids, order, axis=1)
            scores = np.take_along_axis(rescored, order, axis=1).astype(np.float32)
        return ids, scores

    def resources(self, documents: Matrix) -> IndexResources:
        reconstructed = np.asarray(self._native.reconstruct_n(0, self.count), dtype=np.float32)
        if reconstructed.shape != documents.shape or not np.isfinite(reconstructed).all():
            raise ValueError("invalid native reconstruction")
        difference = reconstructed.astype(np.float64) - documents
        serialized = int(faiss.serialize_index(self._native).nbytes)
        retained = int(self._original.nbytes) if self._original is not None else 0
        return {
            "config": asdict(self.config),
            "build_ms": self.build_ms,
            "serialized_index_bytes": serialized,
            "retained_fp32_rerank_bytes": retained,
            "index_plus_rerank_bytes": serialized + retained,
            "reconstruction_rmse": float(np.sqrt(np.mean(difference**2))),
            "reconstruction_max_absolute_error": float(np.max(np.abs(difference))),
            "not_process_peak_rss": True,
        }
