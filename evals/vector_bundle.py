"""Frozen development-only FP32 vectors for paired offline index experiments."""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from pydantic import BaseModel, ConfigDict

from config import get_settings
from evals.developer import DEFAULT_DATASET
from evals.developer_dataset import DeveloperDataset, build_passages
from evals.embedding_models import PROFILES
from evals.retrieval import _digest
from vector.index_experiments import Matrix, checked_units, unit_vectors

DEFAULT_BUNDLE = DEFAULT_DATASET.with_name("kt_developer_v1_nomic_vectors.npz")


class BundleInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: int = 1
    dataset_file_sha256: str
    snapshot_sha256: str
    model: str
    model_digest: str
    document_prefix: str
    query_prefix: str
    query_split: str = "dev"
    passage_ids: list[str]
    query_ids: list[str]
    preparation_ms: float


@dataclass(frozen=True)
class VectorBundle:
    documents: Matrix
    queries: Matrix
    info: BundleInfo


def array_identity(documents: Matrix, queries: Matrix) -> str:
    digest = hashlib.sha256()
    for array in (documents, queries):
        digest.update(str(array.shape).encode())
        digest.update(array.dtype.str.encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def prepare_bundle(path: Path, dataset_path: Path = DEFAULT_DATASET) -> None:
    if path.exists():
        raise ValueError("refusing to overwrite an existing frozen vector bundle")
    raw = dataset_path.read_bytes()
    dataset = DeveloperDataset.model_validate_json(raw)
    passages = build_passages(dataset)
    questions = [q for q in dataset.questions if q.split == "dev"]
    settings, profile = get_settings(), PROFILES["nomic"]
    digest = _digest(settings.ollama_base_url, profile.model)
    provider = profile.build(settings.ollama_base_url)
    started = perf_counter()
    vectors = []
    for start in range(0, len(passages), 16):
        vectors.extend(provider.embed_documents([p.text for p in passages[start : start + 16]]))
    queries = [provider.embed_query(q.question) for q in questions]
    if digest != _digest(settings.ollama_base_url, profile.model):
        raise ValueError("embedding artifact changed during vector preparation")
    documents, query_vectors = unit_vectors(vectors), unit_vectors(queries)
    if (
        documents.shape[1] != profile.dimensions
        or len(documents) != len(passages)
        or query_vectors.shape != (len(questions), profile.dimensions)
    ):
        raise ValueError("embedding model returned unexpected shape")
    info = BundleInfo(
        dataset_file_sha256=hashlib.sha256(raw).hexdigest(),
        snapshot_sha256=dataset.snapshot_sha256,
        model=profile.model,
        model_digest=digest,
        document_prefix=profile.document_prefix,
        query_prefix=profile.query_prefix,
        passage_ids=[p.passage_id for p in passages],
        query_ids=[q.question_id for q in questions],
        preparation_ms=(perf_counter() - started) * 1000,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(
            stream, documents=documents, queries=query_vectors, metadata=info.model_dump_json()
        )


def load_bundle(path: Path, dataset_path: Path = DEFAULT_DATASET) -> VectorBundle:
    if path.stat().st_size > 32000000:
        raise ValueError("vector bundle archive byte budget exceeded")
    with zipfile.ZipFile(path) as archive:
        if len(archive.infolist()) != 3 or sum(i.file_size for i in archive.infolist()) > 64000000:
            raise ValueError("vector bundle expansion budget exceeded")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"documents", "queries", "metadata"}:
            raise ValueError("unexpected vector bundle members")
        info = BundleInfo.model_validate_json(str(archive["metadata"].item()))
        documents, queries = checked_units(archive["documents"]), checked_units(archive["queries"])
    raw = dataset_path.read_bytes()
    dataset = DeveloperDataset.model_validate_json(raw)
    passages = build_passages(dataset)
    questions = [q for q in dataset.questions if q.split == "dev"]
    if (
        info.schema_version != 1
        or info.query_split != "dev"
        or info.dataset_file_sha256 != hashlib.sha256(raw).hexdigest()
        or info.snapshot_sha256 != dataset.snapshot_sha256
        or info.passage_ids != [p.passage_id for p in passages]
        or info.query_ids != [q.question_id for q in questions]
        or len(documents) != len(passages)
        or len(queries) != len(questions)
        or documents.shape[1] != queries.shape[1]
    ):
        raise ValueError("frozen vectors differ from the development-only dataset")
    return VectorBundle(documents, queries, info)
