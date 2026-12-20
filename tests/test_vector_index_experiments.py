"""Native exact/ANN/quantization correctness, separate from speed assertions."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TypedDict

import pytest

np = pytest.importorskip("numpy")
faiss = pytest.importorskip("faiss")
pytest.importorskip("threadpoolctl")

from evals.developer import DEFAULT_DATASET  # noqa: E402
from evals.developer_dataset import DeveloperDataset, build_passages  # noqa: E402
from evals.index_study import application_interop, neighbor_agreement, run_studies  # noqa: E402
from evals.vector_bundle import (  # noqa: E402
    BundleInfo,
    load_bundle,
    prepare_bundle,
)
from vector.index_experiments import (  # noqa: E402
    ExperimentalIndex,
    IndexConfig,
    IndexResources,
    Matrix,
    native_threads,
    unit_vectors,
)


def data(rows: int = 64, dimensions: int = 32) -> Matrix:
    return unit_vectors(np.random.default_rng(42).standard_normal((rows, dimensions)))


class ConfigChange(TypedDict, total=False):
    m: int
    ef_search: int
    ef_construction: int
    rerank_factor: int
    seed: int


@pytest.mark.parametrize(
    "config",
    [
        IndexConfig("flat"),
        IndexConfig("hnsw"),
        IndexConfig("fp16"),
        IndexConfig("sq8"),
        IndexConfig("hnsw_sq8"),
        IndexConfig("sq8", rerank_factor=4),
    ],
    ids=lambda c: c.name,
)
def test_native_modes_retrieve_self_and_return_valid_serialized_resources(
    config: IndexConfig,
) -> None:
    documents = data()
    with native_threads(1):
        index = ExperimentalIndex(documents, config)
        ids, scores = index.search(documents[:4], 5)
        assert ids[:, 0].tolist() == [0, 1, 2, 3]
        assert scores.shape == (4, 5) and np.isfinite(scores).all()
        resources = index.resources(documents)
    assert resources["serialized_index_bytes"] > 0
    assert resources["retained_fp32_rerank_bytes"] == (
        documents.nbytes if config.rerank_factor > 1 else 0
    )
    if config.kind == "flat":
        assert resources["reconstruction_rmse"] == 0


def test_exact_matches_numpy_and_existing_application_cosine() -> None:
    documents = data()
    queries = unit_vectors(np.random.default_rng(99).standard_normal((7, 32)))
    with native_threads(1):
        ids, scores = ExperimentalIndex(documents, IndexConfig("flat")).search(queries, 5)
        expected = np.argsort(-(queries @ documents.T), axis=1)[:, :5]
        assert np.array_equal(ids, expected)
        assert np.allclose(
            scores, np.take_along_axis(queries @ documents.T, ids, axis=1), atol=1e-6
        )
        assert application_interop(documents, queries, ids.tolist(), 5) == 1


def test_full_candidate_reranking_restores_exact_order_and_counts_original_storage() -> None:
    documents, queries = data(32), data(5)
    with native_threads(1):
        exact, _ = ExperimentalIndex(documents, IndexConfig("flat")).search(queries, 4)
        reranked = ExperimentalIndex(documents, IndexConfig("sq8", rerank_factor=8))
        observed, _ = reranked.search(queries, 4)
        assert np.array_equal(observed, exact)
        resources = reranked.resources(documents)
    assert resources["index_plus_rerank_bytes"] > documents.nbytes


@pytest.mark.parametrize("kind", ["fp16", "sq8"])
def test_scalar_encodings_trade_small_error_for_smaller_serialized_storage(kind: str) -> None:
    documents = data()
    config = IndexConfig("fp16") if kind == "fp16" else IndexConfig("sq8")
    with native_threads(1):
        flat = ExperimentalIndex(documents, IndexConfig("flat")).resources(documents)
        encoded = ExperimentalIndex(documents, config).resources(documents)
    assert 0 < encoded["reconstruction_rmse"] < 0.01
    assert encoded["serialized_index_bytes"] < flat["serialized_index_bytes"]


@pytest.mark.parametrize(
    "values",
    [[], [[0, 0]], [[float("nan"), 1]], [[float("inf"), 1]], [1, 2]],
    ids=["empty", "zero", "nan", "infinite", "rank-one"],
)
def test_invalid_vectors_are_rejected(values: object) -> None:
    with pytest.raises(ValueError):
        unit_vectors(values)


@pytest.mark.parametrize(
    "change",
    [{"m": 3}, {"ef_search": 0}, {"ef_construction": 2}, {"rerank_factor": 0}, {"seed": -1}],
)
def test_invalid_native_settings_are_rejected(change: ConfigChange) -> None:
    with pytest.raises(ValueError):
        replace(IndexConfig("hnsw"), **change)


def test_dimensions_k_and_input_mutation_cannot_change_existing_native_evidence() -> None:
    documents = data()
    query = documents[:1].copy()
    with native_threads(1):
        index = ExperimentalIndex(documents, IndexConfig("sq8", rerank_factor=4))
        before, _ = index.search(query, 5)
        documents[:] = 0
        assert np.array_equal(before, index.search(query, 5)[0])
        with pytest.raises(ValueError):
            index.search(data(1, 4), 5)
        with pytest.raises(ValueError):
            index.search(query, 65)
        with pytest.raises(ValueError):
            index.search(query * 2, 5)


def test_native_thread_setting_is_restored_even_on_failure() -> None:
    previous = faiss.omp_get_max_threads()
    with pytest.raises(RuntimeError), native_threads(1):
        assert faiss.omp_get_max_threads() == 1
        raise RuntimeError("stop")
    assert faiss.omp_get_max_threads() == previous


def test_neighbor_agreement_distinguishes_ties_from_missing_neighbors() -> None:
    documents = unit_vectors([[1, 0], [1, 0], [0, 1]])
    queries = documents[:1]
    tied = neighbor_agreement(documents, queries, [[0]], [[1.0]], [[1]])
    assert tied["strict_neighbor_recall_at_k"] == 0
    assert tied["tie_tolerant_neighbor_recall_at_k"] == 1
    wrong = neighbor_agreement(documents, queries, [[0]], [[1.0]], [[2]])
    assert wrong["tie_tolerant_neighbor_recall_at_k"] == 0
    assert wrong["mean_original_dot_score_regret"] == 1
    with pytest.raises(ValueError):
        neighbor_agreement(documents, queries, [[0, 1]], [[1, 1]], [[0, 0]])


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    import hashlib

    raw = DEFAULT_DATASET.read_bytes()
    dataset = DeveloperDataset.model_validate_json(raw)
    passages = build_passages(dataset)
    questions = [q for q in dataset.questions if q.split == "dev"]
    info = BundleInfo(
        dataset_file_sha256=hashlib.sha256(raw).hexdigest(),
        snapshot_sha256=dataset.snapshot_sha256,
        model="test-only",
        model_digest="a" * 64,
        document_prefix="",
        query_prefix="",
        passage_ids=[p.passage_id for p in passages],
        query_ids=[q.question_id for q in questions],
        preparation_ms=0,
    )
    path = tmp_path / "vectors.npz"
    np.savez_compressed(
        path,
        documents=data(len(passages), 16),
        queries=data(len(questions), 16),
        metadata=info.model_dump_json(),
    )
    return path


def test_bundle_is_offline_development_only_and_cannot_be_accidentally_overwritten(
    bundle: Path,
) -> None:
    observed = load_bundle(bundle)
    assert observed.info.query_split == "dev" and len(observed.queries) == 24
    with pytest.raises(ValueError, match="overwrite"):
        prepare_bundle(bundle)
    info = observed.info.model_copy(update={"query_ids": ["reserved-test-query"]})
    np.savez_compressed(
        bundle,
        documents=observed.documents,
        queries=observed.queries,
        metadata=info.model_dump_json(),
    )
    with pytest.raises(ValueError, match="development-only"):
        load_bundle(bundle)


def test_both_report_paths_run_offline_without_model_calls(
    bundle: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> str:
        raise AssertionError("offline studies must not access models")

    monkeypatch.setattr("evals.vector_bundle._digest", forbidden)
    paths = run_studies(
        bundle_path=bundle,
        dataset_path=DEFAULT_DATASET,
        output_dir=tmp_path / "reports",
        synthetic_rows=512,
        synthetic_queries=16,
    )
    assert len(paths) == 2
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["held_out_test_queries_executed"] is False
        assert report["native_threads"] == 1
        assert len(report["workloads"]) == 2
        for workload in report["workloads"]:
            flat = next(v for v in workload["variants"] if v["name"] == "flat")
            assert flat["strict_neighbor_recall_at_k"] == 1
            assert flat["requests"] == workload["unique_queries"] * workload["query_repeats"]
            assert len(flat["ranked_ids"]) == workload["unique_queries"]


def test_changed_frozen_input_prevents_publishing_any_report(
    bundle: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = ExperimentalIndex.resources
    changed = False

    def tamper(index: ExperimentalIndex, documents: Matrix) -> IndexResources:
        nonlocal changed
        if not changed:
            bundle.write_bytes(bundle.read_bytes() + b"\x00")
            changed = True
        return original(index, documents)

    monkeypatch.setattr(ExperimentalIndex, "resources", tamper)
    output = tmp_path / "refused-reports"
    with pytest.raises(ValueError, match="frozen inputs changed"):
        run_studies(
            bundle_path=bundle,
            dataset_path=DEFAULT_DATASET,
            output_dir=output,
            lesson="ann",
            synthetic_rows=512,
            synthetic_queries=16,
        )
    assert not output.exists()
