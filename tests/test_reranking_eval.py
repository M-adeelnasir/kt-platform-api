"""Frozen-pool identity and split checks precede any model scoring."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from ai.reranker import SPECS, RerankLimits
from evals.developer import DEFAULT_DATASET
from evals.developer_dataset import build_passages, load_dataset, sha256
from evals.reranking import FrozenPools, PoolHit, QueryPool, evaluate_pools, main


def make_pools() -> FrozenPools:
    dataset = load_dataset(DEFAULT_DATASET)
    passages = build_passages(dataset)
    return FrozenPools(
        dataset_sha256=sha256(DEFAULT_DATASET.read_text(encoding="utf-8")),
        snapshot_sha256=dataset.snapshot_sha256,
        candidate_k=2,
        branch_candidate_k=2,
        rrf_constant=60,
        embed_model="stub",
        embed_digest="stub",
        producer_implementation_sha256="stub",
        pools=[
            QueryPool(
                question_id=q.question_id,
                question=q.question,
                retrieval_ms=1,
                hits=[PoolHit(id=p.passage_id, score=1, metadata={}) for p in passages[:2]],
            )
            for q in dataset.questions
            if q.split == "dev"
        ],
    )


def test_same_pool_is_used_for_baseline_reranking_and_oracle() -> None:
    dataset = load_dataset(DEFAULT_DATASET)
    pools = make_pools()
    scorer = Mock()
    scorer.score.return_value = [0.0, 5.0]
    scorer.window_counts = ()
    report = evaluate_pools(dataset, pools, pools.dataset_sha256, scorer, top_k=1)
    # Exportable without embedding text; all four methods evaluate identical dev queries.
    serialized = json.loads(json.dumps(report))
    methods = serialized["methods"]
    assert scorer.score.call_count == 24
    assert all(m["summary"]["questions"] == 24 for m in methods.values())
    assert all(m["summary"]["unanswerable_excluded"] == 4 for m in methods.values())
    for baseline, ranked, oracle, pool in zip(
        methods["hybrid"]["results"],
        methods["reranked"]["results"],
        methods["grade_oracle"]["results"],
        pools.pools,
        strict=True,
    ):
        assert baseline["ranked_passages"][0]["passage_id"] == pool.hits[0].id
        assert ranked["ranked_passages"][0]["passage_id"] == pool.hits[1].id
        assert "text" not in ranked["ranked_passages"][0]
        if ranked["metrics"]["ndcg"] is not None:
            assert oracle["metrics"]["ndcg"] >= ranked["metrics"]["ndcg"]


@pytest.mark.parametrize("corruption", ["heldout", "duplicate", "unknown", "hash", "budget"])
def test_invalid_pool_rejected_before_model(corruption: str) -> None:
    dataset = load_dataset(DEFAULT_DATASET)
    pools = make_pools()
    if corruption == "heldout":
        heldout = next(q for q in dataset.questions if q.split == "test")
        pools.pools[0].question_id = heldout.question_id
        pools.pools[0].question = heldout.question
    elif corruption == "duplicate":
        pools.pools[0].hits[1] = pools.pools[0].hits[0]
    elif corruption == "unknown":
        pools.pools[0].hits[0].id = "outside-corpus"
    elif corruption == "hash":
        pools.snapshot_sha256 = "changed"
    elif corruption == "budget":
        pools.candidate_k = 1
    scorer = Mock()
    with pytest.raises(ValueError):
        evaluate_pools(dataset, pools, pools.dataset_sha256, scorer, top_k=1)
    scorer.score.assert_not_called()


def test_replay_cli_exports_report_without_contacting_ollama(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pools = make_pools()
    pool_path = tmp_path / "pools.json"
    pool_path.write_text(pools.model_dump_json(), encoding="utf-8")
    model_path = tmp_path / "model"
    (model_path / "onnx").mkdir(parents=True)
    (model_path / "onnx/model.onnx").write_bytes(b"stub")
    scorer = Mock(asset_hashes={}, limits=RerankLimits(), window_counts=(1, 1))
    scorer.spec = SPECS["minilm-l6-v2"]
    scorer.score.return_value = [0.0, 5.0]
    monkeypatch.setattr("evals.reranking.OnnxCrossEncoder", Mock(return_value=scorer))
    monkeypatch.setattr("evals.reranking.verify_assets", Mock(return_value=(scorer.spec, {})))
    monkeypatch.setattr("evals.reranking.version", Mock(return_value="stub"))
    unavailable = Mock(side_effect=AssertionError("replay must be offline"))
    monkeypatch.setattr("evals.reranking.get_settings", unavailable)
    monkeypatch.setattr("evals.reranking._digest", unavailable)
    output = tmp_path / "report.json"
    assert (
        main(
            [
                "--pools",
                str(pool_path),
                "--model-path",
                str(model_path),
                "--top-k",
                "1",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["split"] == "dev"
    assert report["pool_sha256"] == sha256(pool_path.read_text(encoding="utf-8"))
    assert report["methods"]["reranked"]["summary"]["questions"] == 24
    unavailable.assert_not_called()
