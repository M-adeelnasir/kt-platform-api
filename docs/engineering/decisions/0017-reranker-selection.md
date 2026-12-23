# ADR 0017 — Select GTE ModernBERT as the reranker

Date: 2026-12-23. Status: accepted as an opt-in stage. Supersedes the model choice in
[ADR 0003](0003-cross-encoder-reranking.md).

## Decision

Use `Alibaba-NLP/gte-reranker-modernbert-base` (Apache-2.0, 149M parameters, 8,192-token context),
pinned by revision and weight hash, to order the first 10 hybrid candidates. Run it with OpenVINO.
`RERANK_ENABLED` stays false because the stage adds seconds on a small CPU.

## Selection

Candidates had to allow commercial use, publish ONNX weights, and run on a CPU. Jina's code-aware
reranker was excluded because its license is non-commercial. Models and depths were fixed before
scoring. Every model ordered the same frozen hybrid pools for 20 scored development questions.

nDCG@5, where hybrid alone scores 0.8101:

| Model | Depth 10 | Depth 20 | Depth 40 | Seconds at 10 / 40 |
| --- | --- | --- | --- | --- |
| **GTE ModernBERT base** | **0.8451** | 0.8395 | 0.8464 | 4.7 / 19 |
| mxbai-rerank-base-v1 | 0.8123 | 0.8281 | 0.8595 | 7.8 / 31 |
| mxbai-rerank-xsmall-v1, int8 | 0.8220 | 0.8005 | 0.8158 | 5.1 / 19 |
| bge-reranker-v2-m3 | 0.7638 | 0.7910 | 0.7920 | 11 / 42 |
| bge-reranker-base | 0.7668 | 0.7761 | 0.7694 | 3.3 / 12 |
| MiniLM L6 v2 (previous) | 0.7298 | 0.7491 | 0.7704 | 2.9 / 11 |

MiniLM and the int8 row ran on ONNX Runtime and the rest on OpenVINO, on two cores of a Xeon with AMX,
so compare times only roughly. [All results](../results/2026-12-23-reranker-selection.json) include
recall, MRR, per-question counts, and a quantized GTE run.

At depth 10, GTE improves 5 questions, worsens 1, and leaves 14 equal. MRR rises from 0.8375 to 0.8792;
recall is unchanged. It is the only model above the baseline at every depth by more than 0.02, in both
full and int8 precision. mxbai-base is slightly better at depth 40 at almost seven times the cost.

An added variant read only the first 512 tokens of each passage. It was faster and fell to
0.7454–0.7726, below no reranking, so passages are read whole.

## Live path

[The recorded run](../results/2026-12-23-reranking-gte.json) uses the same scorer as the API and
reproduces these figures.

- The manifest in `RERANK_MODEL_PATH` selects one of the reviewed models. Weights must match the hash
  in `ai/reranker.py`; a self-consistent manifest is not enough.
- Passages are scored one at a time, longest first. Padded batches were slower on CPU.
- At depth 10 the median was 4.5 s with OpenVINO and 22 s with ONNX Runtime at full precision.
- OpenVINO reports usage to Google Analytics when imported. The provider blocks its telemetry package
  before importing it, and a test checks this.
- A deadline, missing asset, or model failure returns HTTP 503. It never falls back to unranked results.

```powershell
uv sync --extra rerank-openvino
uv run --extra rerank-openvino python -m scripts.prepare_reranker
```

Then set `RERANK_ENABLED=true`. To replay the study without an embedding service:

```powershell
uv run --extra rerank-openvino python -m evals.reranking_depth --runtime openvino --model-path .models/reranker/gte-modernbert-base --output report.json
```

## Limits

- Twenty questions from one Python codebase, with labels not yet independently reviewed. A few changed
  labels could change the order of the top two models.
- Trying six models on one development set favors the winner. The reserved test questions remain
  unqueried and should confirm the choice once labels are reviewed.
- GPU and larger-CPU latency, concurrent load, and memory were not measured. One request runs at a time
  per process.
