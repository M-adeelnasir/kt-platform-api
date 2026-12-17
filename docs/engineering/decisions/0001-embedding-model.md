# ADR 0001 — Retain Nomic; keep Qwen as an experimental quality option

Date: 2026-12-17. Status: provisional development decision; production promotion deferred.

## Context and controls

KT needs a deliberate embedding choice based on developer retrieval quality, latency, memory,
and index cost. The [shortlist and protocol](../04-model-selection.md) preceded measurement.
We compared packaged Nomic F16 and Qwen3-Embedding-0.6B Q8_0 with their selected input formats.
This compares deployable profiles, including formatting/quantization, rather than isolating weights.

Both runs used the same frozen KT source snapshot (54 files, 79 passages), 450/68 word windows,
k=5, exact cosine search, source-span judgments, and implementation hash. Twenty development
questions were scored; four unanswerable questions were excluded from ranking means. Six test
questions remain reserved and unqueried. All passages were embedded with truncation disabled;
vector count, dimension, finite values, and nonzero norm were validated. Ollama reported CPU
inference for both profiles; the inspected server version was 0.40.21.

## Measured evidence

| Measure | Nomic | Qwen3 0.6B |
| --- | --- | --- |
| Passage Recall@5 | 0.7083 | 0.8333 |
| Passage MRR@5 | 0.6433 | 0.7792 |
| Passage nDCG@5 | 0.6176 | 0.7456 |
| Annotated positive-span coverage@5 | 0.7167 | 0.8417 |
| Query p50 / p95 | 71.72 / 84.89 ms | 262.95 / 305.43 ms |
| Embedding and index insertion | 93.73 s | 286.10 s |
| Ollama-reported residency after run | 389,577,440 bytes | 1,237,875,425 bytes |
| Artifact size | 274,302,450 bytes | 639,150,858 bytes |
| Vector dimension | 768 | 1024 |
| Raw float32 vector estimate, 79 passages | 242,688 bytes | 323,584 bytes |
| Reported runtime context | 2048 | 4096 |

Sources: [Nomic run](../results/2026-12-17-nomic-dev-k5.json),
[Qwen run](../results/2026-12-17-qwen3-dev-k5.json), and
[validated paired comparison](../results/2026-12-17-model-comparison.json).

Paired nDCG improves on eight questions, decreases on one, and ties on eleven; mean delta is
+0.1280. Passage recall and span coverage each improve on four questions and decrease on one,
with mean delta +0.1250. These are exploratory development observations over 20 labeled cases,
not significance or production reliability claims.

Qwen recovers evidence for out-of-range citation handling (`kt-005`), stale connector updates
(`kt-013`), and document uniqueness/scoping (`kt-024`). It loses the orphan-vector handling
question (`kt-002`): Nomic retrieved `ai/rag.py` with the missing-row skip path at rank 3;
Qwen's top five contain vector-store abstractions without that DB hydration logic. Both models
still miss embedding defaults (`kt-011`), and cross-file coverage remains partial for transaction
ownership, queued ingestion, and source polling. No labels were edited in response to these scores.

## Decision and consequences

Retain Nomic in the production provider. Preserve Qwen as an explicit evaluation profile and
quality candidate. The observed quality gain comes with roughly 3.6× query p95, 3.1× indexing
time, and 3.2× reported residency in these single CPU runs. Those ratios describe this experiment;
cache state, background downloads, machine workload, and repeated-run variance were not controlled.
No production latency/resource budget has been agreed. Post-run residency is not peak memory or
OS RSS, and float32 estimates exclude metadata and index overhead.

Independent human label review is pending, relevance judgments are incomplete, and only one
repository/small development split was measured. Promotion on this evidence alone would be
premature. There is no automatic winner selection or live embedding-space migration.

Next, review/pool labels and test BM25 + dense RRF using Nomic as the fixed starting profile.
That experiment can target exact identifiers and missing candidate evidence without changing
several components at once. Revisit model choice after larger reviewed development coverage,
repeat latency/resource measurements, and an agreed deployment budget. Freeze the resulting
decision before querying the reserved test split. Any production model change still requires a
versioned parallel index, profile-aware provider construction, compatibility checks, and rollback.

## Validation and operational notes

The model-selection implementation passed 118 tests, repository-wide Ruff, and mypy over 86
source files. Both real model runs and the paired-report CLI completed successfully. The Qwen
download initially stalled; bounded reconnects resumed it and Ollama verified the installed
artifact before benchmarking. Model downloads and retries are excluded from indexing time.
The initial Nomic run overlapped download activity; timing comparisons require controlled repeats.
