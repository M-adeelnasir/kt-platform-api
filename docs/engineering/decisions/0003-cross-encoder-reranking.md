# ADR 0003 — Make cross-encoder reranking explicit and measurable

Date: 2026-12-19. Status: implemented behind configuration; broad rollout deferred.

## Decision

Add an optional local CPU cross-encoder after candidate retrieval and authoritative DB
workspace/KB checks. Use `cross-encoder/ms-marco-MiniLM-L6-v2` at immutable revision
`233902d25c440f23af6f7d6e94d2946bac0bee0a` as the initial small-model baseline.
Keep `RERANK_ENABLED=false`; enabled requests fail explicitly if scoring cannot complete.
Do not silently substitute a different ranking policy during an enabled request.

This continues the existing model shortlist rather than assuming a code-specific winner.
Small MS MARCO MiniLM is easy to run locally through ONNX and avoids a PyTorch serving
dependency. A larger/code-oriented reranker, embedding/reranking combinations, and calibration
remain separate experiments. No fine-tuning or parameter search was performed in this slice.

## Controlled comparison

The [development report](../results/2026-12-19-reranking-dev-k5.json) and
[frozen pools](../results/2026-12-19-reranking-dev-k5-pools.json) bind results to the same
79 passages, Nomic artifact, BM25 settings, and RRF configuration as the prior experiment.
Each branch returns up to 40 candidates; fusion retains 40 and final ranking selects five.
All 24 development questions run; 20 are scored and four unanswerable items are excluded.
The six reserved test questions remain unqueried. Human review and more complete labels
remain pending; these are exploratory development observations.

| Measure | Hybrid at 5 | Cross-encoder at 5 | Candidate pool at 40 |
| --- | --- | --- | --- |
| Passage Recall | 0.8750 | 0.9250 | 0.9750 |
| Passage MRR | 0.8375 | 0.7350 | Not a final-ranking comparison |
| Passage nDCG | 0.8101 | 0.7704 | Not a final-ranking comparison |
| Annotated positive-span coverage | 0.8833 | 0.9333 | 0.9833 |
| Serial fixture query p50 / p95, ms | 62.47 / 72.90 | 10525.52 / 13882.53 | Same retrieval as baseline |

The RRF baseline exactly reproduces the preceding hybrid quality results. Reranking has
four nDCG wins, five losses, and eleven ties; mean paired delta is **−0.0397**. It finds more
labeled evidence within five results but worsens its ordering, especially the first useful
result. The label-based pool-constrained nDCG@5 upper bound is 0.9807. These observations
support keeping this model disabled: neither ranking quality nor observed latency justifies
default enablement. They do not establish that all cross-encoders are unsuitable for code.

Reranking alone took p50 10457.93 ms / p95 13827.41 ms. Model initialization/asset verification
took 420.99 ms separately; the ONNX file is 91,011,230 bytes. There were 2406 scored windows
across 960 input candidates, with one to five windows per candidate. This is one serial CPU
run with two inference threads, ONNX Runtime 1.32.0, tokenizers 0.22.2, and NumPy 2.5.5.
The first query is cold; machine/cache state and repeated-run variability were not controlled.
File size is not peak RAM. Timings exclude live DB fetches, per-request lexical rebuilding,
generation, and model initialization. No production p95 or throughput claim follows.

The report records candidate-pool coverage, baseline RRF order, actual cross-encoder results,
and a label-based nDCG upper bound. Compare final ranking methods on their identical pools,
not the pool-at-40 nDCG against a final-at-5 nDCG. An oracle row uses relevance labels and is
not a model performance result. Rankings cannot establish generated answer support.

## Error analysis

- **Candidate ceiling — `kt-009`:** the `data/db.py` transaction-scope passage is outside
  the fused top 40. Reordering cannot recover that missing evidence; it explains the pool's
  remaining recall/coverage gap and part of the oracle gap.
- **Recovery — `kt-024`:** the labeled uniqueness-key passage in `data/models.py` moves
  from input rank 17 to final rank 3; the scoped lookup passage in `data/repositories.py`
  moves from 28 to 2. Both are now available at k=5, improving nDCG from zero to 0.6934.
  Another passage from the repository file ranks first but is unjudged: path equality alone
  is not evidence that the full annotated source span was retrieved.
- **Recovery — `kt-019`:** `app/deps.py` stays first while the second labeled identity
  passage moves from input 6 to final 3, completing the annotated evidence coverage.
- **Severe regression — `kt-001`:** the fully annotated `ai/rag.py` scope-check passage
  starts at RRF rank 1 and leaves the reranked top five. A different passage from that file
  appears at rank 3; it does not contain the complete labeled evidence. nDCG falls 1 → 0.
- **Coverage/order tradeoff — `kt-008`:** the grade-1 ingestion-call context moves 25 → 4,
  but the grade-2 window constants move 1 → 2 behind an unjudged chunker passage. Coverage
  improves while nDCG falls. Recall alone would conceal this ordering regression.

Unjudged passages are not confirmed irrelevant. Review these result pools and missing labels
independently before assigning semantic error rates. No generated answers were scored, so
the measured ranking regressions cannot be equated directly with false-answer rates.

## Runtime policy and alternatives

We preserve full queries up to the configured token/character budget and slide over complete
passage tokens with 64-token overlap. Maximum window logit determines passage rank; full
passages retain their original IDs for citations. Silent tail truncation was rejected because
code identifiers inflate token counts and decisive evidence can occur near a passage's end.
Max aggregation can bias toward longer passages and cannot combine facts across windows;
this policy is fixed before the experiment, with alternatives deferred to a controlled study.

Raw relevance logits are neither calibrated probabilities nor entailment labels. Scores
carry a new score type plus the pre-reranking score/input rank in diagnostic metadata.
Invalid score counts, NaN/infinity, model failures, and budget/deadline violations fail closed
with a generic 503 at the ask endpoint; generation is not called after such a failure.

Defaults use batch size eight, two ONNX intra-op CPU threads, 40 candidates, at most 16 windows
per document, 128 query tokens / 4000 characters, and 30,000 document characters. The shared
session serializes scoring per process. Its queue wait and inference have a 30-second budget
with batch cancellation requests. Model construction, DB retrieval, lexical rebuilding, and
generation remain outside that budget. Per-worker duplication, peak RAM, complete API tail
latency, readiness/warmup, and deployment load still need explicit operational work.

The optional `rerank` dependency group and explicit asset preparation keep dense deployments
free of a mandatory ONNX/tokenizer installation. Serving checks local asset hashes and never
downloads files. Revision-pinned HTTPS downloads and a local integrity manifest are recorded;
the manifest is not a defense against replacement of both local assets and their hashes.
Disable the flag and restart for rollback. Existing dense/lexical/hybrid selection is preserved.

## Validation and rollout gates

Tests cover scoped scoring and citation ordering through the real API/repository path with
SQLite and stubbed AI services, fixed-pool development selection and identity checks, complete
token windows, pair construction/padding, late-window max aggregation, malformed scores,
tampering, timeouts, and explicit failure without generation. A real pinned-model development
run separately validates ONNX inference. SQLite is not a PostgreSQL/Pinecone load test.

Validation: 173 tests pass, repository-wide Ruff passes, and mypy passes for 96 source files.
Offline replay is exercised with a stub scorer and real frozen dataset/report export; the
recorded full experiment separately runs real candidate generation and real ONNX inference.
The report's starting git revision predates this implementation; its implementation hash
binds the measured code and lockfile, which are preserved in the accompanying commit.

Before default enablement: independent pooled relevance review, a larger representative query
set, an agreed deployment latency/resource budget, full request load tests, and an operational
warmup/failure policy. Preserve the reserved split for a later frozen decision. Next build
contextual headers and bounded parent/child expansion as separate measured changes, preserving
exact source evidence; repository AST chunking also requires the planned snapshot provenance.

See [Lesson 6](../06-cross-encoder-reranking.md) for reproduction commands, token policies,
primary references, and the teach-back exercise.
