# Lesson 6 — Rerank a fixed candidate pool

Milestone 4. Updated: 2026-12-19.

A bi-encoder embeds the query and each passage independently. A cross-encoder reads a
query/passage pair together and produces a relevance score. Its job here is to reorder
retrieved candidates. It cannot recover evidence missing from that pool, and its relevance
logit does not establish that a generated claim follows from a citation.

## Trace the live request

```mermaid
flowchart LR
    Q[Question] --> H[Dense / BM25 / hybrid candidates]
    H --> S[Authoritative workspace + KB DB hydration]
    S --> W[Query + overlapping passage windows]
    W --> R[Cross-encoder logits, max per passage]
    R --> K[Final top k original passages]
    K --> A[Numbered context + grounded answer validation]
```

When enabled, `ai/rag.py` requests `RERANK_CANDIDATE_K` candidates, then hydrates their
text through the existing scoped joins. Deleted, out-of-workspace, and out-of-KB IDs cannot
reach the scorer, even when vector metadata incorrectly names the requested KB. The shared
`rerank_candidates` helper only reorders eligible input IDs, retains branch provenance,
and records the original score and input rank. Ties preserve input order. The original full
passage text and source ID continue into citations; window text never replaces stored evidence.

The API normally selects eight final passages. The controlled evaluation uses five, allowing
comparison with the preceding experiments. Both use a 40-passage reranking pool by default.
For hybrid mode each retrieval branch must accommodate that pool. A configuration with a
smaller branch budget is rejected; an explicitly overridden live mode still passes through
the shared retrieval cutoff checks.

## Model, context, and resource boundaries

The initial CPU baseline is
[`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2),
pinned to revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`.
It is a small MS MARCO relevance model, not a model demonstrated to be optimal for code.
The model card supplies the Apache 2.0 license. Its declarative ONNX graph and tokenizer
are downloaded explicitly; serving performs no downloads or remote Python execution.
A local manifest records hashes, and the loader checks the exact file set, revision,
architecture/context configuration, input names, and every asset hash. These checks detect
local changes against the manifest; they do not authenticate a manifest rewritten with its assets.

BERT pairs have a 512-token limit, including special tokens. Word chunks containing code
can exceed that even at 450 words. We tokenize without automatic truncation, preserve the
entire query, and allocate the remaining space to passage windows with 64-token overlap:

`[CLS] query [SEP] passage_window [SEP]`

Each passage receives the maximum raw logit across its windows. Every passage token is
included in some window, including evidence near the end. This is a fixed initial policy,
not an optimized choice. Max aggregation can favor long passages with more chances for a
high score, and individual windows still miss relationships spanning windows. Compare
context strategies explicitly in the next milestone.

Default limits are 40 candidates, eight pairs per inference batch, two CPU inference threads,
128 query tokens / 4000 query characters, 30,000 characters per document, and 16 windows per
document. Excess input fails explicitly instead of dropping the tail. A shared lock serializes
scoring per process; its wait and scoring share a 30-second deadline. ONNX cancellation is
requested when a batch exceeds the remaining time. Token planning has bounded inputs and
the deadline is checked before each batch and before returning scores.

The deadline covers queueing and scoring after provider construction. Asset verification,
cold model initialization, DB work, candidate retrieval, and generation need separate service
budgets. Multiple application workers each load a model and have their own lock; this is not
a global concurrency limit. Large-batch throughput, peak RAM, concurrent requests, and complete
API latency still require measurement.

Missing assets/dependencies, inference exceptions, budget violations, wrong score counts,
and non-finite logits produce an explicit reranking error. The ask route returns generic
HTTP 503 and does not call generation with partially ranked evidence. There is no implicit
fallback after an enabled stage fails. Disable the flag and restart to roll back.

## Install and reproduce

From the repository root:

```powershell
uv sync --extra rerank
uv run --extra rerank python -m scripts.prepare_reranker
uv run --extra rerank python -m evals.reranking --output rerank-dev.json
uv run --extra rerank python -m evals.reranking --pools rerank-dev-pools.json --output rerank-replay.json
uv run --extra rerank pytest -q
uv run --extra rerank ruff check .
uv run --extra rerank mypy .
```

Initial candidate generation requires the existing Nomic artifact in Ollama. Replay reads
the frozen pool and source dataset and does not contact the embedding service. Keep the
`--extra rerank` option on `uv run` so dependency synchronization retains optional packages.
Model files live under ignored `.models/`; the lockfile and compact reports are committed.

For a local API experiment, set these values and restart:

```dotenv
RETRIEVAL_MODE=hybrid
RETRIEVAL_CANDIDATE_K=40
RERANK_ENABLED=true
RERANK_CANDIDATE_K=40
RERANK_BATCH_SIZE=8
RERANK_THREADS=2
RERANK_TIMEOUT_SECONDS=30
RERANK_MODEL_PATH=.models/reranker/minilm-l6-v2
```

Defaults keep reranking disabled. The model loads lazily on the first eligible request;
preload it with `ai.providers.get_reranker()` in a deployment readiness check if enabled.
Changing a cached setting or model requires a process restart.

## Measure candidates separately from ordering

The evaluator freezes hybrid pool IDs, scores, branch ranks, query text, retrieval time,
embedding digest, dataset/snapshot hashes, and producer implementation hash. Replay validates
all query IDs/text/order against the development split, unique corpus-bound IDs, and budgets
before scoring. A saved pool is an experiment input, not a substitute for live scope checks.

Four summaries use the same pools:

1. **Pool at 40:** relevant-passage recall and annotated-span coverage show what the ranker
   can access. Missing candidate evidence requires changing retrieval or ingestion.
2. **Hybrid at 5:** the original RRF order is the paired baseline.
3. **Reranked at 5:** only ordering changes; measure recall, MRR, graded nDCG, span coverage,
   and per-query additions/regressions.
4. **Grade oracle at 5:** sorting the pool by known relevance grade gives an nDCG upper bound
   under current labels. It is not measured model performance or maximum span coverage.

The corpus remains 79 frozen passages from 54 files. Only 24 development questions run;
20 are scored and four unanswerable items are excluded from ranking averages. The six
reserved test questions remain unqueried. Independent human review and more complete pooled
judgments remain open. No answer-quality, abstention, or entailment result is measured here.

Query timings combine saved candidate retrieval time with sequential reranking. Diagnostics
also isolate rerank time and window counts. Model loading is separate; the first inference
is cold. SQL, live lexical reconstruction, generation, controlled load, peak RAM, and repeated
run variance are excluded. Compare quality on identical pools; avoid turning a single serial
latency observation into an SLO.

See [ADR 0003](decisions/0003-cross-encoder-reranking.md) and the
[recorded results](results/README.md) for the actual decision and regressions.
The experiment raises recall@5 from 0.8750 to 0.9250 but lowers nDCG@5 from 0.8101 to 0.7704;
serial CPU query p50/p95 becomes 10.53/13.88 seconds. Keep the disabled default. More retrieved
evidence and better ordering are distinct goals, and this baseline only improves the former.

## Tests and teach-back

Unit tests exercise complete window coverage, late-window evidence, BERT pair construction,
attention/type IDs, padding, max aggregation, stable ties, scoped candidate filtering,
malformed scores, asset tampering, character/token/window budgets, and deadline failures.
Frozen-pool tests check shared candidate identity, JSON export, and rejection of held-out,
duplicate, unknown, or mismatched inputs before scoring.

Real FastAPI + SQLAlchemy tests use SQLite and stubbed AI services to prove reranking order
reaches citations, false vector metadata cannot expose private text, and failure returns 503
without generation. They are not PostgreSQL or real-model request load tests. The recorded
development experiment separately exercises the real ONNX model and tokenizer.
Validation: 173 tests pass, repository-wide Ruff passes, and mypy passes for 96 source files.

Explain one gain and one regression using the saved input ranks and new scores. Then answer:
could a better reranker fix a passage outside the pool? Why can a high relevance score still
accompany an unsupported claim? What happens to evidence at token 700? Which parts of the
HTTP request are outside the scoring deadline? Implement one measured policy change only
after predicting its quality and cost effects.

Primary implementation references:
[Sentence Transformers cross-encoders](https://sbert.net/docs/cross_encoder/pretrained_models.html)
and [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html).
