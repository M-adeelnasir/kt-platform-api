# Lesson 5 — BM25 candidates and reciprocal rank fusion

Milestone 3. Updated: 2026-12-17.

KT now has dense, lexical, and hybrid retrieval modes behind the same candidate-search entry
point used by the live oracle and evaluations. Nomic remains the embedding baseline. Hybrid
is opt-in through configuration while we establish corpus-size and deployment latency limits.

## The hybrid request path

```mermaid
flowchart LR
    Q[Question] --> D[Workspace namespace + KB-filtered dense search]
    Q --> L[Scoped committed DB chunks + BM25]
    D --> F[RRF fusion + final cutoff]
    L --> F
    F --> H[Authoritative DB workspace and KB checks]
    H --> A[Numbered context + grounded answer validation]
```

The current implementation evaluates the branches sequentially. `ai/retrieval.py` owns mode
selection and fusion; `ai/rag.py` obtains live storage inputs and hydrates returned IDs. Both
use the existing chunk IDs, so a passage found by both branches becomes one fusion candidate.
No reranker or source-context headers are introduced in this experiment.

## BM25 and identifier handling

`ai/lexical.py` implements term-frequency saturation and document-length normalization with
k1=1.2 and b=0.75. Its positive IDF is `log(1 + (N - df + 0.5)/(df + 0.5))`; see the
[Lucene BM25 reference](https://lucene.apache.org/core/9_12_1/core/org/apache/lucene/search/similarities/BM25Similarity.html).
These constants were fixed before measurement, not selected by optimizing our 20 scored questions.

The tokenizer casefolds Unicode words, retains full identifiers with single underscores, and
adds snake/camel/acronym components. For example, `get_request_context` yields the full name
plus `get`, `request`, and `context`; `HTTPServer` also yields `http` and `server`. Punctuation
and leading/trailing underscore runs are ignored. Negation words are retained. This is lexical
normalization, not symbol resolution or a learned query rewrite.

Document length counts expanded tokens. Query terms are used once even if repeated; candidate
ties sort by ID. These policies mean the implementation is not score-identical to a Lucene
analyzer. No-overlap queries return no candidates instead of arbitrary zero-score documents.

Workspace/KB filters apply before document counts, document frequencies, and average lengths
are computed. Private or out-of-scope records must not change a scoped query's BM25 scores.
The index also checks its namespace against the request and copies metadata to avoid mutations
through caller-owned dictionaries.

## Why RRF combines ranks

Cosine and BM25 scores use different scales. We combine each candidate's one-based ranks:

`RRF(d) = sum(1 / (60 + rank_branch(d)))`

The constant 60 follows the initial setting in the
[original RRF paper](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf); it is configurable
and is distinct from the number of candidates. A result appearing in both branches accumulates
two contributions. Duplicates within one branch earn credit once, without compressing later
rank slots. Ties sort by ID. Final scores carry an explicit `rrf` score type and branch ranks
in metadata for diagnostics; they must not be interpreted as cosine similarity or probabilities.

In the recorded experiment, each hybrid branch can return 40 candidates and fusion selects five.
The live API defaults to eight final passages with a 40-candidate budget per branch. Retrieval
score magnitude does not prove that the generated answer is supported.

## Live data, scope, and failure behavior

The live lexical index is rebuilt from committed chunks in the requested KB for each request.
The SQL query checks workspace ownership on chunks, documents, sources, and the knowledge base.
After fusion, hydration checks that scope again, including for dense hits with erroneous vector
metadata. Deleted rows are skipped. This strengthens the previous workspace-only hydration seam.

Using DB rows directly avoids a second persistent index and its synchronization protocol. It
also adds a corpus fetch, tokenization, and index construction to each lexical/hybrid request.
This is a bounded small-corpus implementation, not a proven large-scale search backend. We must
measure deployment load before enabling it broadly or replacing it with a persistent backend.

`LEXICAL_MAX_CHUNKS` defaults to 5000. The query fetches at most limit+1 rows and fails explicitly
if the scoped corpus is larger. The ask endpoint returns HTTP 503 with a generic user message;
it does not rank a silently truncated corpus. No embedding call is made after that capacity
failure. `RETRIEVAL_MODE=dense` is an operational rollback that avoids the lexical corpus fetch.

Lexical-only mode does not construct/call the embedding provider or vector store. In hybrid
mode a dense service exception is propagated rather than silently changing the search algorithm.
An empty lexical match list is valid; fusion preserves dense rank order in that case.

Freshness here means the committed DB rows read for a request. The connector's existing external-ID skip
behavior is not repaired by this change; upstream source changes can still need the planned
incremental-ingestion work. No cache invalidation or persistent-index migration is claimed.

## Configuration and reproducible evaluation

```dotenv
RETRIEVAL_MODE=hybrid
RETRIEVAL_CANDIDATE_K=40
RETRIEVAL_RRF_CONSTANT=60
LEXICAL_MAX_CHUNKS=5000
```

The checked-in defaults retain dense mode. Choose lexical or hybrid explicitly for the live
application; restart the process after changing cached settings. `candidate_k` must accommodate
the final cutoff. All settings are read through the existing configuration module.

Run the ablation from the repository root:

```powershell
uv run python -m evals.hybrid --output docs/engineering/results/2026-12-17-hybrid-dev-k5.json
uv run pytest -q
uv run ruff check .
uv run mypy .
```

The runner embeds the frozen 79-passage corpus once and builds BM25 once. It then runs dense,
lexical, and hybrid search on the same 24 development questions (20 scored, four unanswerable).
The six reserved test questions remain unqueried. Model, dataset, and implementation changes
during a run cause failure. Reports include parameters, per-query source coordinates, final hit
scores and branch ranks, quality summaries, paired nDCG gains/regressions, and indexing times.
Passage text is omitted from this compact report; hashes and coordinates bind it to the frozen
source corpus for inspection.

Query timings include the retrieval operations used by that mode and passage lookup. They
exclude live SQL fetches and per-request lexical index construction. Lexical construction time
is recorded separately. Do not present the fixture latency as complete API latency. Relevance
judgments remain incomplete and independently unreviewed; no answer generation or entailment
check is part of this benchmark.

## Validation and review exercise

Tests cover hand-calculated BM25/RRF values, identifiers, empty matches, duplicate/tie behavior,
pre-ranking scope statistics, explicit failures, and no embedding calls in lexical-only mode.
Integration tests execute real SQLAlchemy joins and FastAPI ask requests against SQLite, with
JSONB adapted only in copied test DDL and model/vector services stubbed. They verify workspace
and KB exclusion, bad vector metadata, committed text changes, and HTTP 503 at capacity. These
are not PostgreSQL/Pinecone integration or production load tests.

Validation for this slice: 144 tests passed, repository-wide Ruff passed, and mypy passed for
91 source files. The ablation CLI's JSON export and default development-only selection are tested.

Before proceeding to reranking, inspect one query where fusion helps and one where it loses.
Use the branch-rank metadata to explain the final order. Then distinguish candidate recall,
ranking quality, and claim support: which stage would need to change for each failure?

## Recorded result

The [real development ablation](results/2026-12-17-hybrid-dev-k5.json) records nDCG@5 of
0.6176 (dense), 0.7484 (BM25), and 0.8101 (hybrid). Hybrid's annotated-span coverage is 0.8833,
versus 0.7167 for dense, with nine nDCG wins, one regression, and ten ties.
See [ADR 0002](decisions/0002-hybrid-retrieval.md) for the controls, regression analysis,
remaining candidate/ranking failures, timing limits, and decision to keep rollout opt-in.
