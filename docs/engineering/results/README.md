# Dense retrieval baseline — 2026-12-13

These are real local Ollama embedding runs over the existing synthetic fixture corpora. There is
no answer generation, Postgres, Pinecone, hybrid search, or reranker in these measurements. Runs
were serial, in the order shown below, using the default 450-word windows and 68-word overlap.

| Dataset / cutoff | Scored / total questions | Expected-document Recall@k | Document MRR@k | Document nDCG@k | Query p50 ms | Query p95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| [Ordinary / 1](2026-12-13-ordinary-k1.json) | 11 / 14 | 0.9091 | 0.9091 | 0.9091 | 47.93 | 80.06 |
| [Ordinary / 3](2026-12-13-ordinary-k3.json) | 11 / 14 | 0.9091 | 0.9091 | 0.9091 | 43.11 | 68.63 |
| [Hard / 1](2026-12-13-hard-k1.json) | 13 / 15 | 0.7692 | 0.7692 | 0.7692 | 45.05 | 55.24 |
| [Hard / 3](2026-12-13-hard-k3.json) | 13 / 15 | 1.0000 | 0.8718 | 0.9048 | 41.42 | 48.43 |

All scores are document-level proxies, not passage quality or factual support. Each scored
question has exactly one expected document. Other retrieved documents are unjudged; the JSON
reports expose that count and the limited-label Precision@k as well. Three ordinary and two hard
questions are labeled unanswerable and excluded from ranking averages. They are still retrieved
for timing; no abstention performance is measured by this runner.

## What the results actually tell us

The ordinary corpus has **five documents and five chunks**. The hard corpus has **three documents
and three chunks** with this chunker. At k=3, the hard run returns the entire corpus for every
question. Its perfect recall is therefore a saturation artifact, not proof of strong retrieval.
The lower MRR and nDCG still expose ordering errors, but this tiny corpus cannot validate a
production retrieval design. The existing "hard" label does not guarantee a demanding benchmark.

The ordinary miss at both cutoffs is:

> What two jobs must never run at the same time, and why?

Expected document: `gotchas`, which explicitly says the reconciler and `monthly-export` contend
on a database lock. The k=3 ranking is `runbook`, `contacts`, `decisions`; the needed document is
missing. This is a useful candidate-recall failure to revisit in later experiments. A reranker
limited to those three candidates cannot recover the missing evidence.

Three hard questions have low-ranked expected sources at k=3:

| Question | Expected document rank |
| --- | --- |
| What Elasticsearch index does catalog-search use? | 3 |
| What is the product catalog cache TTL? | 2 |
| What was the root cause of the auth token storm (INC-4502)? | 2 |

We inspected the source text for these questions; it contains the expected facts. That is an
initial error analysis, not a complete review of all possible relevant documents or passages.
Do not tune to these examples and then present performance on them as held-out results.

## Reproducibility and limits

Model: `nomic-embed-text:latest`, configured dimension 768, with `search_document:` and
`search_query:` prefixes. The resolved model digest for all four runs is:

```text
0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f
```

The source hash for all runs is:

```text
aa7251500cfb3b955ba1928a3c103eb0ce2f1d468568cc46d0a44da13f58f790
```

The reports identify a dirty working tree at starting git revision `77ed967`; that revision alone
does not contain this implementation. Preserve the accompanying code. The JSON files also retain
full dataset hashes, Python/platform, UTC timestamps, model identity, chunking configuration,
per-query results, and indexing time. Source hashes cover the evaluation/search implementation,
configuration, and lockfile, not the complete machine environment.

Each query timing includes embedding, in-memory exact search, and document mapping. Indexing and
generation are excluded. The query model can be warmed by the preceding indexing step. We did
not control cold/warm caches, other machine workloads, or repeated-run variance; no hardware
resource or throughput study was performed. With only 14/15 samples, p95 is especially unstable
(nearest rank picks the maximum here). These figures are observations, not production SLOs or
evidence that k=3 is faster than k=1.

The next evaluation slice must add many more distractors, stable source-span judgments, multiple
relevant passages, developer questions, and a held-out split. Keep this small fixture benchmark
as a diagnostic regression check, and use the developer baseline for model/retriever decisions.

Validation for this implementation: 68 tests passed; repository-wide Ruff passed; mypy passed
for 78 source files. See [retrieval evaluation](../02-retrieval-evaluation.md) for formulas, policies, and commands.

## Developer passage baseline — recorded 2026-12-13

The [development report](2026-12-13-developer-dev-k5.json) evaluates the frozen KT source
snapshot: 54 Python files, 79 passages, and 24 development questions. Twenty questions have
positive evidence judgments; four unanswerable questions are excluded from ranking averages.
The six reserved test questions have not been queried. Labels were checked by Codex against
source; independent human review remains pending.

| Metric at k=5 | Measured value |
| --- | --- |
| Passage Recall | 0.7083 |
| Passage Precision under incomplete judgments | 0.1800 |
| Passage MRR | 0.6433 |
| Passage nDCG | 0.6176 |
| Annotated positive-span coverage | 0.7167 |
| Query p50 / p95 | 93.72 / 160.59 ms |
| Embedding and index insertion | 99.07 s |

This uses Nomic with the same digest as the earlier runs and exact in-memory search. The corpus
and judgment unit differ from the prose fixtures, so their scores are not an improvement
comparison. Unjudged passages receive zero gain but are not established negatives; review
candidate pools before using these figures for a final model choice.

Dense search misses labeled evidence for `kt-005` (out-of-range citation behavior), `kt-011`
(embedding defaults), `kt-013` (stale connector content), and `kt-024` (document uniqueness and
scoping). It partially covers the cross-file evidence for transactions, queued ingestion, source
polling, and seeded request identity. These are development diagnostics, not held-out findings.

See [developer benchmark](../03-developer-dataset.md) for span mapping, overlap effects, and review limits.
The dataset implementation passed 91 tests, Ruff, and mypy over 82 source files. The first run
exposed a JSON-export bug; it was fixed and regression-tested before this successful report
was saved. Timings are a single serial observation with uncontrolled cache/machine state.

## Explicit no-truncation model baseline — 2026-12-17

The [fresh Nomic report](2026-12-17-nomic-dev-k5.json) uses the same developer snapshot and
quality settings, explicitly disables input truncation, validates every vector, and records
model resources. Passage Recall/MRR/nDCG and evidence coverage exactly reproduce the December 13
values. All 79 passages were admitted without truncation errors.

This run observed query p50/p95 of 71.72/84.89 ms and 93.73 seconds for embedding/index insertion.
Ollama reported a 274,302,450-byte F16 artifact, 389,577,440 bytes resident after the run,
zero GPU residency, and a runtime context length of 2048. Residency is not peak memory or OS RSS.
The raw float32 vector estimate is 242,688 bytes, excluding metadata and index overhead.

This is the baseline for the [model-profile experiment](../04-model-selection.md). The earlier
report lacks the explicit truncation/resource controls, so the comparator requires two fresh
reports. Different single-run latency observations do not establish an optimization: machine,
cache, and background-download activity were not controlled. No candidate result or model
promotion is established by this Nomic-only measurement.

## Initial model comparison — 2026-12-17

The [Qwen development run](2026-12-17-qwen3-dev-k5.json) and
[paired comparison](2026-12-17-model-comparison.json) are now recorded. Qwen's passage nDCG@5
is 0.7456, recall 0.8333, and annotated-span coverage 0.8417. Against the fresh Nomic run,
nDCG improves for eight questions, regresses for one, and ties for eleven. The missed orphan-vector
handling question is documented alongside the wins.

Qwen's observed query p95 is 305.43 ms, index time 286.10 s, and post-run residency approximately
1.24 GB, all higher than Nomic here. These are single CPU runs, not controlled load results.
See [ADR 0001](../decisions/0001-embedding-model.md) for the full table and provisional decision
to retain the Nomic production default. Labels still need independent review; test questions
remain reserved. No result or artifact from the stalled download attempts was used as a model score.

## Dense / BM25 / hybrid ablation — 2026-12-17

The [three-way report](2026-12-17-hybrid-dev-k5.json) keeps Nomic, the frozen corpus, judgments,
and development questions fixed. Dense/BM25/hybrid nDCG@5 is 0.6176/0.7484/0.8101; positive-span
coverage is 0.7167/0.8583/0.8833. Hybrid has nine nDCG wins, one regression, and ten ties against
dense. No reserved test questions were queried or labels changed after measurement.

This runner builds indexes once. Its query timings exclude the live DB fetch and lexical rebuild;
BM25 construction alone was 280.99 ms on this small corpus. Therefore the sub-millisecond lexical
query observations must not be presented as complete API latency. Live mode remains opt-in pending
load and label review. See [ADR 0002](../decisions/0002-hybrid-retrieval.md) and
[hybrid retrieval](../05-hybrid-retrieval.md) for controls, source-level error analysis, and operational limits.

## Cross-encoder reranking — 2026-12-19

The [reranking report](2026-12-19-reranking-dev-k5.json) and
[frozen hybrid pools](2026-12-19-reranking-dev-k5-pools.json) isolate ordering changes on the
same development corpus and candidate IDs. The 40-candidate pools have passage recall 0.9750
and annotated-span coverage 0.9833; the missing transaction-scope passage cannot be recovered
by reranking. The pool-constrained labeled nDCG@5 upper bound is 0.9807.

| Final measure at k=5 | Hybrid RRF | MiniLM cross-encoder |
| --- | --- | --- |
| Passage Recall | 0.8750 | 0.9250 |
| Passage MRR | 0.8375 | 0.7350 |
| Passage nDCG | 0.8101 | 0.7704 |
| Annotated positive-span coverage | 0.8833 | 0.9333 |
| Serial query p50 / p95, ms | 62.47 / 72.90 | 10525.52 / 13882.53 |

Reranking improves evidence coverage but regresses graded ordering: four nDCG wins, five
losses, eleven ties, paired mean delta −0.0397. It recovers both labeled uniqueness/scoping
passages for `kt-024`, but drops the annotated scope-check passage for `kt-001` from the final
five. These results retain `RERANK_ENABLED=false`; a cross-encoder is an evaluated option,
not an assumed improvement.

The pinned MS MARCO MiniLM L6 model ran on CPU with two inference threads, 512-token pairs,
64-token passage-window overlap, batch size eight, and maximum window-logit aggregation.
All 2406 windows over 960 candidates were scored without silent truncation. Asset hashes,
model revision, runtime versions, limits, original ranks, final logits, per-query diagnostics,
and source coordinates are saved. Initialization took 420.99 ms separately; model file size
is 91,011,230 bytes, not a RAM measurement.

One serial run does not establish a production latency budget. The reported query timings
exclude live SQL, per-request lexical construction, initialization, and generation; the first
scoring request is cold and background/cache conditions are uncontrolled. Only development
questions ran. Labels remain incomplete and independently unreviewed; the six reserved test
questions remain unqueried. All 173 tests, Ruff, and mypy over 96 source files pass.
See [ADR 0003](../decisions/0003-cross-encoder-reranking.md) and
[cross-encoder reranking](../06-cross-encoder-reranking.md) for failure policy, tradeoffs, and replay commands.

## Lexical headers and bounded parent context — 2026-12-19

The [structured-context report](2026-12-19-structured-context-dev-k5.json) compares raw/header
BM25 in hybrid search and independently compares budget-only/parent-expanding assembly.
Original dense inputs, corpus, labels, top five anchors, branch budget 40, and maximum context
size (16,384 UTF-8 bytes / 12 chunks) are held fixed.

Headers tie raw hybrid nDCG@5 at **0.8101**, with 20 scored ties; two ordered result lists
change in unjudged positions. All four context variants have positive-span coverage **0.8833**
and passage recall **0.8750**. Parent expansion adds 13 raw-context siblings and increases
mean bytes from 13,537.21 to 14,873.75 (about 9.87%) without labeled evidence recovery.
The 16 KB budget skips four unjudged raw anchors; expansion never displaces a fitting anchor.

The frozen corpus is Python-only, so measured headers are paths used as titles. Markdown
sections have functional tests, not a retrieval-quality result. Missing evidence in another
file or another parent pair remains inaccessible; one relevant sibling for `kt-024` is also
blocked by the byte cap. Unjudged added/skipped passages are not known irrelevant, and no
generated-answer quality is measured.

Raw/header query p50/p95 is 66.71/83.35 ms and 65.42/71.88 ms. These single serial timings
exclude live DB/header reads, lexical rebuilding, sibling fetches, and generation; they do
not establish a speedup or a production SLO. Only development queries ran, with six test
questions still reserved and independent human review pending. All new flags remain off.
Validation: 192 tests, Ruff, and mypy over 100 source files pass. See
[ADR 0004](../decisions/0004-structured-context.md) and [structured context](../07-structured-context.md).

## Repository source-resolution smoke — 2026-12-19

The [snapshot smoke report](2026-12-19-snapshot-smoke.json) records real Git capture of
`ai/chunking.py` at commit `024e6835a1d07d2ff63a3dd539155a03cba8f8e3`, real Nomic embedding,
snapshot publication, live hybrid retrieval, and resolution of the original lines 1–53.
The resolved blob is `1b56b2b3f5a87ec98499a03275b6fab2cac8d6ac`; source hashes and character
bounds bind the returned text to the captured file. The report pins the embedding digest,
prefixes, source commit/tree, manifest digest, and measured implementation hash.

This run uses one file/one child, isolated SQLite with copied JSON-compatible DDL, and
in-memory exact vectors. It writes no application DB/persistent vectors and generates no
answer. Its timings describe only that serial functional trace; they are not retrieval-quality
scores, complete API latency, or PostgreSQL/Pinecone load measurements. No golden-set or
reserved test questions were used as a new model-selection evaluation.

Publication/failure tests separately exercise updates, deletes, renames, old source lookup,
scoping, stage isolation, conflicts, restore, invalid vectors, and integrity failures. All
241 tests, Ruff, and mypy over 110 files pass. The new migration is round-trip tested on
representative SQLite legacy tables and compiled for PostgreSQL, but the configured local
PostgreSQL login is rejected and the application DB migration is not applied. See
[ADR 0005](../decisions/0005-versioned-source-provenance.md) and
[source provenance](../08-versioned-source-provenance.md) for reproduction and remaining rollout gates.

## AST-aware code chunking — 2026-12-20

The [three-way development report](2026-12-20-code-chunking-dev-k5.json) keeps frozen source
labels, Nomic, hybrid controls, and final k=5 fixed. Legacy windows/raw lines/AST produce
79/78/436 children with mean sizes 263.34/244.92/43.82 words. Complete source-span union
coverage@5 is **0.8833/0.8333/0.4750**; first-completed-span MRR is 0.8375/0.8333/0.5267.

AST has zero coverage wins, eleven losses, and nine ties. Parent expansion leaves coverage
unchanged while adding context bytes. Coarse file nDCG is 0.8896/0.8540/0.7977, a separate
file-level diagnostic rather than the earlier passage nDCG. Right-file/wrong-function hits
explain several AST misses; union coverage prevents duplicate or partial fragments from
being reported as complete evidence. No labels were tuned and six test questions stay reserved.

All variants share a maximum 16 KB / 12-child context budget but consume different amounts.
AST anchors average 4253.38 bytes, versus 13537.21 for legacy windows. Therefore a fixed five
much smaller chunks is not an equal-context comparison. Word windows remain the default;
symbol/module context and budget-aware selection require separate measured experiments.

The [AST snapshot smoke](2026-12-20-ast-snapshot-smoke.json) independently exercises real Git,
Nomic, AST publication, live hybrid retrieval, and exact source lookup on one committed file
with six children. It uses isolated SQLite/in-memory vectors, generates no answer, and does
not modify the application DB/index. Real PostgreSQL application is still pending a valid
local connection. All 263 tests, Ruff, and mypy (115 files) pass. See
[ADR 0006](../decisions/0006-python-ast-chunking.md) and [AST chunking](../09-python-ast-chunking.md).

## Claim/evidence NLI — 2026-12-20

The [claim-verification report](2026-12-20-claim-verification.json) evaluates the pinned
FP32 `cross-encoder/nli-deberta-v3-xsmall` model on 48 synthetic prose pairs: 24 calibration,
24 audit. Selection uses calibration only, requiring zero false supports and at least four
accepted claims, then maximizing supported coverage, accuracy, and stricter thresholds.
This selects entailment 0.98 / contradiction 0.95 / margin 0.15. Verification remains off.

| Audit metric, 24 examples | Baseline 0.90/0.90 | Selected 0.98/0.95 |
| --- | --- | --- |
| Supported citation precision, one link per claim | 6/7 | 6/6 |
| Supported-claim coverage | 6/6 | 6/6 |
| False supports | 1 | 0 |
| Three-way accuracy | 20/24 | 23/24 |
| Abstention precision / recall | 1.0 / 0.9444 | 1.0 / 1.0 |

The baseline falsely accepts "CSV export first appeared in version 8" from "version 8
supports CSV export" (entailment 0.9559). The selected policy withholds it. A remaining
audit error labels an unresolved temporary/original-file distinction as contradiction;
both contradiction and insufficient cause abstention, but they are different diagnoses.
Six accepted examples and author-written labels cannot establish general reliability.
The report includes confusion counts, per-case scores, implementation/dataset/model hashes,
and short-pair serial CPU timing. No retrieval or generated-answer quality is measured there.

The [answer smoke](2026-12-20-claim-answer-smoke.json) separately runs real local Qwen
generation and NLI through the shared live function. It accepts a stated retry-limit claim
with an exact citation mapping and abstains on an uncovered backup policy. Both acceptance
checks pass; two examples do not estimate answer quality. It makes no production DB/vector
writes and does not apply the pending PostgreSQL migration.

All 301 tests, Ruff, and mypy (123 files) pass. See
[ADR 0007](../decisions/0007-claim-evidence-verification.md) and
[claim verification](../10-claim-verification.md) for reproduction, contracts, error analysis, code
boundaries, independent label review, and remaining enablement gates.

## Server-derived Python source facts — 2026-12-20

The [initial run](2026-12-20-source-facts-smoke-initial.json) and
[single-schema rerun](2026-12-20-source-facts-smoke-single-schema.json) capture committed `ai/retrieval.py`
at `efb1637`, publish with actual Nomic embeddings to isolated storage, and exercise live
hybrid retrieval plus current-source catalogue construction. Eight deterministic contract
checks pass in each: a genuine fact is accepted; forged IDs, extra assertions, wrong
citations, behavior claims, prose-on-code claims, uncatalogued chunks, and changed commits
are withheld. These are functional contract checks, not held-out quality measurements.

Actual Qwen generation initially selects the correct default fact but omits the required
`kind`. The parser rejects the malformed claim and abstains. Implementation `bec890c`
preserves that failure. The prompt correction supplies one explicit contract and complete
copyable claim objects; it does not infer a missing `kind` or weaken source checks.

The rerun passes generation acceptance: `reciprocal_rank_fusion` declares the scalar literal
default `rank_constant=60` at lines 24-46, with full commit/blob/path/character provenance.
Both runs use the same source revision, question, expected fact, Nomic digest, and Qwen digest.
The source catalogue has eight entries. Rerun publication/retrieval/source lookup are
3549.62/115.95/7.35 ms. CPU generation plus verification is **108.83 seconds**, versus
115.45 seconds initially. These single-run timings are not p50/p95 or a controlled latency
improvement; cache state is uncontrolled and the prompts differ.

The [initial prose regression](2026-12-20-source-facts-prose-regression-initial.json) separately
checks real generation/NLI for the stated retry limit and uncovered backup policy after
the prompt change. It exposes an invented fact ID when no catalogue exists, which validation
rejects; the uncovered question still abstains. Reports identify the measured implementation. The older failure report
intentionally identifies its earlier implementation. No production DB/vector writes occur.

The final evidence-dependent prompt offers the source-fact variant only with a real server
catalogue. The [final prose regression](2026-12-20-source-facts-prose-regression.json) passes
both checks: a supported five-attempt declaration is accepted through actual NLI, and the
uncovered backup question abstains. The [final source run](2026-12-20-source-facts-smoke.json)
passes the same source question and eight contract checks with the final implementation:
publication/retrieval/source lookup are 4040.74/89.76/5.64 ms and generation/verification
is 102.36 seconds on CPU. Both final reports match the final measured code. Earlier failures and the
intermediate success retain their own implementation hashes; all reports are developmental
functional checks. Validation remains strict, including required `kind` and exact fact IDs.

All 322 tests, Ruff, and mypy (127 files) pass. Verification and AST publication defaults
stay unchanged: verification off, word publication default. These syntax checks establish
neither runtime behavior nor complete question answering. See
[ADR 0008](../decisions/0008-python-source-facts.md) and
[source facts](../11-python-source-facts.md) for reproduction and remaining gates.

## Document embedding cache and stage timing — 2026-12-20

The [real report](2026-12-20-embedding-cache.json) measures ten serial requests per variant
after model warmup, with two unique frozen file inputs and two duplicates per request.
Disabled/empty/warm p50 is **2059.91/2564.69/168.54 ms**; p95 is
**2336.67/2708.96/226.60 ms**. Empty-cache identity/caching overhead makes misses slower than
the disabled case here. Warm requests avoid inference, retaining inventory verification.

All paired empty/warm outputs are exactly equal in values/order; failures are zero.
Two retained vectors consume 12,288 packed bytes. Small corpus, serial concurrency,
uncontrolled CPU state, and warmed model limit interpretation. These are document service
timings, not cold model startup, application DB/vector throughput, full-answer load, or
retrieval-quality results. Cache reuse stays disabled by default.

All 346 tests, Ruff, and mypy (133 files) pass. Earlier approval-review timeouts are resolved.
See [embedding cache](../12-embedding-cache-and-traces.md) and
[ADR 0009](../decisions/0009-document-embedding-cache.md).

## Read-only developer tools — 2026-12-20

The [code-discovery smoke](2026-12-20-code-discovery-smoke.json) captures committed
`ai/retrieval.py` at `632356b`, publishes with real Nomic embeddings to isolated storage,
and exercises the symbol API and GET-only CLI through the actual FastAPI TestClient.
The CLI symbol result equals the API result, every match carries the captured revision,
and source fetch returns original current text. The combined API/CLI section takes
171.60 ms for this single example. No generation or production DB/vector writes occur.

This is functional evidence for restricted positive definition lookup. It is not a
network-server, scale, retrieval-quality, MCP, or coding-agent evaluation. The API marks
coverage incomplete. 358 tests pass with AI services unavailable; Ruff and mypy (136 files)
pass. Both hosted Windows/Linux jobs subsequently pass for `87a142f` in
[run 50670290359](https://github.com/M-adeelnasir/kt-platform-api/actions/runs/50670290359).
See [developer tools](../13-read-only-developer-tools.md).

## MCP and resumable investigation smoke — 2026-12-20

The [MCP report](2026-12-20-mcp-investigation-smoke.json) captures committed
`ai/retrieval.py` at `87a142f`, publishes actual Nomic embeddings to isolated storage,
and calls the official `mcp==2.4.0` client/server against the real FastAPI application
through ASGI transport. Three tools are discoverable with typed versioned results and
read-only annotation hints. The investigation resolves exact current definition evidence
in two calls. Checkpoint resume refetches evidence and completes in four cumulative calls;
one deliberately injected transient lookup failure recovers in three calls.

The simpler direct two-read path takes 66.89 ms; the MCP investigation takes 27.29 ms.
These are single serial observations with the direct path first and warmed state for
later calls. They do not measure protocol overhead, demonstrate a speedup, or establish
p50/p95. There is no model-driven agent, IDE, production service, or load evaluation.
Production DB/vector writes and answer generation are absent. The report records its
measured implementation identity and correlated async tool/workflow/API traces.

Tests separately launch real stdio discovery, propagate actual SDK cancellation, exercise
retry/call/deadline limits, reject stale evidence, and check CLI checkpoint behavior.
382 tests pass with AI services unavailable; Ruff and mypy (143 files) pass. CI now
installs the optional agents extra on Windows and Linux. See
[MCP and investigations](../14-mcp-and-resumable-investigations.md) and
[ADR 0011](../decisions/0011-mcp-and-bounded-investigations.md).

## Cross-file import/reference smoke — 2026-12-20

The [reference report](2026-12-20-python-references-smoke.json) captures `ai/retrieval.py`
and `evals/harness.py` at `34b3a4c`, publishes ten AST chunks using real Nomic embeddings
to isolated storage, and exercises the reference API plus official MCP SDK. It locates
the `retrieve_candidates` import at `evals/harness.py:24` and candidate load at line 82.
Both API/MCP results agree and both original spans match fetched current source. Two
files are checked, with zero skipped files or uncovered candidate spans.

Publication/retrieval take 5,179.90/70.38 ms and the full reference section takes 314.31 ms,
including direct/MCP lookups and evidence reads. This is a functional smoke with one
target on two files, not reference recall, task success, p50/p95, protocol overhead, or
an autonomous agent/load evaluation. All name uses remain candidates and coverage remains
incomplete. No production DB/vector writes or answer generation occur. The report records
the measured implementation identity and correlated API/tool traces.

418 tests pass with AI services unavailable; Ruff and mypy (148 files) pass. New tests
include aliases, relative packages, Unicode, shadowing, unsupported forms, both policies,
retirement, scope isolation, changed snapshot views, tampering, module collisions,
resource limits, typed-response rejection, and real API/CLI/MCP parity. See
[import and reference discovery](../15-python-import-reference-discovery.md) and
[ADR 0012](../decisions/0012-python-import-reference-candidates.md).

## Bounded lexical code-search smoke — 2026-12-20

The [search report](2026-12-20-code-search-smoke.json) captures `ai/retrieval.py` and
`evals/harness.py` at `5a590cd`, publishes ten AST chunks with actual Nomic embeddings to
isolated storage, and exercises real API/official-MCP search. The exact-path
`retrieve_candidates` query scans four chunks and ranks one hit starting at line 50.
Its clipped excerpt equals fetched current source. API/MCP results, directory-prefix
filtering, and a missing-path check pass. Search itself uses BM25 without model inference.

Publication/retrieval take 6,069.48/86.11 ms. The complete search section takes 481.19 ms,
including direct/MCP calls, source reads, and filter checks. These single observations do
not establish p50/p95, protocol overhead, ranking quality, scale, or agent task success.
Coverage stays incomplete; a lexical hit can be a comment/string rather than a definition.
No production DB/vector writes or answer generation occur. Measured code identity and
correlated source/retrieval/tool traces are recorded.

448 tests pass with AI services unavailable; Ruff and mypy (152 files) pass. New cases cover
query/result contracts, both policies, deterministic ranking, current/history and scope
boundaries, literal path prefixes, filtering before capacity, corruption/changed views,
Unicode clipping, real API/CLI/MCP parity, and wrong response echoes. See
[code search](../16-bounded-code-search.md) and
[ADR 0013](../decisions/0013-bounded-lexical-code-search.md).

## HNSW/ANN and vector quantization studies — 2026-12-21

The paired [ANN report](2026-12-21-ann-study.json) and
[quantization report](2026-12-21-quantization-study.json) use a committed
[FP32 Nomic bundle](../../../evals/datasets/kt_developer_v1_nomic_vectors.npz): 79 passages
at 768 dimensions and 24 development queries, with full dataset/source/model/prefix/query
identity. The 299,280-byte archive enables offline reruns. Preparing it took 101.52 s,
excluded from index timing. The six reserved test queries remain unevaluated.

Both studies also use independent normalized Gaussian vectors: 8,192 documents and
128 queries at 128 dimensions, seed 20261220. Each variant has 120 timed KT requests
(five repeats) and 384 synthetic requests (three repeats), plus one excluded warmup.
Detected BLAS/OpenMP pools and Faiss are controlled to one thread. Timings include wrapper
validation/native search and optional reranking, without embedding, SQL, network, or
generation. The reports preserve every sample/ranking and measured code/input identities.

In the ANN study, exact KT p50/p95 is 0.0424/0.0720 ms with nDCG@5 0.6176. M8/ef8 loses
exact neighbors (recall 0.9333) even while development nDCG slightly increases to 0.6233,
illustrating that neighbor and relevance quality differ. On synthetic data, M16/ef32 gives
recall 0.5406 at p50 0.0983 ms versus exact 0.1612 ms. M16/ef128 reaches 0.8969 at
0.2179 ms and consumes more serialized bytes. No production tuning follows.

All quantized KT variants retain tested exact neighbors and nDCG. Exact/SQ8 p50 is
0.0431/0.0957 ms; native serialized bytes are 242,733/66,897. Fourfold exact reranking
retains another 242,688 FP32 bytes, increasing counted SQ8 payload to 309,585. Synthetic
SQ8 recall is 0.9844, while HNSW+SQ8 is 0.5469. Reranking restores the tested exact sets
but costs 5,243,985 bytes including originals versus exact 4,194,349; this is not a general
candidate-coverage guarantee. FP16/SQ8 are slower than FP32 here despite smaller encodings.

Serialized size plus retained originals is not peak RSS. These are warm serial CPU studies
with small development labels awaiting review and a separate unlabeled synthetic workload,
not production service/scale/agent results. Existing providers, precision, and defaults stay
unchanged. All 474 tests, Ruff, mypy (156 files), and lock consistency pass locally. See
[ANN study](../17-ann-recall-and-hnsw.md), [quantization study](../18-vector-quantization.md),
[ADR 0014](../decisions/0014-offline-hnsw-study.md), and
[ADR 0015](../decisions/0015-vector-quantization-study.md).
