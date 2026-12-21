# KT engineering roadmap

Updated: 2026-12-21. Starting checkout: `77ed967`.

Build the ability to independently design, implement, evaluate, debug, and operate evidence-aware
retrieval and developer tools. KT is our working system. Each milestone must improve an actual
application path and produce something Adeel can explain and reproduce.

Planning assumptions: 5–8 hours per week; comfortable with Python, tests, vectors, and retrieval
basics. Emphasize engineering tradeoffs and failure analysis. This is a multi-month learning track;
the earlier four-week proposal is not our delivery commitment. Re-estimate after two milestones.

## Evidence and scope

The supplied conversation contains Patric's messages and an earlier AI-generated repository review.
Treat the messages as requirements evidence and the review as hypotheses until checked. This plan
uses the local backend checkout; the other repositories have not been independently reviewed here.
The first document-level fixture baseline is now recorded; no retrieval improvement, model
superiority, hiring outcome, or production readiness is established.

Patric explicitly asked for six retrieval improvements. His later message identifies developer
tools, multidimensional discovery, provenance, claims, orchestrators, skills, and IDE-grade tooling
as his company's focus. The developer-tool milestones below are our interpretation of that focus,
not an internal Pixiray specification. Continue KT's knowledge-transfer product while building
reusable retrieval and evidence components underneath it.

## Verified starting point

| Area | Observation at the starting checkout | Consequence |
| --- | --- | --- |
| Live retrieval | `ai/rag.py:retrieve` embeds one query and asks the vector store for top 8, filtered by KB in the workspace namespace | No lexical branch, fusion, or reranker in the live path |
| Embeddings | `ai/embedder.py` uses Nomic document/query prefixes; `config/settings.py` defaults to `nomic-embed-text:latest`, dimension 768 | Preserve the baseline; pin its artifact/version before comparing models |
| Batching | `core/ingest.py` already embeds a document's chunks in one call | Add bounded batches, cache keys, validation, and measurements; batching is not entirely missing |
| Chunking | Ingestion calls the 450-word, 68-word-overlap window in `ai/chunking.py`; alternatives live in `ai/chunkers.py` | An experimental chunker is not yet a production choice |
| Grounding | Malformed JSON returns uncited raw text with `abstained=False`; citation types are coerced; person context assumes ownership | Milestone 0 fixes the response boundary and removes that attribution assumption |
| Evaluation | 14 ordinary and 15 hard fixture questions; `evals/run.py` runs the ordinary set, `evals/ab_chunking.py` runs the hard set | 29 available questions does not mean one 29-question evaluation |
| Eval/live parity | `evals/harness.py` builds its own in-memory dense retrieval; only generation is shared with the live path | Share retrieval logic, then add adapter integration tests |
| Metrics | Existing `retrieval_recall` is an expected-document hit rate; fact coverage uses substrings; citation rate checks presence | These do not establish passage recall, ranking quality, or claim support |
| Source refresh | `core/connectors.py:sync_source` skips an existing external ID | Changed content can remain stale; update/delete/version behavior needs tests |
| GitHub ingestion | `connectors/github.py` imports activity, issues, PRs, and READMEs rather than source files | A repository snapshot and symbol index are new capabilities |
| Provenance | `Document`/`Chunk` store IDs, text, URL/title, and ordinal, but no commit/line/symbol identity | Add immutable source references before claiming precise code citations |
| Isolation/auth | Vector namespaces and scoped DB repositories exist; `app/deps.py` resolves a seeded default member | Preserve scoping and test it; real identity and authorization remain needed for shared deployment |

## Complete coverage of Patric's six requests

| Explicit request | Milestones | Evidence required |
| --- | --- | --- |
| MTEB shortlist → own benchmark → documented model decision | 1, 2 | Task-specific shortlist, pinned models, held-out results, latency/memory/dimension/cost table, decision record |
| BM25/sparse + dense → RRF → cross-encoder in production | 3, 4 | Same retrieval engine exercised by API and evaluator; dense/lexical/hybrid/reranked ablations |
| Parent/child retrieval + title/section context | 5 | Original evidence preserved, context budget enforced, parent expansion and boundary tests, measured comparison |
| Recall plus MRR/nDCG and a larger golden set | 1 and every later milestone | Passage-level relevance judgments, graded relevance, frozen splits, per-category results |
| Citation entailment rather than cosine similarity | 7 | Claim/evidence labels, contradiction and negation tests, calibrated NLI decision, separate code checks |
| Batch/cache embeddings, HNSW/quantization study, p50/p95 | 2, 8 | Cache correctness, bounded batches, stage traces, cold/warm load report, supported index tuning experiments |

## How we work together

Use the same loop for each milestone:

1. **Frame:** choose one real developer question or failure; write the acceptance criteria first.
2. **Explain:** Adeel describes the current path, options, expected tradeoffs, and a prediction.
3. **Design:** draw the interfaces/data flow and choose the smallest useful vertical slice.
4. **Build:** implement together in KT; preserve workspace/KB boundaries and migration compatibility.
5. **Challenge:** test malformed inputs, unavailable dependencies, stale data, and relevant isolation cases.
6. **Measure:** compare against a pinned baseline; report regressions and uncertainty as well as wins.
7. **Document:** record commands, environment, results, decision, alternatives, and remaining limitations.
8. **Teach back:** Adeel explains the design, reads a trace, diagnoses a failure, and makes a small change.

Automated checks passing and understanding the topic are separate completion gates. A useful weekly
budget is 1–2 hours of design/reading, 2–3 hours of implementation, 1–2 hours of testing/reporting,
with any remaining time for review. Finish one milestone before adding another major subsystem.

## Milestones in dependency order

| ID | Learn and decide | Implementation in KT | Completion gate |
| --- | --- | --- | --- |
| 0 — Trust boundary | Schema validity vs reference validity vs semantic support; fail-closed behavior vs availability | Strict grounded-output parsing; safe abstention; explicit-evidence attribution prompt; regression tests | Invalid outputs never surface as answered claims; valid answers still work; explain why this cannot prove support |
| 1 — Evaluation foundation | Hit rate vs recall; MRR vs nDCG; qrels, leakage, reproducibility | Stable evidence IDs; pure ranking metrics; retrieval-only runner; shared retrieval entry point used by live API and eval | Hand-calculated metric cases pass; current dense baseline recorded; one live-path integration test; initial 30 reviewed developer questions |
| 2 — Model selection | MTEB/CoIR task fit; prefixes/tokenization; dimension, resources, licensing, cost, migration | Benchmark current Nomic plus a small dated shortlist; separate reranker shortlist; pin artifacts; validate vectors and batch sizes | ADR chooses models using local quality/latency/cost evidence; migration and rollback tested; no winner assumed |
| 3 — Hybrid candidates | BM25 tokenization, identifier splitting, exact symbols, RRF rank constant vs result count | Scoped lexical search + dense search + deterministic RRF; retain original query and identifiers; bounded candidate counts | BM25-only, dense-only, and fused results reported; identifier/negation tests; no cross-KB/workspace results from either branch |
| 4 — Production reranking | Bi-encoder vs cross-encoder; candidate recall ceiling; truncation, latency, failures | Rerank fused candidates in live retrieval; configurable enablement and budgets; explicit timeout/unavailability behavior | Eval and live request both exercise reranker; passage evidence stays traceable; quality/latency ablation justifies default |
| 5 — Structured context | Child precision vs parent context; section paths; tokenizer budgets; code boundaries | Contextual title/section headers for search; parent IDs and bounded expansion; Python AST-aware code chunks after snapshot import exists | Original source is unchanged; boundary and parent tests; compare windows, context headers, expansion, and code chunks separately |
| 6 — Provenance and freshness | Evidence identity, commit consistency, idempotency, updates/deletes, DB/vector consistency | Read-only allowlisted repository snapshot ingestion; commit/blob/path/line metadata; incremental change detection; retry/reconciliation strategy | Update/delete/rename/retry tests; exact source retrieval at indexed commit; stale versions cannot silently support current claims |
| 7 — Claims and verification | Relevance vs entailment; premise/hypothesis order; neutral vs contradicted; calibrated abstention | Atomic claims tied to exact evidence; NLI for prose; symbol/source checks and isolated tests for code behavior; supported/contradicted/insufficient status | Negation/numeric/version/ownership challenge set; citation support precision and coverage; error analysis; never call NLI a proof of code execution |
| 8 — Performance and operation | Tail latency, load, cache invalidation, ANN recall, quantization tradeoffs, service budgets | Bounded embedding batches/cache; stage timing and traces; retrieval-only and full-answer load runs; supported ANN tuning | p50/p95 with request count, concurrency, failures, hardware, corpus size and cache state; quality/resource tradeoff report |
| 9 — Developer discovery | Definitions vs references; lexical matches vs resolved symbols; static-analysis limits; multi-hop evidence | Python symbol index, imports and bounded dependency traversal; code/docs/history filters; query routing/decomposition only where evaluated | Answer cross-file developer questions at one revision; ambiguous/dynamic references marked; hard-case evidence coverage measured |
| 10 — Agent interfaces | MCP contracts, CLI/API ergonomics, tool budgets, pagination, cancellation, access control | Read-only `search_code`, `get_source`, `find_symbol`, then bounded `find_references` and history tools; CLI/API share engine | One coding-agent integration demo; schema/error/timeout/isolation tests; exact versioned source and bounded output |
| 11 — Orchestration and skills | Deterministic flow vs agent routing; state, retries, resumability, evaluation of tool use | One small developer investigation workflow; typed state and evidence ledger; bounded steps; reusable instructions with tool contracts | Resume/retry/cancel tests; observable traces; compare to simpler workflow; no uncontrolled tool execution |
| 12 — Delivery and independence | CI, reproducible environments, threat boundaries, incident debugging, technical communication | CI for lint/types/unit tests; service integration gates; explicit auth before shared deployment; reproducible demo and report | Clean-checkout instructions work; full requirement traceability; Adeel can reproduce results, diagnose failures, and defend decisions |

Dependencies: 0 → 1 → 2 → 3 → 4. Design provenance in 1; complete snapshot import in 6 before
the code-specific part of 5. Milestones 5–7 may need small interleaved slices. Start timing in 1,
not only at 8. Isolation, typing, tests, migrations, and observability apply throughout.

## Evaluation design before optimizing

Preserve the existing fixture sets for regression checks. Build a separate developer dataset from
a pinned KT snapshot; it must include questions with several relevant passages, plausible
distractors, unanswerable requests, and conflicting or outdated versions. Start with 30 reviewed
questions to debug the runner, then grow toward 100–150 carefully reviewed questions. This is an
initial target, not a claim that 150 questions establish broad reliability.

Each item needs a question ID, category, source revision, answerability, expected claims, stable
evidence spans, and relevance judgments (for example 0 irrelevant, 1 useful, 2 directly answering).
Use span overlap or stable source IDs to map relevance across different chunkers; chunk ordinals
alone are not comparable after rechunking. Questions used to design the system belong in the
development split. Group related questions/near duplicates by topic or source when splitting.
Reserve a test split before model tuning; report split sizes and keep test judgments out of tuning.
Any LLM-generated questions require human evidence review. Unjudged candidates are not known
negatives; pool and review candidates from all compared retrievers.

Report these separately:

- **Retrieval:** Recall@k over all labeled relevant evidence; Precision@k; MRR@k (first relevant
  rank, zero for no hit); graded nDCG@k. Fix duplicate handling, tie breaking, and no-relevant-item
  policy in the metric specification. Exclude unanswerable items from ranking averages and report
  their count; evaluate their abstention separately. Keep the existing document hit rate named.
- **Answering:** claim-level supported citation precision, supported-claim coverage, unsupported
  claim rate, and abstention precision/recall. Citation presence and substring coverage remain
  diagnostic proxies. For precision, define abstention as the positive class and publish counts.
- **Systems:** ingestion throughput; embedding/reranking resource usage and cost; retrieval-only
  and complete-answer p50/p95; failure/timeout rate; cold/warm behavior and concurrent load.

Freeze corpus, split, prompt, generation settings, candidate budget, and hardware for comparable
experiments. Change one component at a time; include dense-only, lexical-only, RRF, reranking,
context headers, and parent expansion ablations. Record query-level outputs, stage latency,
configuration, git revision, model identifiers/digests, vector dimension, corpus hash, and command.
Use paired per-question comparisons and uncertainty estimates when drawing conclusions from a
small sample. A more complex pipeline may lose: preserve the evidence and explain why.

Before each experiment, set a quality floor and latency/resource budget using the measured baseline
and actual deployment constraints. Choose on the resulting quality/cost/latency frontier rather than
inventing a universal target or summing unrelated metrics into a single winner score.

## Important engineering decisions to defer until evidence exists

- Keep the vector-store interface while evaluating lexical retrieval choices; no migration is
  preselected. An in-memory lexical prototype can teach the algorithm, but production integration
  needs an index update strategy, scoping, and a scale test.
- Do not assume a `latest` model tag is reproducible. Record a resolved digest/version, prefixes,
  tokenizer, normalization, distance metric, truncation policy, and model license. Different
  embedding spaces cannot be mixed even when dimensions match.
- An embedding cache key must include normalized input, task/prefix, model version, and relevant
  configuration. Tenant-sensitive data needs scoped storage and deletion behavior. Query caches
  additionally need corpus/index-version awareness.
- Study HNSW parameters and quantization with an exact-search reference on a backend that exposes
  those controls. First check what our chosen managed service supports. If a control is unavailable,
  document that and use an isolated experimental backend; do not claim a Pinecone tuning result.
- Start with deterministic query handling that preserves identifiers. Test rewrites and multi-hop
  planning against the original-query baseline, with call/time budgets and evidence provenance.
- Start symbol intelligence with Python and label unresolved/dynamic references. AST parsing alone
  does not deliver language-server-quality reference resolution.
- Retrieved text/code is untrusted data. Index only allowed sources; keep secrets/generated files
  out of repository ingestion; enforce scope in every retrieval branch and source-fetch tool.
- Test execution for code claims needs explicit isolation, resource limits, and authorization.
  Read-only discovery tools must not execute arbitrary retrieved code.

## Progress and next session

- [x] Read Patric's messages and distinguish them from the prior review.
- [x] Inspect the local live path, evaluation path, connectors, settings, and test structure.
- [x] Write this coverage map and the first implementation walkthrough.
- [x] Implement the milestone 0 parser/prompt change and regression cases.
- [x] Record successful lint, typing, and test checks for milestone 0: 35 tests pass, mypy passes
  for 73 source files, and repository-wide Ruff passes. See the lesson for commands and limits.
- [ ] Adeel's milestone 0 teach-back and review exercise.
- [x] Implement tested ranking metrics with explicit duplicate, unjudged, and no-positive policies.
- [x] Share dense candidate search between the live path and evaluations; add a scoped live-path
  contract test with stubbed DB hydration (not a Postgres/Pinecone integration test).
- [x] Add retrieval-only reports and rename the legacy document hit rate correctly.
- [x] Record four real Nomic fixture baselines at k=1/3; document corpus saturation and misses.
- [x] Validate this slice: 68 tests pass; Ruff passes; mypy passes for 78 source files.
- [ ] Adeel's metric-policy review and lesson 2 teach-back.
- [x] Implement the strict developer dataset schema with hashed frozen sources and exact span labels.
- [x] Author 30 source-checked questions over 54 files / 79 passages; reserve six grouped test
  questions and run only development queries. Independent human label review remains pending.
- [x] Validate this implementation slice: 91 tests pass; Ruff passes; mypy passes for 82 source files.
- [ ] Independently review the developer labels, missing evidence, and relevance grades.
- [x] Record the passage-level developer baseline: Recall@5 0.7083, MRR@5 0.6433,
  nDCG@5 0.6176, annotated evidence coverage@5 0.7167 over 20 scored development questions.
- [x] Document the initial MTEB/CoIR-informed embedding and reranker shortlists.
- [x] Add evaluation-only Nomic/Qwen profiles with model-specific input formatting.
- [x] Reject truncated inputs, wrong vector counts/dimensions, non-finite values, and zero vectors.
- [x] Add validated paired report comparison with per-question gains and regressions.
- [x] Record a fresh no-truncation Nomic development run and artifact/residency metadata.
- [x] Validate model-selection infrastructure: 118 tests pass; Ruff and mypy (86 files) pass.
- [x] Measure Qwen with the same frozen controls; save per-question paired results.
- [x] Record [ADR 0001](decisions/0001-embedding-model.md): retain Nomic provisionally, keep Qwen
  as an experimental quality option, and document quality gains, regressions, and CPU costs.
- [ ] Complete independent label review, larger evaluation coverage, deployment budgets, and any
  final promotion/migration decision. The reserved test split remains unqueried.
- [x] Implement identifier-aware BM25, deterministic RRF, scoped statistics, and branch-rank traces.
- [x] Wire dense/lexical/hybrid modes into the live API with bounded corpus reads and dense rollback.
- [x] Enforce workspace/KB ownership again during DB hydration, including for bad vector metadata.
- [x] Run a real dense/BM25/hybrid ablation: hybrid nDCG@5 0.8101 and span coverage@5 0.8833;
  document nine nDCG wins, one regression, and timing limits in [ADR 0002](decisions/0002-hybrid-retrieval.md).
- [x] Validate this slice: 144 tests pass, Ruff passes, and mypy passes for 91 source files.
- [ ] Measure live Postgres/API load and complete rollout gates before changing the default mode.
- [x] Add an optional revision-pinned ONNX cross-encoder after authoritative scoped DB hydration.
- [x] Preserve complete passage evidence through overlapping token windows; bound batches,
  query/document sizes, concurrency, and scoring time with explicit HTTP 503 failures.
- [x] Add development-only frozen candidate pools and shared live/evaluation reranking;
  measure pool coverage separately from final ranking and a labeled nDCG upper bound.
- [x] Record the real cross-encoder experiment: recall@5 rises 0.8750 → 0.9250 but nDCG@5
  falls 0.8101 → 0.7704, with approximately 10–14 s serial CPU query p50/p95. Retain the
  disabled default and explain the tradeoffs in [ADR 0003](decisions/0003-cross-encoder-reranking.md).
- [x] Validate this slice: 173 tests pass, Ruff passes, and mypy passes for 96 source files.
- [ ] Adeel's reranking teach-back, independent pool-label review, and deployment load/budget gates.
- [x] Add deterministic BM25 title/Markdown section headers without modifying dense vectors
  or stored evidence; enforce scoped and bounded metadata/source reads.
- [x] Add virtual two-child parent groups and scoped sibling retrieval after ranking, retaining
  original citation IDs, anchor priority, and exact rendered-context byte/chunk limits.
- [x] Run a real 2x2 experiment: headers tie nDCG@5 at 0.8101; parent expansion keeps context
  span coverage at 0.8833 while adding approximately 9.87% bytes. Keep flags off; see
  [ADR 0004](decisions/0004-structured-context.md).
- [x] Validate this first structured-context slice: 192 tests, Ruff, and mypy (100 files) pass.
- [ ] Structured-context teach-back, independent pooled-label review, Markdown quality cases,
  full-prompt generation-tokenizer budgets, and deployment load gates.
- [x] Implement the repository-source provenance prerequisite: committed allowlisted Git
  capture, staged publication, isolated snapshot indexes, current-revision reads, and exact
  historical commit/blob/path/line source lookup. See [ADR 0005](decisions/0005-versioned-source-provenance.md).
- [x] Add retry/cleanup/conflict/restore behavior and update/delete/rename/scoping coverage;
  record a real Git/model/live-retrieval source-resolution smoke using isolated storage.
- [x] Validate this implementation: 241 tests, Ruff, and mypy (110 files) pass; exercise the
  migration up/down on representative SQLite tables and compile PostgreSQL DDL.
- [x] Verify the full migration chain, legacy-data backfills, schema agreement, transaction
  visibility, and worker locks on a private native PostgreSQL cluster; add a required CI
  database gate. See [PostgreSQL operations](../operations/postgres-integration.md).
- [ ] Apply/verify migrations on the intended application database before running the updated
  API, and validate live vector-backend readiness.
- [ ] Complete incremental blob/embedding reuse, stage/history retention, derived-artifact
  invalidation, other-connector freshness, operational load gates, and provenance teach-back.
- [x] Add an explicit Python AST snapshot policy with original layout, definition/method
  boundaries, semantic parent membership, source symbols, and legacy-policy compatibility.
- [x] Validate parser/resource limits, source-span integrity, live parent/citation behavior,
  and a real Git/model smoke; 263 tests, Ruff, and mypy (115 files) pass.
- [x] Record controlled legacy/raw-line/AST comparison without changing source labels:
  AST span coverage@5 drops 0.8833 → 0.4750. Retain the word default; see
  [ADR 0006](decisions/0006-python-ast-chunking.md).
- [ ] AST teach-back, independent label review, module/symbol-context and matched-budget
  experiments, exact generation tokens, and production parser/readiness/load gates.

- [x] Add an optional strict claim-output contract, per-citation prose NLI, server-rendered
  answers, and supported/contradicted/insufficient diagnostic outcomes in the live API.
- [x] Pin local NLI assets, reject truncation/invalid results, bound claims/pairs and scoring
  time, withhold rejected claims, and require separate checks for code behavior/source files.
- [x] Measure 24 calibration and 24 synthetic audit examples. Selected thresholds accept
  6/6 supported audit claims with zero false supports, but three-way accuracy is 23/24;
  retain disabled default and note small-label limits in
  [ADR 0007](decisions/0007-claim-evidence-verification.md).
- [x] Exercise real local generation plus NLI on a stated fact and an uncovered question;
  validate this implementation with 301 tests, Ruff, and mypy (123 files).
- [ ] Claim-verification teach-back, independent real KT labels, semantic atomicity,
  multi-source/compound/conflicting/adversarial claims, full-answer and load evaluation,
  durable assessments, and separate source/code checks. NLI is not an execution proof.

- [x] Add bounded current-source catalogues for Python definitions and literal parameter
  defaults, exact source spans, typed fact IDs, and server-rendered code syntax claims.
- [x] Check both chunk policies, Unicode/default alignment, parser/catalogue limits,
  wrong IDs/citations, stale revisions, and workspace/KB scoping; 322 tests, Ruff,
  and mypy (127 files) pass. See [Lesson 11](11-python-source-facts.md).
- [x] Preserve a real Git/Nomic/retrieval/Qwen smoke with eight passing contract checks
  and an initial schema failure; use that evidence to simplify the prompt while retaining
  strict required claim fields. Final source and prose reruns pass, with 102.36-second CPU
  source-generation latency. See [ADR 0008](decisions/0008-python-source-facts.md).
- [ ] Source-fact teach-back, independent real labels, binding/import/constant resolution,
  semantic behavior/execution checks, durable assessments, and complete-answer/load gates.

- [x] Implement bounded document embedding batching, a scoped/identity-pinned process-local
  LRU with TTL/eviction/invalidation fences, and correlated stage traces for milestone 8.
- [x] Write cache/concurrency/scoping/publication tests, a controlled empty/warm runner,
  [Lesson 12](12-embedding-cache-and-traces.md), and
  [ADR 0009](decisions/0009-document-embedding-cache.md).
- [x] Validate 346 tests, Ruff, and mypy (133 files). The real ten-request-per-variant
  experiment measures disabled/empty/warm p50 2059.91/2564.69/168.54 ms, with exact paired
  vector equality; keep cache disabled by default and record the empty-cache overhead.
- [ ] Complete workload/load/deadline budgets, cross-worker purge policy, real DB/vector
  measurement, ANN/quantization study, independent quality review, and cache teach-back.

- [x] Add current, scoped, bounded Python definition lookup through API and GET-only CLI,
  preserving exact source provenance and explicit incomplete-coverage semantics.
- [x] Test both chunk policies, retired/current sources, scope/path filters, malformed
  inputs, capacity/integrity errors, and CLI bounds; 358 tests and mypy (136 files) pass.
- [x] Exercise real Git/Nomic publication and actual API/CLI symbol/source reads using
  isolated storage; see [Lesson 13](13-read-only-developer-tools.md) and
  [ADR 0010](decisions/0010-symbol-tools-and-quality-checks.md).
- [x] Add pinned Windows/Linux CI quality configuration and validate equivalent local
  tests without AI services. Both hosted jobs pass for `87a142f` in
  [run 50670290359](https://github.com/M-adeelnasir/kt-platform-api/actions/runs/50670290359).
  Branch protection remains pending.
- [ ] Complete broader binding/instance analysis, a real IDE/agent evaluation,
  auth/service/load gates, and independent learning/label review. Implemented tools and
  bounded workflows do not by themselves close milestones 9–12.

- [x] Expose versioned, typed, read-only MCP symbol/source tools and a bounded investigation
  through the pinned official SDK; keep operator-selected API/KB scope outside tool inputs.
- [x] Add transient-only retries, lifetime call budgets, deadlines, cancellation, typed
  attempt ledgers, async traces, and explicit local checkpoints that refetch on resume.
- [x] Validate real stdio discovery, actual SDK cancellation, stale evidence rejection,
  CLI resume/overwrite behavior, and isolated publication/API/MCP integration; 382 tests,
  Ruff, and mypy (143 files) pass. See [Lesson 14](14-mcp-and-resumable-investigations.md),
  [ADR 0011](decisions/0011-mcp-and-bounded-investigations.md), and the
  [reusable playbook](playbooks/python-symbol-investigation.md).
- [x] Record an actual Git/Nomic/API/SDK smoke: two-call success, four cumulative calls
  after resume, and three calls with one deliberately transient failure. Direct-call and
  workflow timings are single order-dependent observations, not a quality/load comparison.
- [ ] Complete a real LLM/IDE agent demo,
  task-quality evaluation against direct calls, workflow teach-back, and deployment gates.

- [x] Add one-source current-snapshot Python import/alias associations and candidate name
  loads, with explicit module roots, checked source spans, skipped/uncovered diagnostics,
  conservative shadowing warnings, and bounded request-local parsing/output.
- [x] Expose `kt-python-references-v1` through the scoped API, GET-only CLI, and fourth
  MCP tool in server version 1.1.0. All loads remain candidates and coverage stays incomplete.
- [x] Validate both chunk policies, relative imports, Unicode spans, stale/tampered evidence,
  changed snapshot views, scope isolation, module collisions, capacity failures, typed
  response rejection, and API/CLI/MCP parity: 418 tests, Ruff, and mypy (148 files) pass.
- [x] Record a pinned real Git/Nomic/API/MCP smoke connecting `retrieve_candidates` to
  its import/use in `evals/harness.py`. See [Lesson 15](15-python-import-reference-discovery.md),
  [ADR 0012](decisions/0012-python-import-reference-candidates.md), and the
  [reference report](results/2026-12-20-python-references-smoke.json).
- [ ] Complete deeper binding/instance analysis,
  independent reference labels/recall, an actual IDE/LLM agent evaluation,
  service/auth/deadline/load gates, and the reference teach-back.

- [x] Add current indexed-Python BM25 search using the existing identifier tokenizer,
  lexical index, and shared retrieval path; apply source/exact-path/directory filters
  before capacity checks and ranking. No model is needed for search requests.
- [x] Return bounded original excerpts, exact source coordinates, scoped source heads,
  separate scanned/ranked counts, clipping/has-more diagnostics, and incomplete coverage
  through the API, GET-only CLI, and fifth MCP tool on server version 1.2.0.
- [x] Validate both policies, deterministic ranking, source/path/current/scope boundaries,
  capacity/corruption/changed-view failures, Unicode clipping, schema/echo contracts,
  and API/CLI/MCP parity: 448 tests, Ruff, and mypy (152 files) pass.
- [x] Record a pinned real Git/Nomic/API/MCP smoke with exact original excerpt equality
  and path-filter checks. See [Lesson 16](16-bounded-code-search.md),
  [ADR 0013](decisions/0013-bounded-lexical-code-search.md), and the
  [search report](results/2026-12-20-code-search-smoke.json).
- [ ] Complete independent code-search quality labels/comparisons, semantic support for
  other languages/history, a real agent/IDE demo, teach-back, and service gates.

- [x] Build an optional, offline-only Faiss experiment adapter and a committed, validated
  FP32 Nomic bundle: 79 passages, 24 development queries, pinned source/dataset/model identities.
  The six reserved test queries remain unevaluated. Models are unnecessary for reruns.
- [x] Complete [Lesson 17: HNSW/ANN](17-ann-recall-and-hnsw.md): compare exact neighbors
  with M8/M16 and efSearch8/32/128 at fixed construction budget, on KT and an independent
  8,192-vector synthetic workload. Separate neighbor agreement from relevance judgments.
- [x] Complete [Lesson 18: vector quantization](18-vector-quantization.md): compare FP32,
  FP16, SQ8, HNSW+SQ8, and SQ8 with exact candidate reranking; account for retained FP32
  originals instead of equating compressed index bytes with process-memory savings.
- [x] Record paired reports with controlled native BLAS/OpenMP threads, seeded/shuffled
  order, 120 KT/384 synthetic timed requests per variant, p50/p95, build/size/error/rankings,
  and source/input fences. Preserve existing providers/defaults; these are offline studies.
- [x] Validate native correctness, cosine interoperation, all encodings, limits, thread
  restoration, development-only artifact identity, offline reports, and changed-input refusal:
  474 tests, Ruff, mypy (156 files), and lock consistency pass. CI installs the optional extra.
- [ ] Complete representative scale/concurrency/RSS/service measurements, supported provider
  rollout/rollback/update/delete/filter gates, independent labels, and both teach-backs.

- [x] Implement connector update/delete freshness, derived-content revision fences, process
  cache invalidation, renewable sync leases, and durable retired-vector cleanup. See
  [connector operations](../operations/connector-sync.md).
- [x] Verify these lifecycle paths on real PostgreSQL, with separate connections for MVCC,
  revision/source locks, overlapping sync ownership, and nonblocking cleanup claims.

- [x] Add full-answer development capture, raw generation diagnostics, run/answer-bound review
  packets, complete claim/citation review validation, support/coverage/abstention metrics,
  bounded evaluation generation, and repeated-failure stopping without fake abstentions.
- [x] Persist returned answer contracts, verification policy/model metadata, and source
  revisions; expose scoped paginated history with stale/unknown revision indicators.
- [x] Publish immutable token/definition/import artifacts with repository snapshots; add
  paged revision-bound search, literal path/language filters, exact symbol mode, API/CLI/MCP
  parity, cooperative cancellation, scoped backfill, and conservative bounded re-export chains.
- [x] Exercise PostgreSQL snapshot publication and durable assessments; fix parent/child
  insert ordering that isolated SQLite storage had not enforced.
- [ ] Complete a healthy full local-model answer run and independent answer/evidence review;
  dataset expansion, instance-level language intelligence, and agent/IDE task evaluation remain open.

Current priority: finish answer-quality evidence review and developer-tool acceptance, then
integrate the frontend using the [answer history](../operations/answer-quality.md) and
[persistent discovery](../operations/developer-tooling.md) contracts. Deployment service
budgets, load/deadline checks, external identity, and other remaining work are deferred per
the current product scope. Independent
claim labels and full-answer evaluation stay open. AST promotion stays gated on a separately measured
context/selection improvement; source provenance alone is not entailment. The
[quantization lesson](18-vector-quantization.md),
[ANN lesson](17-ann-recall-and-hnsw.md),
[code-search lesson](16-bounded-code-search.md),
[import/reference lesson](15-python-import-reference-discovery.md),
[MCP/workflow lesson](14-mcp-and-resumable-investigations.md),
[developer-tool lesson](13-read-only-developer-tools.md),
[cache lesson](12-embedding-cache-and-traces.md),
[source-fact lesson](11-python-source-facts.md), [claim lesson](10-claim-verification.md),
[AST lesson](09-python-ast-chunking.md),
[provenance lesson](08-versioned-source-provenance.md),
[structured-context lesson](07-structured-context.md),
[reranking lesson](06-cross-encoder-reranking.md),
[hybrid-search lesson](05-hybrid-retrieval.md),
[model-selection experiment](04-model-selection.md), and
[provisional decision](decisions/0001-embedding-model.md) are recorded. Review
[Lesson 3](03-developer-dataset.md), the [development labels](developer-v1-review.md), and the
[recorded baseline](results/README.md) before drawing model-selection conclusions. Independent
review, dataset expansion, and learning gates remain open; the six reserved test questions must
remain outside development tuning.

For reconsideration, prepare a reproducible repository, an honest before/after report with
tradeoffs, a documented model decision, exact revision-linked evidence for a hard developer
question, and a coding-agent tool demo. The full curriculum need not be finished before sharing
a substantial measured milestone. Keep the supplied personal conversation out of public docs.

## Primary reading, checked 2026-12-08

- [MTEB project](https://github.com/embeddings-benchmark/mteb): use task-specific evaluation to
  inform a shortlist, then make the deployment decision on our own data.
- [CoIR project](https://github.com/CoIR-team/coir): code retrieval tasks relevant to developer
  questions; these complement our repository-specific judgments.
- [Qdrant's hybrid-search explanation](https://qdrant.tech/course/essentials/day-3/hybrid-search/):
  RRF combines ranks rather than directly comparing dense and lexical scores. This is a concept
  reference, not a decision to replace our vector backend.
- [Anthropic's contextual retrieval study](https://www.anthropic.com/research/contextual-retrieval):
  contextual embeddings/BM25 and reranking as experiments to reproduce locally, not promised gains.
- [MCP tools specification](https://modelcontextprotocol.io/specification/latest/server/tools):
  discoverable tools and input/output contracts; pin a compatible SDK/protocol version when building.
