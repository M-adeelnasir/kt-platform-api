# Lesson 2 — Measure retrieval before changing it

Milestone 1, first slice. Updated: 2026-12-13.

We now have pure ranking metrics, a shared dense candidate-search function, and a retrieval-only
fixture benchmark. This gives us a baseline for later experiments without asking the generation
model to answer every question. Passage judgments and the developer dataset are still outstanding.

## The engineering problem

The original `retrieval_recall` checked whether one expected document appeared anywhere among
the retrieved chunks. That is a document hit rate. It does not measure how much relevant evidence
was retrieved, how highly it ranked, or whether the answer's claims are supported.

The legacy answer-evaluation scripts now call that same calculation `document_hit_rate`.
Its 70% threshold and behavior are unchanged. Any consumer of the old summary key must use the
new name. The new retrieval report is separate, versioned, and stores scores as fractions (0–1);
the legacy answer-evaluation summary continues to use percentages (0–100).

## Work through a graded example

Suppose a question has two known relevant passages: `direct` (grade 2) and `useful` (grade 1).
The unrelated passage is explicitly judged grade 0. A retrieval system returns:

| Rank | Passage | Relevance grade | Gain: 2^grade − 1 |
| --- | --- | --- | --- |
| 1 | unrelated | 0 | 0 |
| 2 | useful | 1 | 1 |
| 3 | direct | 2 | 3 |

At k=3:

- **Recall@3 = 2/2 = 1.0.** We found both known relevant passages.
- **Precision@3 = 2/3 ≈ 0.667.** Two of the three allowed result slots contain relevant evidence.
- **Reciprocal rank@3 = 1/2 = 0.5.** The first relevant passage appears second. MRR is the mean
  of these per-question reciprocal ranks, not a second name for the score of one question.
- **DCG@3 = 1/log2(3) + 3/log2(4) ≈ 2.131.** Relevant evidence receives less credit at lower ranks.
- **Ideal DCG@3 = 3 + 1/log2(3) ≈ 3.631.** Put the directly relevant passage before the useful one.
- **nDCG@3 ≈ 0.587.** We retrieved all the evidence, but ordered it poorly.

With just one binary relevant document, nDCG mainly discounts that document's rank; those fixture
results cannot establish how well we order several sources with different levels of usefulness.

## Metric policies are part of the design

`evals/metrics.py:score_ranking` accepts ranked evidence IDs and relevance judgments (qrels),
so the same scorer can later operate on passages, documents, or versioned source spans.

| Case | Chosen policy | Reason |
| --- | --- | --- |
| Grades | Integer 0, 1, or 2; positive grades count as relevant | Explicit binary vs graded interpretation |
| Cutoff | Positive integer; use only the first k result slots | Zero, negative, boolean, and fractional cutoffs indicate configuration errors |
| Missing relevant evidence | Include all judged positives in Recall's denominator and ideal DCG | Do not score only the evidence the retriever happened to find |
| Duplicate IDs | Consume their rank slots; credit only the first occurrence | Repeated evidence must not inflate quality |
| Fewer than k results | Precision still divides by k | A system cannot raise precision by returning fewer results |
| No positive judgments | All four ranking scores are null; exclude from ranking means and report counts | Do not conflate an unanswerable or unjudged question with a retrieval miss |
| Unjudged result | Zero gain for the calculation, counted separately as unjudged | An absent label is not an established negative |
| Ties | Preserve the supplied ranking order | Backend tie ordering remains a source of variation |

Our no-positive policy does not prove a question is unanswerable. In the current fixture runner,
the explicit `answerable` labels distinguish unanswerable queries. An answerable query without
a valid expected source raises a dataset error before embedding starts.

## Where this runs

`ai/retrieval.py:retrieve_candidates` owns query embedding and the scoped vector query. Both
`ai/rag.py:retrieve` (the live path) and fixture evaluations call it. We have not added hybrid
retrieval, reranking, or new query transformations in this step.

The live adapter still hydrates Postgres rows. The fixture adapter builds an exact, in-memory
cosine index and resolves fixture IDs. A contract test exercises the live `retrieve` function
with the real in-memory search and stubbed DB repositories, checking workspace/KB exclusion,
ranking preservation, and document hydration. This is not a real Postgres or Pinecone integration
test. Sharing candidate search does not establish backend parity or answer correctness.

`evals/retrieval.py` runs the existing ordinary or hard fixture dataset with no answer generation.
It retrieves at most k **chunks**, then collapses repeated document IDs to their first occurrence
to obtain a document ranking. Metrics use cutoff k over that document ranking. Thus multiple
chunks from one document can leave fewer than k unique documents. This is a fixed chunk-budget
experiment, not a query that keeps fetching until k unique documents are found.

Each answerable fixture currently labels only one expected document. Other returned documents
are unjudged, not verified negatives. The runner reports document-level proxies and unjudged
counts explicitly. Its Recall equals hit rate in this single-positive setting; Precision is
especially limited by incomplete labels. Do not describe these as passage relevance results.

## Run and inspect

From the repository root, with the existing Ollama embedding model installed:

```powershell
uv run python -m evals.retrieval --dataset ordinary --top-k 1 --output docs/engineering/results/2026-12-13-ordinary-k1.json
uv run python -m evals.retrieval --dataset hard --top-k 3 --output docs/engineering/results/2026-12-13-hard-k3.json
uv run pytest -q
uv run ruff check .
uv run mypy .
```

The CLI exits nonzero for invalid configuration or an unavailable model instead of producing
zero quality scores. Reports include per-question chunk/document rankings, relevance scores,
query timings, index time, model digest, dataset hash, source hash, git revision/dirty status,
Python/platform, and chunking/prefix settings. A digest check before and after the run detects
changes to the model tag or implementation during measurement. No credentials are serialized.

The source hash covers Python files under `ai`, `config`, `evals`, and `vector`, plus dependency
configuration and lockfile. It identifies relevant working-tree bytes, including uncommitted
code. It is not a complete environment capture or a substitute for preserving the code itself.

The saved [baseline report](results/README.md) records the first real embedding runs. Query
latencies include query embedding, exact search, and document mapping. They exclude indexing,
generation, database hydration, and networked vector-store access. p50 uses the median; p95 uses
nearest rank (`ceil(0.95 * n)`). These small, serial, single-pass observations are not production
load measurements. Cache state and competing machine workloads are not controlled.

## Review exercise and next slice

Explain why the example has perfect recall but nDCG below 0.6. Then predict what happens to
recall, reciprocal rank, and nDCG if `direct` moves from rank 3 to rank 1.

Inspect a saved query's `ranked_chunks`, `ranked_documents`, and `metrics`. Identify a miss or
a low-ranked expected document and read the underlying fixture text. Before improving retrieval,
decide whether the failure is retrieval, an incomplete relevance judgment, or an ambiguous question.

Next we define the developer relevance schema with stable revision/path/span IDs, author the
initial 30 reviewable developer questions, and judge exact evidence. Preserve separate development
and held-out splits before selecting models. Milestone 1 remains open until those judgments and
the developer baseline exist; lesson completion also requires Adeel's review and teach-back.
