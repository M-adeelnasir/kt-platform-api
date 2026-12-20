# Lesson 17 — Exact neighbors, ANN recall, and HNSW tuning

Implemented and measured: 2026-12-21. First ANN study for milestone 8 and Patric's performance request.

We now have a reproducible offline index experiment using Faiss CPU, with exact search,
controlled HNSW settings, native resource accounting, and the existing KT relevance scorer.
It is not selected by any application provider. The experiment demonstrates why faster
search and good developer answers need separate measurements.

## Two meanings of recall

The reference index exhaustively searches FP32 L2-normalized document vectors by inner
product. Its top five are **exact vector neighbors**, not automatically relevant evidence.
ANN neighbor recall@5 measures how many of those five another index returns. We separately
score KT relevance judgments with the existing passage recall/MRR/nDCG and span coverage.

The report includes strict neighbor-ID agreement and a tie-tolerant diagnostic: a returned
ID counts when its original FP32 dot score is within `1e-6` of the exact fifth score.
It also records original-dot score regret. Tolerance is numerical diagnostics, not semantic
support. Strict and tie-tolerant recall happen to agree at every measured point here.

HNSW searches a graph. `M` controls graph connectivity; `efConstruction` controls build
exploration; `efSearch` controls query exploration. We predeclare `M={8,16}` and
`efSearch={8,32,128}`, keeping `efConstruction=80`. All graphs use the same insertion order
and seed. This is a small sweep, not a universal tuning recipe or an automatic optimizer.

## Frozen inputs and timing

The committed [vector bundle](../../evals/datasets/kt_developer_v1_nomic_vectors.npz) contains
79 original-policy passages at 768 dimensions and 24 development query vectors from the
frozen KT dataset. It records source/dataset identity, passage/query IDs, Nomic artifact
digest, prefixes, and preparation time. The six reserved test queries are never embedded
or evaluated. Corpus vectors include the full retrieval corpus; scalar quantizer training
in the next lesson uses corpus vectors, not query labels. Model preparation took 101.52 s
and is excluded from all search timings.

The second workload contains 8,192 independently generated Gaussian document vectors and
128 independent query vectors, normalized at 128 dimensions with seed `20261220`. These
are neither duplicated KT passages nor semantic relevance examples. They expose a different
search distribution at a larger size; they do not establish production scale.

Each KT query is timed five times (120 serial requests per variant); each synthetic query
three times (384 requests). One warmup request per variant is excluded. p50 is the median;
p95 is the nearest-rank 95th percentile. Repetitions provide latency samples, not additional
independent quality questions. Faiss OpenMP and detected NumPy/Faiss BLAS pools are limited
to one thread, recorded in the report, and restored afterward. Query order and variant
execution order are seeded/shuffled. The timer includes Python validation and native search;
it excludes embeddings, network, SQL, generation, and index construction.

## Observed tradeoffs

The [ANN report](results/2026-12-21-ann-study.json) includes all seven configurations,
raw latency samples, rankings, build time, hardware/runtime identity, and source/input fences.
Selected points are below. Bytes are native serialized index size, not peak process RSS.

| KT: 79 × 768, k=5 | Neighbor recall | nDCG@5 | p50 / p95 ms | Serialized bytes |
| --- | ---: | ---: | ---: | ---: |
| Exact FP32 | 1.0000 | 0.6176 | 0.0424 / 0.0720 | 242,733 |
| HNSW M8, ef8 | 0.9333 | 0.6233 | 0.0453 / 0.0680 | 249,158 |
| HNSW M8, ef32 | 1.0000 | 0.6176 | 0.0510 / 0.0899 | 249,158 |
| HNSW M16, ef8 | 0.9417 | 0.5891 | 0.0457 / 0.1039 | 254,126 |
| HNSW M16, ef128 | 1.0000 | 0.6176 | 0.0643 / 0.0860 | 254,126 |

Exact search is the fastest measured median on this small corpus and needs fewer serialized
bytes. M8/ef8 slightly improves development nDCG while losing exact neighbors: the embedding
ranking is not a semantic oracle. This small, unreviewed-label change is not a tuning win
or evidence to select that setting. The existing application's cosine implementation and
Faiss exact search agree on all tested KT top-five sets.

| Synthetic: 8,192 × 128, k=5 | Neighbor recall | p50 / p95 ms | Serialized bytes |
| --- | ---: | ---: | ---: |
| Exact FP32 | 1.0000 | 0.1612 / 0.3232 | 4,194,349 |
| HNSW M8, ef8 | 0.0938 | 0.0464 / 0.0779 | 4,852,946 |
| HNSW M8, ef128 | 0.6422 | 0.1852 / 0.2992 | 4,852,946 |
| HNSW M16, ef8 | 0.2141 | 0.0521 / 0.0657 | 5,374,650 |
| HNSW M16, ef32 | 0.5406 | 0.0983 / 0.1501 | 5,374,650 |
| HNSW M16, ef128 | 0.8969 | 0.2179 / 0.4313 | 5,374,650 |

M16/ef32 trades lower median time for substantial neighbor loss. Increasing exploration
to 128 improves agreement but becomes slower than exact search at the median in this run.
The larger graph also costs more space/build time. Do not select settings by a latency
column alone. A differently distributed, larger corpus may behave differently.

## Reproduce and inspect

```powershell
uv sync --extra verification --extra rerank --extra agents --extra indexes
uv run --no-sync python -m evals.index_study --lesson ann --output-dir docs/engineering/results
```

This uses the committed bundle offline; no Ollama/model server is needed. To prepare a
separate bundle using the pinned local Nomic artifact, choose a new path:

```powershell
uv run --no-sync python -m evals.index_study --prepare-bundle --bundle .models/ann-vectors.npz --lesson ann --output-dir .models/ann-study
```

Preparation refuses to overwrite an existing bundle. Loading validates the dataset and
development query identities, finite unit-vector shapes, archive bounds, and no-pickle
arrays. Changed code, bundle bytes, or dataset bytes during a study prevent report publication.
Native indexes are constructed from arrays; no arbitrary serialized native index is loaded.

All 474 tests, Ruff, mypy (156 source files), and lock consistency pass locally. Native
tests compare exact results to NumPy/application cosine, exercise every encoding, check
input/configuration limits and thread restoration, and run both report paths without
model calls. CI installs the optional index extra on Windows and Linux.

## Teach-back and limits

Explain neighbor recall versus relevance recall using the M8/ef8 result. Predict the effect
of changing only query exploration, then compare the measured table. Identify build versus
query costs and explain why repetitions are not independent relevance labels. Use an exact
baseline and an agreed quality budget before deciding which points are acceptable.

We retain existing providers/defaults. This is warm, serial, single-host CPU evidence with
small development labels awaiting independent review. There is no production DB/Pinecone
load test, concurrent update/delete/filter evaluation, peak-RSS measurement, confidence
interval, or universal scale conclusion. Faiss parameters do not expose tuning knobs for
the existing managed provider. See [ADR 0014](decisions/0014-offline-hnsw-study.md) and
[Lesson 18](18-vector-quantization.md) for compression studied separately.

Primary reading: [Faiss HNSW index/parameter documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes),
[Faiss runtime tuning](https://github.com/facebookresearch/faiss/wiki/Index-IO,-cloning-and-hyper-parameter-tuning),
and [native thread-pool control](https://github.com/joblib/threadpoolctl).
