# Lesson 18 — Vector precision, quantization loss, and reranking memory

Implemented and measured: 2026-12-21. First vector-compression study for milestone 8.

We can now compare vector encodings on identical frozen inputs, measure index size and
reconstruction error, and separate quantization loss from approximate graph traversal.
Embedding-model weight quantization is a different question: every variant here uses the
same Nomic output vectors from [Lesson 17](17-ann-recall-and-hnsw.md).

## Controlled comparison

The exact reference exhaustively scans FP32 normalized vectors. The other variants are:

| Variant | What changes | Main diagnostic |
| --- | --- | --- |
| Exhaustive FP16 scalar encoding | Stored vector precision | Precision loss without graph traversal |
| Exhaustive 8-bit scalar quantization (SQ8) | Corpus-calibrated scalar codes/ranges | Quantization loss without graph traversal |
| HNSW + SQ8, M16/efConstruction80/efSearch32 | Encoding and graph traversal | Combined loss; compare with exhaustive SQ8 |
| SQ8 candidates + exact FP32 rerank | Retrieve up to 4k candidates, rerank to k | Recovery and the cost of retaining original FP32 vectors |

SQ8 trains on document vectors only; no query or relevance labels choose its scalar ranges.
The query remains FP32. We use inner product on originally normalized vectors; reconstructed
quantized vectors need not remain unit length. Native scores can exceed one and are not
probabilities. Reconstruction RMSE/max error describe numeric distortion, not relevance.
This study does not implement product quantization, binary encoding, or model compression.

The paired [quantization report](results/2026-12-21-quantization-study.json) uses the same
79 KT passages/24 development queries and 8,192-vector/128-query synthetic workload as
Lesson 17. Timing/thread/seed/repetition/identity controls are identical. Its exact baseline
is measured again within this study; compare timings within one report rather than treating
separate runs as an isolated speedup experiment.

## Storage savings and search costs

| KT: 79 × 768, k=5 | Neighbor recall | p50 / p95 ms | Serialized index bytes | Index + retained rerank bytes |
| --- | ---: | ---: | ---: | ---: |
| Exact FP32 | 1.0000 | 0.0431 / 0.0637 | 242,733 | 242,733 |
| FP16 | 1.0000 | 0.1782 / 0.2204 | 121,425 | 121,425 |
| SQ8 | 1.0000 | 0.0957 / 0.1340 | 66,897 | 66,897 |
| HNSW + SQ8 | 1.0000 | 0.1387 / 0.1551 | 78,290 | 78,290 |
| SQ8 + 4k exact rerank | 1.0000 | 0.1466 / 0.2467 | 66,897 | 309,585 |

All tested KT variants retain exact top-five neighbor sets and the same development
nDCG@5 0.6176, relevance recall@5 0.7083, and span coverage@5 0.7167. Compression does not
improve measured median latency here. FP16 reconstruction RMSE is approximately 0.00000748;
SQ8 is approximately 0.00012159. These numbers do not establish general quality safety.

SQ8's serialized index is smaller, but exact reranking retains another 242,688 bytes of
original FP32 vectors. Its combined counted payload exceeds the exact index. Graph links,
headers, and calibration tables also explain why actual bytes differ from simple
dimensions × bytes-per-component estimates.

| Synthetic: 8,192 × 128, k=5 | Neighbor recall | p50 / p95 ms | Serialized bytes | Index + retained rerank bytes |
| --- | ---: | ---: | ---: | ---: |
| Exact FP32 | 1.0000 | 0.1624 / 0.3325 | 4,194,349 | 4,194,349 |
| FP16 | 1.0000 | 1.5428 / 2.3484 | 2,097,233 | 2,097,233 |
| SQ8 | 0.9844 | 1.1079 / 1.5103 | 1,049,681 | 1,049,681 |
| HNSW + SQ8 | 0.5469 | 0.2379 / 0.3784 | 2,229,982 | 2,229,982 |
| SQ8 + 4k exact rerank | 1.0000 | 1.2044 / 1.5878 | 1,049,681 | 5,243,985 |

Exhaustive SQ8 loses some exact neighbors while graph+SQ8 loses substantially more. The
4k pool restores all tested exact sets here, but this is an observation, not a guarantee:
reranking cannot recover a neighbor missing from its candidate pool. Its counted storage
again exceeds FP32, and its search is slower on this host. Smaller encodings are not
automatically faster; the native kernels, hardware, corpus, and access pattern matter.

Serialized bytes measure Faiss's index image. Adding retained FP32 rerank vectors is an
explicit payload accounting exercise, not resident memory or peak RSS. The benchmark process
also holds the oracle, input/query matrices, temporary work buffers, Python objects, and
report data. Deployment IDs/metadata and service memory are not included. Do not present
these tables as measured process-memory savings or throughput results.

## Reproduce and verify

```powershell
uv sync --extra verification --extra rerank --extra agents --extra indexes
uv run --no-sync python -m evals.index_study --lesson quantization --output-dir docs/engineering/results
uv run --no-sync python -m evals.index_study --output-dir docs/engineering/results
```

The second command runs this lesson alone; the third runs both paired studies using the
committed development-only bundle, offline. Reports retain raw samples, rankings, input/
implementation identities, native pool settings, size/error diagnostics, and execution order.
No generated answer, production vector/DB write, held-out query evaluation, or application
configuration change occurs. The optional dependencies are pinned in the lockfile.

All 474 tests, Ruff, mypy (156 files), and lock consistency pass locally. Tests exercise
FP32/FP16/SQ8/HNSW variants, reconstruction and serialized sizes, invalid vectors/settings,
input mutation, resource bounds, and native thread restoration. A full-candidate rerank
test establishes exact recovery when every candidate is available; it does not assert
that 4k always suffices. Offline report generation and changed-input refusal are tested.

## Teach-back and decision

Explain which comparison isolates compression and which adds graph loss. Compute total
counted bytes for the KT SQ8-rerank row before claiming a saving. Describe why a small
component RMSE need not preserve top-k membership, and why full-candidate recovery says
less about a restricted candidate pool. Distinguish quantized vectors from model weights.

Keep production providers and precision unchanged. Promotion needs larger representative
corpora, independent quality labels, target recall/latency/resource budgets, supported
provider controls, concurrency/freshness/delete/filter tests, real RSS/load measurements,
and rollback evaluation. Adeel's teach-back remains a separate learning gate. See
[ADR 0015](decisions/0015-vector-quantization-study.md).

Primary reading: [Faiss index encodings and tradeoffs](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)
and [the pinned CPU package](https://pypi.org/project/faiss-cpu/1.16.1/).
