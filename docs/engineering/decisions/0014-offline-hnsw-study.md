# ADR 0014 — Measure HNSW against exact neighbors before provider changes

Date: 2026-12-21. Status: accepted as an offline experiment; no production promotion.

Use the optional `indexes` extra with pinned Faiss CPU and thread-pool controls. Build an
immutable FP32 development-vector bundle once, preserving dataset/source/model/prefix/query
identity, then run offline paired index studies. Keep the existing application providers.

Compare exact FP32 search with HNSW at M8/M16 and efSearch8/32/128, fixed efConstruction80,
insertion order and seed. Report neighbor agreement separately from existing KT relevance
metrics. Measure warmed serial wrapper/native p50/p95, build time, serialized size, and
runtime/hardware identity. Native BLAS/OpenMP pools are controlled and restored.

The [report](../results/2026-12-21-ann-study.json) covers 79×768 KT vectors/24 development
queries, plus 8,192×128 independent Gaussian vectors/128 queries. KT variants have 120
timed requests each and synthetic variants 384. No reserved test query is evaluated.
The application's cosine oracle agrees with exact Faiss on all tested KT neighbor sets.

Exact KT search p50 is 0.0424 ms and nDCG@5 is 0.6176. HNSW can lose exact neighbors even
when development nDCG increases slightly; labels are not exact-neighbor truth. On synthetic
data, M16/ef32 reaches recall 0.5406 at p50 0.0983 ms versus exact 0.1612 ms. M16/ef128
reaches 0.8969 but takes 0.2179 ms and more serialized bytes. No default change follows.

The frozen input prevents embedding drift from confounding index comparisons. The runner
refuses output if implementation, dataset, or bundle bytes change during measurement.
Tests verify native correctness, interoperation, bounds, thread restoration, artifact
identity, offline reports, and changed-input refusal. All 474 tests, Ruff, mypy (156 files),
and the dependency-lock check pass locally; CI includes the optional extra on both OSes.

This is not a production VectorStore implementation, managed-provider tuning control, or
proof of scale. Serialized size excludes process/metadata overhead. Warm serial timings
and a small parameter sweep do not establish concurrency, cold startup, deletion/freshness,
filter behavior, service p95, or independent semantic quality. Keep those gates explicit.
See [Lesson 17](../17-ann-recall-and-hnsw.md) and [ADR 0015](0015-vector-quantization-study.md).
