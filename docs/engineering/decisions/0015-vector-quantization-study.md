# ADR 0015 — Separate precision, graph traversal, and reranking costs

Date: 2026-12-21. Status: measured locally; production vector precision remains unchanged.

Use the same frozen inputs and exact reference as the ANN study. Compare exhaustive FP16
and SQ8 encodings, HNSW+SQ8, and SQ8 top-4k candidates reranked with retained FP32 originals.
Train SQ8 only on document vectors. Report reconstruction error, exact-neighbor agreement,
KT relevance metrics, warmed serial latency, native serialized bytes, and the additional
retained FP32 payload. Never equate serialized index size with process RSS.

The [report](../results/2026-12-21-quantization-study.json) preserves all tested KT neighbor
sets and nDCG@5 0.6176. KT exact/SQ8 p50 is 0.0431/0.0957 ms; serialized size is
242,733/66,897 bytes. Retaining originals for reranking raises counted SQ8 payload to
309,585 bytes, exceeding exact FP32. Compression alone is not a measured latency win here.

On 8,192 synthetic vectors, exhaustive SQ8 recall@5 is 0.9844 and HNSW+SQ8 is 0.5469.
Fourfold candidate reranking restores the tested exact sets but retains 4,194,304 extra
FP32 bytes: combined 5,243,985 versus exact 4,194,349. That observed recovery is not a
general guarantee about candidate coverage. FP16 preserves the tested sets but is slower
than FP32 on this host. Small reconstruction errors cannot certify ranking or relevance.

Keep current application providers and defaults. This is an offline study of stored
vectors, not embedding-model weight quantization or a production storage migration.
Larger representative/independently judged workloads, real peak RSS and service load,
provider compatibility, concurrent update/delete/filter checks, budget targets, and rollback
remain required before adoption. Tests and reproducible offline inputs accompany both
lessons; all 474 tests, Ruff, mypy (156 files), and lock consistency pass locally.
See [Lesson 18](../18-vector-quantization.md) for commands, tables, and teach-back.
