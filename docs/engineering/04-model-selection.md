# Lesson 4 — Select models with controlled evidence

Milestone 2, initial comparison. Updated: 2026-12-17.

We have a working developer dataset and dense baseline. This step adds evaluation profiles,
strict embedding validation, resource metadata, and a paired report comparator. The application
continues to use its configured Nomic model. A development experiment is not a production
promotion or a completed embedding/index migration.

## Shortlist before measuring

[MTEB](https://github.com/embeddings-benchmark/mteb) provides task-specific embedding evaluation.
For developer tools, inspect retrieval tasks rather than an overall average. The
[CoIR task list](https://github.com/CoIR-team/coir) includes CodeSearchNet, CoSQA, and Stack
Overflow QA: useful references for natural-language-to-code and technical-text retrieval.
Our cross-file behavior questions also require evidence coverage that those tasks alone do not
establish. We reviewed these benchmark/task definitions; we have not run full MTEB/CoIR locally
or independently reproduced model-card scores. This is a bounded initial shortlist, not a
claim to have found the current globally best embedding model.

| Candidate | Why include it | Dimension / context consideration | Local experiment |
| --- | --- | --- | --- |
| Installed Nomic | Current KT baseline and known deployment path | 768 dimensions; the Ollama library advertises a 2K packaged context | `nomic` profile |
| Qwen3-Embedding-0.6B | Instruction-aware text/code retrieval candidate through the same local runtime | Up to 1024 dimensions; upstream card specifies 32K context; runtime context must be recorded separately | `qwen3-0.6b` profile |
| BGE-small-en-v1.5 | Lightweight English control, including the model mentioned in the original feedback | 384 dimensions and 512-token sequence length; a 450-word code chunk may exceed this | Deferred adapter/token-budget study |

Sources: [Nomic Ollama artifact](https://ollama.com/library/nomic-embed-text),
[Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B),
[Qwen Ollama artifact](https://ollama.com/library/qwen3-embedding:0.6b), and
[BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5). Qwen's upstream card identifies
Apache-2.0 licensing; BGE's identifies MIT. Pin and inspect the deployed artifact and its terms
when making the deployment decision. Model size/age alone is not a reason to reject a candidate.

BGE is not silently compared using clipped evidence or a different chunker. That would change
the experimental question. We need an adapter and explicit tokenizer/context policy before
including it in a comparable run. No BGE result is claimed here.

## Input formatting is part of the model

`evals/embedding_models.py` defines explicit profiles. Nomic retains `search_document:` and
`search_query:` prefixes. Qwen documents have no added prefix; its query uses the model-card
`Instruct: ...` / `Query: ...` format with one fixed developer-retrieval instruction selected
before measurement. See the [Qwen usage examples](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).
The comparison therefore evaluates each packaged model with its chosen task formatting; it does
not isolate weights from prompts or quantization. No instruction is tuned per evaluation question.

`OllamaEmbedder` now accepts explicit prefixes. Its defaults preserve Nomic formatting, while
the evaluation profile builds a separate provider and in-memory index. It checks response count,
dimension, finite coordinates, and nonzero vectors. Requests have a 300-second timeout.

All embedding calls explicitly use `truncate=False`. Ollama otherwise defaults to allowing
truncation; an oversized passage could be scored as containing evidence the model never saw.
With truncation disabled, such a request fails rather than publishing a misleading quality
score. See the [Ollama embedding API](https://docs.ollama.com/api/embed). This also changes the
live adapter's failure behavior: oversized inputs and invalid responses now raise an error
instead of producing clipped or unusable embeddings. No automatic repair/rechunking is added.

## Controlled experiment

Hold fixed the frozen developer dataset, development question IDs, k=5, window policy, full-span
judgments, exact cosine search, and implementation. Re-embed all passages independently for
each profile. Keep the six reserved test questions outside development tuning. Human review
of the initial labels remains pending; results remain exploratory.

The fresh Nomic run is required because the December 13 report did not explicitly record
truncation policy or resource metadata. Compare two new reports produced by the same code.
Model artifact digests are checked before/after each run. Input prefixes, dimension, quantization,
artifact bytes, runtime context, and post-run resident/VRAM bytes are recorded where reported by
Ollama. Post-run residency is not peak memory or operating-system RSS; missing values are unknown.

Primary quality measures are graded nDCG@5, passage recall, MRR, and annotated-span coverage.
Review per-question regressions alongside aggregate gains. No automatic winner is selected.
We do not yet have an agreed production latency/resource budget or reviewed held-out evidence
that would justify changing the default model. Repeat load measurements after narrowing candidates.

Raw float32 vector storage is approximately 4 × dimension bytes per vector: 3 KiB for 768
dimensions versus 4 KiB for 1024. Across 79 passages that is 242,688 versus 323,584 bytes,
excluding identifiers, metadata, ANN structures, allocator overhead, and provider storage format.
Model artifact size and inference memory are separate costs. Local inference avoids a hosted
per-request charge in this experiment; hardware/energy costs have not been priced.

## Run and compare

Install the selected models with Ollama first, then run serially from the repository root:

```powershell
uv run python -m evals.developer --embedding-profile nomic --output docs/engineering/results/2026-12-17-nomic-dev-k5.json
uv run python -m evals.developer --embedding-profile qwen3-0.6b --output docs/engineering/results/2026-12-17-qwen3-dev-k5.json
uv run python -m evals.compare_models docs/engineering/results/2026-12-17-nomic-dev-k5.json docs/engineering/results/2026-12-17-qwen3-dev-k5.json --output docs/engineering/results/2026-12-17-model-comparison.json
```

The comparator validates report shape, score ranges, matching controls, question IDs/text,
and answerability. It computes candidate-minus-baseline deltas over matched scored questions
with win/loss/tie counts and query-level deltas. Unanswerable questions remain unscored rather
than being converted into perfect or zero retrieval results. There is no statistical significance
claim from one run of 20 scored questions. Timing remains a small serial observation with
uncontrolled cache and machine state; background download activity may also affect the first run.

## Reranking is a separate selection problem

Shortlist [MS MARCO MiniLM L6](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
as an English cross-encoder control,
[BGE-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) as a multilingual candidate,
and [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) as an instruction-aware
candidate. These are candidates, not implemented or measured rerankers in this step. Evaluate
them on the same fixed candidate pools after hybrid retrieval exists, including truncation and
latency costs. A reranker cannot recover a source excluded from the candidate pool, and relevance
scores do not establish claim entailment.

## Promotion and rollback decision

Retain the current production embedding space until label review, quality/resource measurements,
and an explicit decision justify promotion. Adoption requires wiring the selected formatting into
provider construction, building a versioned parallel index, validating dimension/model identity
at query time, and retaining the previous index for rollback. Equal dimension does not make
different models' vectors interchangeable. Those migration checks are still future work.

Review exercise: explain why a 1024-dimensional model is not automatically better, why silently
truncating a passage invalidates source-coverage assumptions, and why an aggregate nDCG gain
can coexist with regressions on important developer questions.

## Recorded outcome

The real [paired comparison](results/2026-12-17-model-comparison.json) shows Qwen nDCG@5
0.7456 versus Nomic 0.6176, with eight question-level wins, one regression, and eleven ties.
Qwen also had higher observed CPU latency, indexing time, and reported residency. See
[ADR 0001](decisions/0001-embedding-model.md) for all measurements, the orphan-vector regression,
limits, and the provisional decision to retain Nomic in production. All 118 tests, Ruff, and
mypy over 86 source files passed; both model runs and comparison export completed successfully.
