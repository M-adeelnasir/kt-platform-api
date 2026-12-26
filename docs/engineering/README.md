# Engineering overview

Continuity answers questions about source material it can cite. This directory records how the
retrieval, evidence, and developer-tool layers work, what was measured, and why each default was
chosen. Every enabled default needs a recorded result; a more complex pipeline that loses its
comparison stays off, with the evidence kept.

## Retrieval stack

| Stage | Live path | Default | Evidence |
| --- | --- | --- | --- |
| Embedding model | Nomic `nomic-embed-text`, 768 dimensions | On | [ADR 0001](decisions/0001-embedding-model.md): Qwen3 0.6B scores higher at 3.7× the query latency |
| Dense + BM25, fused with RRF | `ai/rag.py`, `ai/retrieval.py`, `ai/lexical_cache.py` | **On** | [ADR 0016](decisions/0016-hybrid-retrieval-default.md): nDCG@5 0.6176 → 0.8101 |
| Cross-encoder reranking | `ai/reranker.py` | Opt-in | [ADR 0017](decisions/0017-reranker-selection.md): GTE ModernBERT, nDCG@5 0.8101 → 0.8451 at about 4.5 s on two CPU cores |
| Follow-up questions | `ai/conversation.py` | **On** | [ADR 0020](decisions/0020-follow-up-questions.md): nDCG@5 0.288 → 0.709 on shortened questions |
| Fit to the model window | `ai/token_budget.py` | **On** | [ADR 0021](decisions/0021-model-window.md): no evidence lost, no silent cuts |
| Schema-constrained answers | `ai/llm.py` | **On** | [ADR 0018](decisions/0018-structured-output-generation.md): recovers answers lost to a missing field |
| Question rewriting | Offline study | n/a | [ADR 0019](decisions/0019-query-handling-study.md): six methods, none better |
| Title/section headers | BM25 text only, `ai/context.py` | Off | [ADR 0004](decisions/0004-structured-context.md): no gain on a Python-only corpus |
| Titles in embeddings | `ai/context.py`, ingestion | Opt-in | [ADR 0022](decisions/0022-title-embeddings.md): nDCG@5 0.810 → 0.829, needs re-import |
| Parent expansion and context budget | `ai/context.py` | Off | [ADR 0004](decisions/0004-structured-context.md) |
| Python AST chunks | Per repository source | Off | [ADR 0006](decisions/0006-python-ast-chunking.md): span coverage drops 0.8833 → 0.4750 |
| Claim/evidence NLI | `ai/verification.py` | Off | [ADR 0007](decisions/0007-claim-evidence-verification.md): prose claims only. [ADR 0023](decisions/0023-answer-control.md): report-only mode |
| Embedding batching | `ai/document_embeddings.py` | On | [ADR 0009](decisions/0009-document-embedding-cache.md) |
| Embedding cache | `ai/embedding_cache.py` | Off | [ADR 0009](decisions/0009-document-embedding-cache.md): warm p50 2060 → 169 ms |
| HNSW and quantization | Offline study | n/a | [ADR 0014](decisions/0014-offline-hnsw-study.md), [ADR 0015](decisions/0015-vector-quantization-study.md) |

## Documents

- Answers and evidence: [grounded answers](01-grounded-answers.md),
  [source provenance](08-versioned-source-provenance.md),
  [claim verification](10-claim-verification.md), [source facts](11-python-source-facts.md)
- Retrieval: [model selection](04-model-selection.md), [hybrid retrieval](05-hybrid-retrieval.md),
  [cross-encoder reranking](06-cross-encoder-reranking.md),
  [structured context](07-structured-context.md), [AST chunking](09-python-ast-chunking.md)
- Evaluation: [metrics and policies](02-retrieval-evaluation.md),
  [developer benchmark](03-developer-dataset.md), [recorded results](results/README.md)
- Performance: [embedding cache and traces](12-embedding-cache-and-traces.md),
  [ANN study](17-ann-recall-and-hnsw.md), [quantization study](18-vector-quantization.md)
- Developer tools: [symbol and source tools](13-read-only-developer-tools.md),
  [MCP and investigations](14-mcp-and-resumable-investigations.md),
  [imports and references](15-python-import-reference-discovery.md),
  [code search](16-bounded-code-search.md),
  [symbol investigation playbook](playbooks/python-symbol-investigation.md)
- Operations: [answer quality](../operations/answer-quality.md),
  [developer tooling](../operations/developer-tooling.md),
  [connector sync](../operations/connector-sync.md),
  [PostgreSQL gate](../operations/postgres-integration.md)

## Evaluation policy

- The developer benchmark has 30 questions over 54 files. Six grouped test questions are reserved
  and have never been queried; every result here uses the other 24, of which 20 are scored.
- Labels were written with agent assistance and have not been independently reviewed. Treat small
  differences as noise and read the per-question wins and losses.
- Freeze the corpus, split, prompts, candidate budgets, and hardware; change one component at a
  time; declare variants before measuring; report all of them, including regressions.
- Retrieval reports Recall, Precision, MRR, graded nDCG, and evidence-span coverage. Unanswerable
  questions are excluded from ranking averages and counted separately.
- Answering reports citation-support precision, expected-claim coverage, unsupported-claim rate,
  and abstention precision and recall. An abstention-only run has no support score.
- Relevance is not entailment, and neither is proof of how code behaves at runtime.

## Open work

1. **Reranker latency.** The selected model needs a larger CPU or a GPU before it can be a default.
   GPU inference has not been measured.
2. **Contextual embeddings by default.** Titles help but need every source re-imported
   ([ADR 0022](decisions/0022-title-embeddings.md)). Section headings are not embedded yet.
3. **Benchmark size.** Grow to 100–150 independently reviewed questions across more repositories.
4. **Answer quality.** A 3B model answered 17 of 20 answerable development questions
   ([recorded run](../operations/answer-quality.md#recorded-run)). The answers need independent review,
   and the default 7B model has not been recorded.
5. **Vague questions.** The benchmark has follow-ups but no vague or misspelled questions, where
   rewriting may still help.
6. **End-to-end latency.** Retrieval is measured on PostgreSQL. `evals.answer_latency` measures full
   answers through a running API; no result on target hardware is recorded yet.
7. **Deployment.** External identity, application database rollout, and service deadlines.
