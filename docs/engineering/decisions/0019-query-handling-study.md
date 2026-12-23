# ADR 0019 — Search with the question as asked

Date: 2026-12-23. Status: accepted.

## Decision

Send the user's question unchanged to dense and BM25 search. Do not remove words, split questions, or
rewrite them with a model. Existing identifier handling in the BM25 tokenizer stays.

## Evidence

Six transforms were fixed before scoring and compared with hybrid search on 20 scored development
questions, top 5 passages. Extra queries join the original through RRF. Model variants used
Qwen2.5 3B Instruct, Q4, on two CPU cores.

| Method | Recall | MRR | nDCG | Better / worse | Added time per question |
| --- | --- | --- | --- | --- | --- |
| **Question unchanged** | 0.875 | 0.838 | **0.810** | | |
| Remove common words for BM25 | 0.825 | 0.804 | 0.772 | 1 / 2 | none |
| Extra BM25 search on code names | 0.800 | 0.813 | 0.763 | 1 / 2 | none |
| Both of the above | 0.800 | 0.863 | 0.800 | 3 / 2 | none |
| Search each part of the question | 0.833 | 0.804 | 0.760 | 1 / 3 | about 0.1 s |
| Model rewrites into three queries | 0.850 | 0.792 | 0.780 | 4 / 2 | about 4 s |
| Model drafts a hypothetical answer | 0.900 | 0.793 | 0.789 | 3 / 3 | about 10 s |

The hypothetical answer finds slightly more evidence but orders it worse. No method improves nDCG.
[Full results](../results/2026-12-23-query-handling.json). Reproduce with:

```powershell
uv run python -m evals.query_handling --model qwen2.5:3b --output report.json
```

## Why this may change

- The benchmark questions are complete and specific. Short, vague, misspelled, or follow-up questions
  are where rewriting usually helps, and the benchmark has none. Add those before reopening this.
- `/ask` handles each question alone, so "and why?" has nothing to refer to. Follow-up support needs
  conversation history in the API, which is a product change rather than a search transform.
- A larger model, or expansion followed by reranking, was not measured.
- Labels are not independently reviewed, and differences this small on 20 questions are uncertain.
