# ADR 0020 — Follow-up questions join the questions before them

Date: 2026-12-26. Status: accepted, on by default.

## Decision

`POST /ask` accepts `follow_up_to`, the `query_id` of an earlier answer in the same knowledge base. Up to
three earlier questions are put in front of the new one, and that joined text is used for search. The
prompt lists the earlier questions only to explain what the new one refers to.

Earlier answers are never searched with or sent to the model again: they are generated text, not
evidence. The response returns `searched_question`, and the interface shows it.

## Evidence

Twenty development questions were given an earlier exchange and shortened, for example "What if that row
has been deleted?". The original evidence labels still apply. Hybrid search, top 5 passages:

| Search text | Recall | MRR | nDCG | Added time |
| --- | --- | --- | --- | --- |
| Follow-up as typed | 0.383 | 0.266 | 0.288 | none |
| **Earlier question + follow-up** | **0.883** | **0.702** | **0.709** | none |
| Rewritten by Qwen2.5 3B | 0.658 | 0.439 | 0.480 | about 3 s |
| Complete question (ceiling) | 0.875 | 0.838 | 0.810 | none |

Joining beat the follow-up as typed on 16 questions and lost on 3. It beat the rewrite on 10 and lost on
2: the small model often returned the question almost unchanged.

Five more cases change the subject. There, joining lowered nDCG from 0.765 to 0.683 and recall did not
change. The interface therefore has a separate follow-up box, and the main box starts a new conversation.

[Full results](../results/2026-12-26-follow-ups.json). Reproduce with:

```powershell
uv run python -m evals.follow_ups --model qwen2.5:3b --output report.json
```

## Limits

- The follow-ups were written with agent assistance and have not been independently reviewed.
- Each measured case has one earlier question. Chains of two or three were not measured.
- A follow-up that refers to something only in the earlier answer, such as "the second one", can miss.
- A larger model may rewrite better.
