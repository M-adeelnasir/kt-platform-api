# Lesson 1 — The grounded-answer boundary

Milestone 0. Focus: engineering tradeoffs, failure behavior, and the limits of validation.

## The real request path

`POST /knowledge-bases/{kb_id}/ask` in `app/routers/knowledge.py` checks that the KB exists in
the request's workspace and calls `ai/rag.py:answer_question`. That function:

1. Calls `retrieve`: embed the query, perform a scoped dense vector query, fetch chunk rows and
   document labels, and retain ranking order.
2. Converts results into numbered `ContextChunk` passages.
3. Loads the knowledge-base subject and calls `generate_grounded_answer`.
4. Builds the prompt, calls the LLM in JSON mode, and parses the response.
5. Records the answer/citations/abstention through `QaQueryRepository` and commits.

Ingestion runs separately: connector/text → `core/ingest.py` → fixed windows → batched embeddings
→ Postgres chunks and vector upsert. A correct parser cannot compensate for missing or stale
evidence from that earlier path.

## Failure we addressed

Previously, invalid JSON took an exception path that returned the raw model output with no
citations and `abstained=False`. Other valid JSON shapes could crash or be coerced: a string
`"false"` became true via `bool(...)`, while citation values could be converted to integers.
When a reference was invalid, the parser could discard it and preserve the rest of the answer.
Marking an answer as abstained could also leave the unsupported text visible in `answer`.

The subject prompt additionally assumed the person whose accounts supplied the material owned
or authored the work unless explicitly contradicted. Collection provenance does not establish
authorship. The revised prompt requires explicit supporting evidence for that attribution.

## Three different guarantees

| Layer | Question | Status after this change |
| --- | --- | --- |
| Response schema | Are all required fields present with the expected types? | Strict Pydantic validation; extra fields rejected |
| Citation reference | Does every citation point to a supplied passage? | Integer-only, one-based, in-range references; duplicate references removed in order |
| Claim support | Does the passage actually establish the claim? | Still unverified; milestone 7 adds evaluated claim/evidence checks |

For example, “the worker retries forever” can cite a real passage saying “five retries.” The
first two layers can pass while the claim is false. Do not equate passing these tests with
factual correctness. The positive parser test deliberately checks reference mapping rather
than semantic agreement; it is not an entailment test.

## Chosen behavior and alternatives

The parser accepts a nonblank answer only if the schema is valid, `abstained` is false, and
all supplied citation positions resolve. Invalid responses return a fixed abstention with no
citations and do not echo the model's claim. Explicit model abstentions are normalized too.
No context continues to short-circuit before the model call.

This favors reliability over answer availability. Rejecting the entire answer when just one
reference is invalid can discard useful content, but deleting the reference while retaining the
claim would imply unsupported confidence. A later per-claim verifier could salvage individually
supported claims; this parser cannot safely do that.

A bounded repair request is another possible design. It adds latency, cost, and another failure
path, so it is deferred until malformed-output rates justify it. We do not silently coerce output
types or expose raw text as a successful answer. Logs report the failure category without raw
model output. Dependency errors and unavailable models still need a separate service failure policy.

Prompt instructions about attribution are guidance, not deterministic proof. We need labeled
ownership/author examples and live-model evaluation before claiming this behavior is reliable.

## Review the implementation

Read `ai/rag.py:_AnswerPayload`, `_parse_answer`, and `_system_prompt`, then
`tests/test_grounded_answers.py`. The tests cover malformed JSON, non-object JSON, missing fields,
wrong types, extra fields, invalid or mixed references, blank answers, explicit abstention,
empty context, valid citations, and deduplication. They use no model server or database.

From the repository root in PowerShell, after `uv sync --locked`:

```powershell
uv run pytest tests/test_grounded_answers.py -q
uv run ruff check .
uv run mypy .
uv run pytest -q
```

These are deterministic contract checks. Real-model attribution, retrieval quality, semantic
support, and end-to-end latency are separate evaluations and have not been measured here.

Validation recorded on 2026-12-08: repository-wide Ruff passed, mypy passed for 73 source files,
and the full pytest suite passed all 35 cases (27 new grounding cases plus 8 prior cases). Pytest
reported one dependency deprecation warning from the FastAPI/Starlette test client. No live
Ollama, Postgres, Pinecone, or retrieval benchmark was run for this milestone. The implementation
gate has passed; the teach-back gate below remains open.

## Teach-back and review exercise

Before marking your learning complete, explain these without reading the implementation:

1. Why doesn't JSON mode guarantee an application-valid answer?
2. Why should `[1, 99]` fail when only two passages exist, rather than silently dropping `99`?
3. What product risk remains when a false claim cites a valid passage?
4. Why does a document in Adeel's account not establish that Adeel authored it?
5. When would a repair request be worth its latency, and how would you measure that?

Then inspect the existing ordinary and hard golden questions. Identify one attribution example,
one potential stale-evidence example, and one unanswerable case we should add to the developer
dataset. Write the expected evidence and failure behavior before changing any code.

Next: specify Recall@k, MRR@k, and graded nDCG@k using a tiny ranked list; agree on duplicate,
unjudged, and unanswerable policies; then implement and test the metric functions.
