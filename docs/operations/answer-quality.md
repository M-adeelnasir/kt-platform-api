# Answer quality and review

KT now preserves the complete returned answer contract with each new QA record: accepted
claims, citations, verification checks/reasons, configured model and NLI revision/policy,
and the knowledge-base content revision used for publication. The existing source-revision
fence runs before the assessment and answer commit together. Historical records retain
unknown assessment/revision fields rather than receiving fabricated verification results.

## Product API

`POST /knowledge-bases/{kb_id}/ask` returns an additive `query_id`. Read scoped history with
`GET /knowledge-bases/{kb_id}/answers?limit=20`, then pass `before=<next_cursor>` for the next
page. Pagination orders by creation time and UUID; cursor lookup stays inside the same
workspace and knowledge base. A foreign/missing cursor returns 404.

Each item has the question, returned answer, abstention, creation time, content revision,
`is_current`, and optional typed `assessment`. `assessment.answer` contains the complete
grounded-answer contract. `is_current=false` identifies an older content revision;
`is_current=null` means the old record's revision is unknown. A stored assessment is a
historical observation, not a new verification of today's sources. The frontend can show
verification reasons, evidence links, and stale-answer indicators using these fields.

Migration `e4f5a6b7c8d9` adds nullable QA assessment/revision fields and developer indexes.
Apply it to the intended application database before using these endpoints. The automated
PostgreSQL gate verifies the real upgrade and assessment publication on a separate database.

## Full-answer latency

With the API and model running, time complete `/ask` requests, one question per line:

```powershell
uv run python -m evals.answer_latency --kb-id KB-UUID --questions questions.txt --output latency.json
```

It reports p50 and p95 for answered requests, the first request separately, and counts abstentions and
failures without adding them to answered times. Each question is saved in answer history. Use at least
20 questions: with fewer, p95 is simply the slowest one.

## Full-answer evaluation

The new runner retrieves frozen repository passages with the shared lexical engine and calls
the actual grounded-generation function for every development question. It records exact
context, generated answers, failures, expected claims, model digest/context settings, dataset
and implementation fingerprints, and elapsed time. The six reserved test questions remain
outside this command's interface.

```powershell
$env:VERIFICATION_ENABLED = 'false'
uv run --no-sync python -m evals.answer_quality capture --output answer-run.json --review-template answer-review.json
```

Evaluation-only overrides include `--model`, `--max-output-tokens` (default 256),
`--timeout-seconds` (default 60), and `--max-consecutive-failures` (default 3; zero disables
early stopping). These do not modify product settings. Raw generation and token counts are
saved when available. Repeated dependency failures stop further generation; remaining
questions are explicitly `attempted=false` with `NotAttemptedAfterFailureBudget`. Attempted
failures, skipped cases, and model abstentions have separate counts. Capture exits nonzero
when dependency failures prevent a complete run.

This is the unverified code-answer baseline. Frozen evaluation text is not assigned invented
Git provenance, and arbitrary code behavior is not fed into a prose verifier as if it were
validated execution. Existing optional prose NLI/source-fact verification remains available
in the product and has its separate challenge reports. This command neither enables that
feature nor establishes that a model-generated answer is supported.

The review template starts incomplete. A reviewer must inspect the recorded question,
original context, answer, and expected claims. For each answered response:

1. Split every non-whitespace answer character into ordered, non-overlapping claim spans.
2. Associate each claim with its actual answer citations and judge every link as supported,
   contradicted, or insufficient. Include irrelevant/contradictory citations in the review.
3. Mark which zero-based expected claims are covered by fully supported reviewed claims.
4. Record a rationale and identify the reviewer as `human` or `agent` honestly.

The scorer rejects wrong run/answer fingerprints, missing/duplicate cases, unreviewed answer
text/citations, invented evidence IDs, overlapping spans, invalid coverage indices, and
unsupported claims credited toward completeness. Abstained outputs cannot carry claims or
citations. Model/provider failures stay failures and reduce expected-claim coverage.

```powershell
uv run --no-sync python -m evals.answer_quality score --run answer-run.json --review answer-review.json --output answer-quality.json
```

Metrics include supported citation-link precision, supported expected-claim coverage,
unsupported generated-claim rate, abstention precision/recall, false answers on unanswerable
questions, and failure/answer counts. Empty denominators remain null: abstaining on everything
does not produce perfect support precision. Review judgments, semantic atomicity, and source
label correctness remain human evaluation responsibilities. Agent reviews are explicitly
identified and never presented as independent human review. Review completion does not
automatically promote a model, enable a feature, or validate deployment performance.

The committed development diagnostic and review template in `results/` record actual local
conditions and evaluation budgets. Check attempted/error counts before interpreting answers.
The [2026-12-21 diagnostic](results/2026-12-21-answer-quality-dev.json) used pinned
`llama3.2:1b`, 256 output tokens, and a 10-second request timeout: all three attempted requests
timed out, so 21 questions were explicitly left unattempted. It exited nonzero and provides
no answer-support quality estimate. A complete run within declared budgets and subsequent
review remain required.
They are not an independently reviewed quality score. Larger independently labeled datasets,
compound/adversarial claim review, and final acceptance remain open. Other deployment work is
deferred while this answer-quality/developer-tool scope is integrated into the frontend.


## Optional schema-constrained generation

`STRUCTURED_OUTPUT_ENABLED=false` remains the product default. When explicitly enabled,
Ollama receives the existing answer/claim Pydantic schema as its response format. The same
strict answer parser, citation checks, and optional evidence verifier still run afterward.
Adapters without the optional capability continue through their existing JSON-generation
interface and strict downstream validation. Schema-capable service failures return temporary
unavailability without an unchecked retry or a persisted answered result.

New answer assessments record `structured_output_requested`; older assessments default to
false. This indicates requested generation mode, not semantic support or proof that a legacy
adapter enforced a schema. Keep independent answer/evidence review separate from format validity.

For a matched development diagnostic, use the same capture controls plus `--structured-output`.
`--question-id` can select an explicit development-only subset; reserved test IDs are rejected.
Compare the recorded runs with:

```powershell
uv run --no-sync python -m evals.answer_quality_compare --baseline baseline.json --candidate schema-run.json --output comparison.json
```

The comparator rejects changed model digest, inference budgets, questions, expected labels,
or exact context. It reports schema validity and answer/abstention counts separately from
support quality. Request times are diagnostics; cache state and run order do not establish
a controlled latency comparison. See [ADR 0018](../engineering/decisions/0018-structured-output-generation.md).
