# Lesson 10 — Check each claim against its cited evidence

Implemented: 2026-12-20. This is the first slice of milestone 7, not its completion.

Extension: [Lesson 11](11-python-source-facts.md) now admits a separate server-rendered
source-fact claim for Python definition locations and scalar literal defaults. The prose
and behavior limits described here still apply to model-authored claims.

A valid citation ID establishes a reference. A verified Git blob establishes where the
text came from. Neither establishes that the text supports the claim. This slice adds
an optional natural language inference (NLI) gate for **cited prose** to the real answer path.

## The contract

With `VERIFICATION_ENABLED=true`, generation must return this strict shape:

```json
{
  "claims": [
    {"text": "The retry limit is five attempts.", "citations": [1], "kind": "prose"}
  ],
  "abstained": false
}
```

There is no model-written `answer` field. The server renders the accepted claim texts,
in order, into `GroundedAnswer.answer`. Every displayed claim therefore has a checked
evidence mapping. Prompts ask for atomic claims, but the schema cannot establish semantic
atomicity: a model can still put several assertions into one text. This remains a review gate.

```mermaid
flowchart LR
  A[Scoped retrieval and source checks] --> B[Generate claim units]
  B --> C[Validate strict schema and citation numbers]
  C --> D[Evidence as premise, claim as hypothesis]
  D --> E[Score every cited prose link]
  E --> F{Every link supported?}
  F -->|yes| G[Render claim texts and mapped citations]
  F -->|no| H[Abstain and return diagnostic outcomes]
```

Every cited link must pass independently. One supportive passage cannot hide a contradictory
or unrelated citation. This intentionally rejects claims needing multi-passage inference;
joining passages or selecting only the maximum entailment score would change the contract.
It also cannot detect a conflict in an uncited or unretrieved passage.

Rejected answers have no claim text, answer claims, or citations echoed back. Their
`verification` field contains claim ordinals, evidence IDs, reasons, NLI scores when available,
and `supported`, `contradicted`, or `insufficient` predictions. Accepted answers also expose
`claims[].citation_ids`, mapped by the server to actual retrieved chunk IDs. These additions
are backward compatible with existing answer fields. This slice does not persist the full
claim assessment in `QaQuery`; the existing answer/citation/abstention log still applies.

## Decisions and limits

- `ai/nli.py` uses `cross-encoder/nli-deberta-v3-xsmall`, pinned at
  `a150876415327c80daeff35ca6f68f5ed8cf5c24`. Config, tokenizer, and FP32 ONNX file
  have hard-coded SHA-256 identities. Serving reads local assets and never downloads them.
- The model's three logits map to contradiction, entailment, and neutral. Softmax scores
  describe this classifier's distribution; they are **not calibrated probabilities of truth**.
  The model publisher documents SNLI/MultiNLI training, not KT or code-execution validation.
- Evidence is the premise and the generated claim is the hypothesis. Swapping them can
  change the answer: a detailed source may support a shorter claim without the reverse holding.
- The calibration-selected opt-in policy requires entailment at least **0.98**, contradiction
  at least **0.95**, and a **0.15** margin over either other label. Other cases are insufficient.
  This is decision-threshold calibration on a small challenge set, not probability calibration.
- At most eight claims, four citation positions per claim, and 32 NLI pairs. Claim text is
  at most 1,200 characters; model JSON is at most 40,000. Empty or over-30,000-character
  evidence is unresolved. Exact tokenized pairs over 512 tokens are unresolved too.
  No truncation or maximum-over-windows support rule is applied.
- Inference uses two CPU threads by default and serial pairs to bound activation memory.
  A request-local 30-second deadline includes scoring-lock queueing and tokenization;
  ONNX inference receives cancellation. Initial model loading is separate from that deadline.
- Malformed output and uncertain support yield abstention. Missing assets, timeouts, and
  invalid provider scores yield HTTP 503; an enabled verifier is never silently bypassed.
  Empty retrieval abstains before loading the verifier and has `verification: null`.
- `code_behavior` claims are insufficient. Server-provenanced source files other than
  `.md`, `.txt`, or `.rst` also require a separate check, even if the generator labels them
  prose. Existing untyped connector text cannot be reliably classified as prose versus code.
  Markdown can itself contain code. No result here demonstrates execution, test passage,
  source-reference resolution, or absence of runtime bugs.

`supported` describes a model's judgment about the **cited text**. The source might be wrong,
outdated, conditional, or malicious. NLI can miss a qualifier, negation, or compound assertion.
It does not establish question responsiveness, complete retrieval, or world truth. Repository
provenance checks still run first; other connectors' freshness remains unfinished.

## The measured experiment

The [48-case report](results/2026-12-20-claim-verification.json) uses 24 calibration
examples and 24 audit examples over negation, numbers, versions, ownership, conditions,
and time. Labels are author-written synthetic challenges; independent review is pending.
Audit scenarios are distinct but share categories with calibration. This is not a large,
independently reviewed held-out benchmark. The six reserved retrieval questions remain unused.

Before scoring, selection was fixed: test entailment thresholds 0.80/0.90/0.95/0.98/0.995,
contradiction thresholds 0.80/0.90/0.95, and margin 0.15 on calibration only. Require zero false
supports and at least four accepted claims; maximize supported coverage, then three-way
accuracy, then stricter thresholds. No audit labels enter `select_policy`. The selected
0.98/0.95 policy becomes the optional runtime default, while the feature remains disabled.

| Audit measure, 24 examples | Baseline 0.90/0.90 | Selected 0.98/0.95 |
| --- | --- | --- |
| Accepted claims | 7 | 6 |
| False supports | 1 | 0 |
| Supported citation precision, one link per claim | 6/7 | 6/6 |
| Supported-claim coverage | 6/6 | 6/6 |
| Three-way accuracy | 20/24 | 23/24 |
| Abstention precision, abstention is positive | 17/17 | 18/18 |
| Abstention recall | 17/18 | 18/18 |

The small denominators matter. Six accepted audit claims cannot establish general reliability.
This experiment isolates the classifier and decision policy; it does not measure retrieval
quality or real generated-answer citation precision.

Read three failures in the report:

1. `claim-v1-036`: "Version 8 supports CSV export" does not establish that CSV export
   **first appeared** in version 8. Entailment scores 0.9559; baseline accepts it, selected
   policy marks it insufficient.
2. `claim-v1-027`: removing temporary files does not establish whether original files are
   removed. The classifier predicts contradiction at 0.9866 instead of insufficient.
   Both decisions withhold the answer, but the three-way error remains.
3. `claim-v1-012`: a release-2 default leaves release 3 unresolved. The model instead
   predicts contradiction at 0.9744. This is a calibration error, not evidence that the
   newer release has an opposite default.

The report records model-load time, serial-pair p50/p95, platform, Python, asset hashes,
dataset hash, implementation hash, per-case scores, and confusion counts. These short-pair
CPU timings are not full-request latency, cold-start budgets, or concurrent-load results.

The separate [answer smoke](results/2026-12-20-claim-answer-smoke.json) runs the actual
local generation model through `generate_grounded_answer` and the real NLI provider on
two synthetic questions: a stated retry limit and an uncovered backup policy. It records
the generation artifact digest, raw output, mapped answer, and elapsed time. It exercises
generation rather than retrieval or the application database; inspect its acceptance flags.

## Reproduce and inspect

```powershell
uv sync --extra verification
uv run python -m scripts.prepare_nli
uv run python -m evals.claim_verification --output claim-verification.json
uv run python -m evals.claim_answer_smoke --output claim-answer-smoke.json
uv run pytest -q
uv run ruff check .
uv run mypy .
```

Keep `VERIFICATION_ENABLED=false` for the established behavior. To evaluate the new path
locally, prepare assets, set it true in local configuration, and restart the API. Runtime
threshold settings are in `.env.example`; changing them changes the decision policy. Do
not promote another threshold from inspecting these audit failures and reuse this audit
as fresh confirmation. This slice adds no migration and does not resolve the already
pending PostgreSQL authentication/migration prerequisite.

## Teach-back and next work

Explain the difference between citation validity, source integrity, relevance, and entailment.
Trace an accepted answer to each checked link. Explain why "supported" is not code execution,
why an extra irrelevant citation rejects the whole answer, and why neutral differs from
contradiction even though both cause abstention. Predict what happens for a 513-token pair.

Next: bounded source/symbol checks for code claims; independently reviewed real KT claim
labels; compound/multi-source and adversarial examples; full-answer evaluation and latency
budgets; durable claim assessments. Isolated execution checks require a separate constrained
design. This slice deliberately executes no retrieved code.

## Primary reading

- [Pinned model card and label order](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall/blob/a150876415327c80daeff35ca6f68f5ed8cf5c24/README.md).
- [Pinned configuration and 512-position architecture](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall/blob/a150876415327c80daeff35ca6f68f5ed8cf5c24/config.json).
- [Tokenizer API: pair encoding and disabling truncation](https://huggingface.co/docs/tokenizers/main/en/api/tokenizer).
