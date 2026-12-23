# ADR 0007 — Add opt-in claim/evidence NLI and retain abstention boundaries

Date: 2026-12-20. Status: implemented experimentally; default enablement deferred.

## Decision

Add an optional claim-level prose verifier to the live grounded-generation path. Each
claim cites numbered retrieved passages. The server validates references, scores each
cited link with evidence as premise, and renders an answer only if every link supports
its claim. No independent generated answer can escape the claim mapping. Rejected claim
text is withheld; ordinal/evidence/status diagnostics remain inspectable.

Use the local FP32 ONNX `cross-encoder/nli-deberta-v3-xsmall` model at immutable revision
`a150876415327c80daeff35ca6f68f5ed8cf5c24`, with hard-coded config/tokenizer/model hashes.
Inference never downloads assets or executes remote model Python. No embedding cosine or
retrieval score is interpreted as entailment. This is an evaluated first model, not a
winner established against alternative NLI models.

Keep `VERIFICATION_ENABLED=false`. The optional policy uses entailment 0.98, contradiction
0.95, margin 0.15, selected on the synthetic calibration split. Probabilities are not
calibrated; threshold selection alone does not calibrate them or establish a production gate.

## Evidence

The [report](../results/2026-12-20-claim-verification.json) fixes 24 calibration and 24
audit cases before inference. Selection is restricted to calibration, with a predeclared
grid, zero-false-support requirement, and minimum four accepted examples. Categories cover
negation, numbers, versions, ownership, conditions, and time. Independent label review remains
pending. No reserved developer retrieval questions run.

On audit, baseline thresholds 0.90/0.90 accept seven claims, one unsupported. The selected
policy accepts six of six supported claims and no unsupported ones. Three-way accuracy
is 23/24; one insufficient case is mislabeled contradiction. Calibration also has one
neutral/contradiction error. Both withhold the answer, but this distinction must remain
visible. The audit contains only six supported examples, so perfect observed support
precision cannot establish generalization or justify default enablement.

The false support is instructive: CSV export support in version 8 does not establish its
first introduction in version 8. The baseline accepts entailment 0.9559; selected threshold
rejects it. This audit observation is reported, not used to select the policy.

Tests cover strict schemas, reference bounds/types, multiple claims, every-link aggregation,
no rejected-claim echo, premise/hypothesis order, label mapping, no truncation, invalid logits,
resource limits, deadline/cancellation behavior, changed assets, and scoped API behavior.
The [real-model smoke](../results/2026-12-20-claim-answer-smoke.json) separately exercises
generation and verification on two synthetic examples; it is not answer-quality estimation.

## Consequences

The strict every-link gate sacrifices availability for inspectable citation mappings. Claims
that require combining several passages will abstain even if joint reasoning could succeed.
Pairs above 512 tokens remain insufficient; no truncated passage or max-window score can
silently promote them. Eight claims and four citation positions bound work to 32 pairs.

Enabled dependency failures return HTTP 503. Unsupported or uncertain claims abstain.
Code-behavior claims and server-identified non-prose repository files need a separate check;
the NLI model cannot establish code execution. Legacy connector evidence lacks reliable
content typing. Prose may contain code or false statements; its NLI acceptance establishes
neither runtime correctness nor world truth.

Existing default answers remain on the strict legacy parser, with empty claims and a null
verification field. No-context abstention also has no verification assessment. API fields
are additive. Full claim diagnostics are not persisted in the existing QA table in this
slice. The pending application PostgreSQL migration remains independent of this work.

## Alternatives and promotion gates

Citation presence alone cannot assess support. Cosine similarity measures relatedness, and
the existing relevance reranker has no entailment/contradiction contract. A generation-model
self-critique adds correlated errors and was not chosen as this classifier. Whole-answer NLI
does not provide explicit claim mappings. Selecting the best citation can hide bad citations.

Before enablement: independently review and expand real KT claim labels; evaluate claim
atomicity, omission, multi-source conflicts, question responsiveness, prompt injection and
generated-answer support; compare NLI alternatives and decision policies with fresh audit
data; measure full-request latency, load, and initialization. Add bounded code/source checks
and durable assessment records separately. See [claim verification](../10-claim-verification.md).
