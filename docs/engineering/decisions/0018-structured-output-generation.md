# ADR 0018 — Schema-constrained grounded generation

Status: accepted, on by default since 2026-12-26. `STRUCTURED_OUTPUT_ENABLED=false` turns it off.

## Update, 2026-12-26

With Qwen2.5 3B, one of 23 plain JSON replies was a correct answer missing the `abstained` field, so it was
discarded. With the schema it was accepted. The four preselected questions below gave the same outcomes
in both modes. The schema changes only the format, and every reply still passes the same parser and
citation checks, so it is now the default. Six questions with one model is a small comparison, and the
default 7B model was not measured. See [the recorded run](../../operations/answer-quality.md#recorded-run).

## Original decision

Date: 2026-12-22.

The full-answer development run has surfaced invalid response-schema abstentions from the
small local model. The current Ollama adapter requests JSON syntax but the application
requires a stricter answer/claim object. Keep the existing parser and citation/evidence
checks; investigate requesting the same Pydantic JSON schema at generation time.

Use an optional provider capability so other LLM adapters retain their current interface.
Keep rollout opt-in until answer-support review: valid shape does not establish evidence
support, and constraining decoding can change which factual claims are generated. An adapter
that supports schema generation must fail explicitly on service errors rather than silently
retrying unconstrained output. All generated content still passes the existing answer gates.

A model service failure returns HTTP 503 with or without the flag, and records no answer.

The recorded 24-question run used `llama3.2:1b`, not the configured default `qwen2.5:7b`, so its
abstentions do not describe the default model. Run the comparison on the default model.

For the first paired development diagnostic, select `kt-001`, `kt-004`, `kt-006`, and `kt-008`
before inspecting their completed answers: workspace scope, malformed-output handling,
unanswerable measurement, and chunk defaults. Keep the frozen corpus, exact retrieved context,
model digest, temperature, context length, output-token and timeout budgets identical. Record
both raw generations and parsed answers. Compare schema validity and answer/abstention counts;
review semantic support separately. These four development cases are not a held-out quality
estimate, and they cannot justify a general accuracy claim or automatic production promotion.

Source: [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)
documents passing a Pydantic JSON schema in the `format` field and validating the response.
