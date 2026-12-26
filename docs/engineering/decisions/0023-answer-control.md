# ADR 0023 — Reasons, cancellation, and report-only checks

Date: 2026-12-26. Status: accepted.

- **Reason for no answer.** `abstention_reason` is `no_context`, `model_abstained`, `invalid_output`, or
  `claims_rejected`. None of them shows that the sources lack the information. Older records have none.
- **Stopping.** Closing an `/ask` request stops generation at the model's next token and saves nothing.
  While the model is still reading a long prompt it produces no tokens, so stopping waits for the first.
- **Report-only checks.** `VERIFICATION_MODE=report` returns the answer with each claim marked supported,
  contradicted, or not established, instead of rejecting it. The prose check cannot confirm claims about
  code, so `reject`, the default, turns most answers about code into abstentions. Invalid formats, bad
  references, and unmatched source facts are still rejected. `VERIFICATION_ENABLED` stays off because the
  model files must be prepared first.
- **Repositories.** `GET /knowledge-bases/{id}/repositories` lists published repositories and whether
  each has a code-search index.
- **Import folders.** When a reference lookup finds nothing, `suggested_module_roots` names folders from
  which other files do import the module.
