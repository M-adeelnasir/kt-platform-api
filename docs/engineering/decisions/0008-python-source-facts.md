# ADR 0008 — Admit server-rendered Python syntax facts, keep behavior unresolved

Date: 2026-12-20. Status: implemented behind existing disabled verification flag.

## Decision

Extend the claim verifier with a narrow `source_fact` variant. The generation model
selects one catalogue ID and one citation number; it cannot provide the fact's text.
The server renders positive definition-location and scalar-literal-default facts from
original, scoped, current Python source. Every whole definition must fit inside the
cited chunk's original source range. Every fact includes the exact commit and location.

This extends [ADR 0007](0007-claim-evidence-verification.md): source files can now support
these typed syntax facts. Free-form code behavior remains insufficient, and prose still
uses the same NLI decision policy. A supported definition does not establish a supported
arbitrary assertion about it. All claims must pass before any answer claims are shown.

## Evidence and bounds

Tests cover original-source coordinates and default alignment, computed/default rejection,
partial declarations, duplicate qualified names, omitted conditional/local definitions,
resource admission, forged IDs/extra text/wrong citations, stale revisions, and scoped SQL/API
behavior. Indexed source includes a side-effect marker test that is never executed.

The [initial smoke](../results/2026-12-20-source-facts-smoke-initial.json) captures committed Git
source, publishes with actual Nomic embeddings to isolated storage, runs live hybrid
retrieval, and checks catalogue claims through the real verifier. Eight deterministic
challenges cover admission and rejection boundaries. Optional actual Qwen generation asks
for the declared literal default of `reciprocal_rank_fusion.rank_constant`. The report stores
raw output, expected symbol/parameter, acceptance flag, model artifacts, source evidence,
timings, and measured implementation identity. It is a functional example, not a quality gain.
All eight deterministic challenges pass. Initial Qwen generation omits the required claim
`kind`, and the strict parser abstains. The generation acceptance check fails; preserve this
run while improving prompt clarity, without inferring missing discriminants in the parser.

Follow-up: the [single-schema rerun](../results/2026-12-20-source-facts-smoke-single-schema.json) uses one
explicit output contract and complete copyable claim objects. It passes generation acceptance
and all eight contract checks; the required discriminant remains strict. The chosen fact is
the literal `rank_constant=60` declaration at lines 24-46 of the same captured revision.
Its 108.83-second CPU generation time is still unsuitable for assuming interactive readiness.
The [initial prose regression](../results/2026-12-20-source-facts-prose-regression-initial.json)
catches an invented fact ID for prose when no catalogue exists. Validation withholds that
answer; the uncovered question still abstains. Prompt variants need to depend on catalogue
availability. These small examples do not establish answer quality or change the disabled default.

Final correction: only offer the source-fact variant when an actual server catalogue is
present. Without one, use the prose/behavior contract. The
[final prose regression](../results/2026-12-20-source-facts-prose-regression.json) now passes
both supported/uncovered checks; the [final source smoke](../results/2026-12-20-source-facts-smoke.json)
passes the declaration question and eight contract checks with the final implementation,
recording 102.36 seconds generation/verification. Source parsing, ID checks,
required discriminants, and NLI thresholds are unchanged. The prompt experiment and its
prose failure remain in `740bddd`, alongside the first implementation in `bec890c`.

Parsing is bounded to 200 KB/10,000 nodes/256 definitions per file and eight class nesting
levels. Requests admit at most eight parsed Python documents, 32 source chunks, 32 catalogue
facts, and 12,288 bytes of catalogue JSON. Parser-unavailable files produce no facts;
request/catalogue excess is explicit HTTP 503. Integrity failures retain provenance errors.

The existing default remains disabled; word publication remains default. No migration is
added and no production DB/vector writes occur in the experiment.

## Consequences and alternatives

Positive syntax facts are deterministic and more narrowly specified than prose NLI. The
cost is restricted coverage: no inferred constants, calls, containers, runtime defaults,
import resolution, references, or behavior. Long/partial definitions and some class chunks
cannot produce facts. Omitted entries do not establish nonexistence. Parser success does
not establish compiler success, execution, or unchanged runtime bindings.

A mere symbol substring could incorrectly validate arbitrary prose. NLI cannot establish
execution semantics. A broader static analyzer would require explicit binding and language
semantics; retrieved-code execution requires a separate isolated design. None is substituted
for this contract. The source-fact ID binds exact chunk/provenance/operation/parameter/text;
it is an identity check, not an access-control mechanism or evidence of user authorization.

Before promotion: independently reviewed real claims, question relevance/omission evaluation,
compound/multi-source conflicts and adversarial content, exact prompt-token budgets, durable
assessment records, and full-request load testing. Next implementation addresses bounded
embedding caching and stage timing. See [source facts](../11-python-source-facts.md).
