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
embedding caching and stage timing. See [Lesson 11](../11-python-source-facts.md).
