# Lesson 3 — A source-grounded developer benchmark

Milestone 1, second implementation slice. Updated: 2026-12-13.

The earlier hard fixture had only three chunks. This step adds a frozen KT source corpus:
**54 nonempty Python files, 79 passages, and 30 developer questions**. Production retrieval
behavior is unchanged.

## What is frozen

The [dataset](../../evals/datasets/kt_developer_v1.json) embeds source text, per-file SHA-256,
an aggregate snapshot hash, its parent Git revision, and dirty-working-tree status. Sources
come only from `ai`, `app`, `config`, `connectors`, `core`, `data`, `jobs`, and `vector`. Tests,
evaluation questions, generated reports, private attachments, and environment files are excluded.

The snapshot includes uncommitted grounding and retrieval work. Its parent commit alone cannot
reproduce it; the embedded source and hashes identify the evaluated code. Loading never fetches
a live URL or opens source paths named by judgments. Later checkout edits cannot silently change
what an existing citation means.

The builder reads allowlisted Python source as text and resolves authored anchors to exact line
ranges. It never imports or executes snapshot source. It refuses to overwrite an existing dataset;
source/label changes should be released as a new version. The companion
[JSON schema](../../evals/datasets/kt_developer_v1.schema.json) describes the format. Python
validation additionally checks hashes, source references, quotes, and split integrity; JSON
Schema alone does not establish those guarantees.

## Questions, relevance, and review status

Each question has an ID, category, topic group, split, answerability, expected claims, and source
judgments. Each judgment identifies a path, inclusive one-based start/end lines, exact quote,
grade (0 irrelevant, 1 useful context, 2 direct evidence), and rationale. Absence questions have
no positive evidence and give a reason scoped to this frozen corpus. They do not assert that
information is unavailable everywhere or that a feature is absent from deployments.

Examples include stale connector content, the HTTP-to-Celery ingestion path, transaction
ownership, malformed answers, and production measurements the source cannot establish.

Codex authored the questions and checked their anchors and supporting code before retrieval ran.
**Independent human review is pending.** These are 30 initial source-checked labels, not an
independently validated golden set. The [development review](developer-v1-review.md) shows the
24 development questions, expected claims, quotes, and grades. Review semantic adequacy and
missing evidence, not just whether a quote occurs in a file.

Judgments are not exhaustive: most other passages remain unjudged. A returned unjudged passage
earns zero gain under our convention but is not a verified negative. Pool candidates from future
retrievers and version label corrections before claiming reliable comparisons. Finding labeled
code does not prove that a generated answer would be correct.

## Split discipline

Development contains **24 questions: 20 answerable and 4 unanswerable**. The reserved test split
contains **6 questions: 5 answerable and 1 unanswerable**. Related topic groups stay together.
The validator also rejects positive corpus passages shared across development and test labels.
The searchable corpus is shared; that is distinct from sharing question/answer judgments.

`evals.developer` defaults to development only. Validation reads labels to check integrity, but
the baseline queries only development questions. The reserved test split has not been run.
It is a small, prospectively reserved split from the same authoring process, not an independent
external benchmark. Freeze candidate-system decisions before explicitly evaluating it.

## Mapping source evidence onto chunks

The fixture uses the same 450-word windows and 68-word overlap as live ingestion. It retains
original character/line coordinates while embedding the same whitespace-normalized text.
Paths and question labels are **not prepended to embedding input**. Passage identity includes
the source path, full file hash, and character range.

A passage inherits a judgment only when it fully contains the annotated span, ignoring surrounding
whitespace. Partial overlap earns no credit. If several judgments match, the passage gets their
maximum grade. Every positive span must be containable in at least one frozen passage. Invalid,
mismatched, or unreachable evidence is rejected before model calls.

We report two complementary views:

- **Passage Recall/Precision/MRR/nDCG@k:** score passage IDs against mapped grades. Overlapping
  chunks can both be relevant; the relevant-passage denominator depends on chunking.
- **Evidence coverage@k:** fraction of annotated positive source spans fully contained in at
  least one returned passage. Repeated coverage of one span cannot earn repeated credit. Useful
  context counts as positive too, and results still depend on annotation completeness.

Neither establishes entailment, executable behavior, answer quality, or abstention accuracy.
Unanswerable questions remain unscored for ranking; answer generation is not run. Full containment
and overlapping windows must remain explicit when comparing chunkers.

## Reproduce the checks and development run

From the repository root:

```powershell
uv run python -m evals.developer --validate-only
uv run python -m evals.developer --split dev --top-k 5 --output docs/engineering/results/2026-12-13-developer-dev-k5.json
uv run pytest -q
uv run ruff check .
uv run mypy .
```

Offline validation requires no running model. The real benchmark uses local Ollama embeddings,
bounded batches, shared dense candidate search, and exact in-memory cosine search. Reports retain
dataset/snapshot/code/model hashes, settings, per-question source passages, category results,
metrics, coverage, and timing. Dataset/model/code changes during a run cause failure.

Query timing includes embedding, exact search, and passage lookup. It excludes grading, source
loading, validation, generation, and DB hydration. Index time covers embedding and vector insertion.
These are small serial observations, not production load measurements or a Pinecone benchmark.

Validation: **91 tests passed; Ruff passed; mypy passed for 82 source files**. Tests cover tampering,
invalid paths/grades/ranges, answerability, group and passage leakage, word-window parity, exact
containment, default split selection, offline behavior, and complete JSON report export.

## Our next learning step

Open the development review at `kt-009` (transactions) or `kt-017` (source polling). Identify which
spans are needed for a complete answer and why finding one relevant file is insufficient. Then
inspect a missed or partly covered baseline question and decide whether the problem is candidate
retrieval, chunk boundaries, or incomplete labels.

Review labels before tuning. Then shortlist embedding/reranking candidates against domain tasks
and deployment constraints, and compare them on development data. Grow toward 100–150 reviewed
questions with additional repositories before claiming broad developer-tool reliability.
