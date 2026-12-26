# Continuity — Backend (kt-platform-api)

> **AI-powered knowledge transfer.** When an employee leaves, most of what they know leaves with
> them — the *why* behind decisions, the gotchas, the "ask X about Y". Continuity captures that
> knowledge from the tools they used **and** from their own words, and turns it into a
> **queryable, cited knowledge asset** their successor and team can keep asking questions of for
> months after they're gone.

This repository is the **FastAPI backend** — it owns everything substantial: connectors,
ingestion, retrieval-augmented generation (RAG), the interview engine, synthesis, evaluation, and
the grounded-answers contract. The [frontend lives in **kt-platform-web**](https://github.com/M-adeelnasir/kt-platform-web).

---

## What problem does it solve?

Knowledge-worker attrition quietly destroys institutional knowledge. Documentation goes stale, and
the valuable part lives in people's heads and scattered across their tools. Continuity is built
around one insight: **don't build another documentation tool — build a system that produces a
queryable "digital successor"** that answers questions in natural language, grounded in real
sources, after the person has left.

It's aimed at any knowledge-worker team (engineering, product, data, sales, HR), so ingestion is a
**connector framework**, not a fixed set of integrations.

## The four pillars (how it works)

1. **Ingest** — pull in the artifacts a person touched (code, docs, tickets, chat, email) through
   pluggable connectors, and normalize them.
2. **Elicit** — an AI interviewer asks *grounded, specific* questions to extract the tacit
   knowledge the artifacts don't contain (by text, voice, or video). *This is the moat.*
3. **Synthesize** — turn raw inputs + interviews into structured knowledge (system overview,
   gotchas & landmines, glossary, runbook, contacts) and detect knowledge gaps.
4. **Serve** — cited answers with explicit abstention paths and optional evidence-verification
   checks, plus successor onboarding and exports.

## Key features

- **Grounded-answers contract** — retrieves source context for generation and enforces response/
  citation contracts with explicit abstention paths. Optional claim-evidence verification and
  regression benchmarks track unsupported-output failures.
- **Connectors** — GitHub, Google Workspace (Drive/Docs/Gmail), Atlassian (Jira/Confluence), and
  Microsoft 365 (Outlook/OneDrive/SharePoint/Teams), behind one `Connector` interface. New sources
  are plugins; tokens are encrypted at rest.
- **AI interview engine** — grounded, gap-driven questions; answers are indexed back into the
  knowledge base as first-class sources.
- **Synthesis + gap detector** — regenerates structured artifacts with a fact-check pass and
  surfaces what's missing.
- **Abstention → gap loop** — questions the oracle *couldn't* answer become the next interview.
- **Insights** — workspace dashboard, usage analytics, and an org-wide **knowledge-risk
  (bus-factor)** view that flags single points of failure before they leave.
- **Evaluation** — fixture Q&A checks abstention, substring fact coverage, citation presence, and
  document hit rate. A retrieval-only runner records document-level Recall, Precision, MRR,
  nDCG, and timings. These proxies do not establish claim support or citation correctness.
- **Multi-tenant seam from day one** — every row carries a `workspace_id` and vectors live in one
  namespace, so single-workspace → multi-org later is additive, not a rewrite.

## Architecture

```
Next.js frontend ──HTTPS──▶ FastAPI backend ──▶ Postgres (domain model, via repositories)
                                    │           ▶ Pinecone (chunk embeddings, workspace namespace)
                                    │           ▶ Redis + Celery (ingest / synthesis / sync jobs)
                                    └──────────▶ Ollama (LLM + embeddings; swappable for hosted)
```

Models sit behind `LLMProvider` / `Embedder` interfaces — the MVP runs free/local on Ollama
(`qwen2.5:7b` + `nomic-embed-text`). Changing the generation model is an adapter change.
Changing the embedding model requires re-embedding and a versioned index migration, even when
the new model has the same vector dimension.

## Platform capabilities and engineering evidence

- **Source synchronization:** changed documents refresh their searchable chunks; explicit
  deletion events retire current evidence. Sync leases coordinate workers, and a durable
  outbox retries retired-vector cleanup. See [connector operations](docs/operations/connector-sync.md).
- **Retrieval:** dense and identifier-aware BM25 candidates fused with RRF, scoped to one knowledge
  base. Cross-encoder reranking, context expansion, and embedding caching are optional stages.
- **Source provenance:** immutable repository snapshots and exact commit/blob/path/line
  references, with current and historical source lookup.
- **Conversation:** follow-up questions are searched together with the questions before them, and a
  stopped question stops generation.
- **Developer tools:** read-only code search, Python symbol/reference discovery, CLI/MCP
  interfaces, and bounded resumable investigations. [Persistent developer indexes](docs/operations/developer-tooling.md)
  add paginated text/definition search and opt-in bounded re-export traversal.
- **Answer quality:** [durable assessments and revision-aware history](docs/operations/answer-quality.md),
  plus full-answer capture/review tools with explicit citation-support and abstention metrics.
- **Fresh generated content:** source revisions invalidate older summaries and fence
  in-flight answer/synthesis publication when the underlying material changes.
- **Validation:** [architecture decisions](docs/engineering/decisions),
  [reproducible benchmarks](docs/engineering/results/README.md), a frozen development dataset,
  Windows/Linux CI for lint, strict typing, and isolated integration tests, plus a dedicated
  [PostgreSQL migration/concurrency gate](docs/operations/postgres-integration.md).

### Measured retrieval quality

20 scored development questions over a frozen 54-file snapshot of this codebase, top 5 passages:

| | Recall | MRR | nDCG |
| --- | --- | --- | --- |
| Dense only | 0.708 | 0.643 | 0.618 |
| BM25 only | 0.850 | 0.773 | 0.748 |
| **Hybrid (default)** | **0.875** | **0.838** | **0.810** |
| Hybrid + GTE cross-encoder, top 10 (optional) | 0.875 | 0.879 | 0.845 |

Follow-up questions, answer size limits, and titles in embeddings are measured in ADRs 0020 to 0022. A 3B
local model gave cited answers to 17 of the 20 answerable questions; see the
[recorded run](docs/operations/answer-quality.md#recorded-run).

Reranking improves the order of the results and costs about 4.5 s per question on two CPU cores, so it
is opt-in. It was chosen from six measured models; three of them made ranking worse. See
[ADR 0017](docs/engineering/decisions/0017-reranker-selection.md). Labels are agent-assisted and not yet independently reviewed. See
[ADR 0016](docs/engineering/decisions/0016-hybrid-retrieval-default.md) for latency and method, and
the [engineering overview](docs/engineering/README.md) for every stage and what remains open.

Benchmark results document measured conditions and tradeoffs. Experimental ANN/quantization
runners are offline tools; shared deployment still requires external identity, application
database rollout, live provider validation, and service load/deadline checks.

## Tech stack

FastAPI · Python 3.12 · Pydantic · SQLAlchemy 2.0 + Alembic · Postgres · Pinecone · Celery + Redis
· Ollama · `uv` · `ruff` + `mypy` + `pytest`.

## Repository layout

```
app/          FastAPI app, routers, request/workspace dependencies, Pydantic schemas
ai/           LLMProvider + Embedder interfaces, chunking, RAG, grounded-answer contract
connectors/   connector framework + GitHub / Google / Atlassian / Microsoft plugins
core/         domain services: ingest, interview, synthesis, export, dashboard, insights, onboarding
data/         SQLAlchemy models, Alembic migrations, repositories (the ONLY place that hits Postgres)
vector/       Pinecone client wrapper (namespace-scoped upsert / query / delete)
jobs/         Celery tasks (sync, ingest, synthesize)
evals/        fixture corpus + golden Q&A + eval runner
config/       pydantic-settings configuration
scripts/      database + demo seed scripts
```

## Getting started

Prerequisites: Postgres, Redis, and [Ollama](https://ollama.com) running locally, plus `uv`.

```bash
# 1) Install deps
uv sync

# 2) Configure (copy the example and fill in values)
cp .env.example .env

# 3) Pull local models
ollama pull qwen2.5:7b
ollama pull nomic-embed-text:latest

# 4) Database
uv run python -m scripts.create_database
uv run alembic upgrade head
uv run python -m data.seed

# 5) Run
uv run uvicorn app.main:app --reload --port 8000                    # API -> http://localhost:8000
uv run celery -A jobs.celery_app worker --loglevel=info --pool=solo # background jobs (2nd terminal)

# (optional) rich demo data:
uv run python -m scripts.seed_demo && uv run python -m scripts.seed_activity
```

Interactive API docs: `http://localhost:8000/docs`. (`--pool=solo` is required for Celery on
Windows.)

## Quality gates

```bash
uv run ruff check . && uv run mypy . && uv run pytest
```

Real PostgreSQL checks are opt-in locally and mandatory in their dedicated CI job. See
[database integration operations](docs/operations/postgres-integration.md) to run them on a
private cluster; normal tests do not require application database credentials.

> All configuration and secrets are read via `pydantic-settings` from `.env` (never committed);
> connector tokens are encrypted at rest.
