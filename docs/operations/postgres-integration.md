# PostgreSQL integration gate

KT tests the real Alembic upgrade chain and database coordination independently of external
AI, vector, and connector services. Fast isolated tests still run on Windows and Linux; a
separate Linux CI job requires PostgreSQL 18.7 and fails rather than skipping when its test
database is missing.

## Run a private local cluster

Install the project's locked dependencies and native PostgreSQL binaries, then run:

```powershell
uv sync --frozen --extra verification --extra rerank --extra agents --extra indexes
uv run --no-sync python -m scripts.test_postgres --postgres-bin "C:/Program Files/PostgreSQL/18/bin"
```

The runner creates a new cluster under ignored `.models/postgres-tests/<uuid>`, binds only
to an ephemeral loopback port, uses a generated SCRAM password, and creates a fresh
`kt_test_local_...` database. It supplies test configuration directly to the child process,
removes the temporary password file, and stops its own cluster in `finally`. It also checks
for a running private server after an unsuccessful startup. Existing PostgreSQL services,
application credentials, and application databases are not changed. Logs and stopped test
data remain in the ignored directory for diagnosis.

An optional `--report PATH` saves sanitized server/runtime versions, test counts, exit status,
elapsed time, and shutdown outcome. The committed
[Windows PostgreSQL 18.2 result](results/2026-12-21-answer-tools-postgres.json) records 22 passing
checks with zero skips, failures, or errors. This is a correctness run, not a load benchmark.

## Use an existing disposable test database

Provision a dedicated loopback PostgreSQL database whose name begins `kt_test_`. Set
`KT_TEST_DATABASE_URL` and `DATABASE_URL` in the test process environment to that database,
then run:

```powershell
uv run --no-sync pytest -q -m postgres --require-postgres tests/integration tests/test_connector_lifecycle.py
```

The fixture reads only `KT_TEST_DATABASE_URL` for migration access. It never falls back to
application configuration or `.env`; it rejects non-PostgreSQL URLs, remote hosts, other
database names, and URL query overrides. Credentials stay in secret configuration fields.
Only use explicitly disposable test credentials. The role needs permission to create schemas.

Each run creates a UUID schema, sets it as the sole search path, injects that connection
into Alembic, and drops only that schema afterward. It first upgrades to the previous
freshness revision, seeds legacy rows, then upgrades to head and checks their preservation
and revision/lease backfills. Alembic metadata comparison detects model/schema drift.

## Coverage

The eight PostgreSQL-specific checks verify:

- Real migrations, backfill preservation, and model/schema agreement.
- Enforced foreign keys.
- Snapshot/document/chunk/index publication in FK order and durable revision-aware answer assessments.
- Atomic document/chunk/outbox visibility across separate database connections.
- `SKIP LOCKED` cleanup ownership without blocking another worker's available job.
- Revision locks that block content updates while allowing foreign-key inserts.
- Overlapping connector polls that fetch once and release the owning lease.
- Competing document writers that wait on the source row lock before publication.

Fourteen connector lifecycle cases also run on PostgreSQL, covering refresh/delete/restore,
rollback/retry, cleanup, scope, lease recovery, and generated-content freshness. Their AI and
vector adapters are controlled doubles. The other isolated provider-event test runs in the
normal unit gate. To run that gate without database integration:

```powershell
uv run --no-sync pytest -q -m "not postgres"
```

This gate establishes database behavior under the tested conditions. Applying migrations to
the intended application database, live provider/vector readiness, deployment load/deadlines,
and coordinated rollout/rollback remain separate release checks.

References: [Alembic supplied connections](https://alembic.sqlalchemy.org/en/latest/cookbook.html#sharing-a-connection-with-a-series-of-migration-commands-and-environments),
[PostgreSQL cluster initialization](https://www.postgresql.org/docs/18/app-initdb.html),
[PostgreSQL server control](https://www.postgresql.org/docs/18/app-pg-ctl.html), and
[GitHub Actions PostgreSQL services](https://docs.github.com/en/actions/tutorials/use-containerized-services/create-postgresql-service-containers).
