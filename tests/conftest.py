"""Opt-in disposable PostgreSQL schema, migrated using the real Alembic chain."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.schema import CreateSchema, DropSchema

from alembic import command
from config.integration import IntegrationSettings

ROOT = Path(__file__).resolve().parents[1]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-postgres",
        action="store_true",
        help="fail if the test database is not configured",
    )


@pytest.fixture(scope="session")
def postgres_database(request: pytest.FixtureRequest) -> Iterator[Engine]:
    url = IntegrationSettings().database_url()
    if url is None:
        if request.config.getoption("--require-postgres"):
            pytest.fail("KT_TEST_DATABASE_URL is required for this integration gate")
        pytest.skip("set KT_TEST_DATABASE_URL to run real PostgreSQL checks")
    assert url is not None
    schema = "kt_it_" + uuid.uuid4().hex
    admin = create_engine(url, connect_args={"connect_timeout": 5})
    engine: Engine | None = None
    try:
        with admin.begin() as connection:
            connection.execute(CreateSchema(schema))
        engine = create_engine(
            url,
            pool_pre_ping=True,
            connect_args={
                "connect_timeout": 5,
                "options": f"-csearch_path={schema} -cstatement_timeout=15000 -clock_timeout=5000",
            },
        )
        config = Config(str(ROOT / "alembic.ini"))
        config.set_main_option("script_location", str(ROOT / "alembic"))
        with engine.begin() as connection:
            assert connection.scalar(text("SELECT current_schema()")) == schema
            config.attributes["connection"] = connection
            command.upgrade(config, "c2d3e4f5a6b7")
            # Seed the old schema, then verify upgrade/backfill preservation.
            ids = {
                key: uuid.uuid4() for key in ("workspace", "kb", "source", "document", "item", "qa")
            }
            connection.execute(
                text(
                    "INSERT INTO workspaces(id,name,pinecone_namespace) "
                    "VALUES (:workspace,'legacy','legacy')"
                ),
                ids,
            )
            connection.execute(
                text(
                    "INSERT INTO knowledge_bases(id,workspace_id,subject_person_name,status) "
                    "VALUES (:kb,:workspace,'legacy','active')"
                ),
                ids,
            )
            connection.execute(
                text(
                    "INSERT INTO sources(id,workspace_id,knowledge_base_id,"
                    "type,config_json,status) "
                    "VALUES (:source,:workspace,:kb,'google','{}','connected')"
                ),
                ids,
            )
            connection.execute(
                text(
                    "INSERT INTO documents(id,workspace_id,source_id,external_id,text) "
                    "VALUES (:document,:workspace,:source,'legacy','preserved')"
                ),
                ids,
            )
            connection.execute(
                text(
                    "INSERT INTO knowledge_items(id,workspace_id,knowledge_base_id,kind,title,"
                    "body,source_refs_json) "
                    "VALUES (:item,:workspace,:kb,'overview','legacy','preserved','[]')"
                ),
                ids,
            )
            # Old answers acquire no invented verification or revision identity.
            connection.execute(
                text(
                    "INSERT INTO qa_queries(id,workspace_id,knowledge_base_id,question,"
                    "answer,citations_json,abstained) VALUES (:qa,:workspace,:kb,"
                    "'legacy question','legacy answer','[]',false)"
                ),
                ids,
            )
            command.upgrade(config, "head")
            assert connection.execute(
                text("SELECT assessment_json,content_revision,answer FROM qa_queries WHERE id=:qa"),
                ids,
            ).one() == (None, None, "legacy answer")
            assert connection.execute(
                text("SELECT ingestion_revision,deleted_at,text FROM documents WHERE id=:document"),
                ids,
            ).one() == (0, None, "preserved")
            assert (
                connection.scalar(
                    text("SELECT content_revision FROM knowledge_bases WHERE id=:kb"), ids
                )
                == 0
            )
            assert (
                connection.scalar(
                    text("SELECT content_revision FROM knowledge_items WHERE id=:item"), ids
                )
                == 0
            )
            assert connection.execute(
                text("SELECT sync_lease_id,sync_lease_expires_at FROM sources WHERE id=:source"),
                ids,
            ).one() == (None, None)
            connection.execute(text("DELETE FROM workspaces WHERE id=:workspace"), ids)
        yield engine
    finally:
        if engine is not None:
            engine.dispose()
        # Only the UUID schema created above is removed; public/application schemas are untouched.
        with admin.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True, if_exists=True))
        admin.dispose()
