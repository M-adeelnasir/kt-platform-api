"""Execute the new revision on representative legacy tables; compile PostgreSQL DDL."""

from __future__ import annotations

import io
import runpy
import uuid
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

REVISION = (
    Path(__file__).resolve().parents[1] / "alembic/versions/c2d3e4f5a6b7_repository_snapshots.py"
)


def test_upgrade_downgrade_preserves_legacy_rows_and_adds_nullable_provenance() -> None:
    revision = runpy.run_path(str(REVISION))
    metadata = sa.MetaData()
    sa.Table("workspaces", metadata, sa.Column("id", sa.Uuid(), primary_key=True))
    sa.Table("sources", metadata, sa.Column("id", sa.Uuid(), primary_key=True))
    documents = sa.Table(
        "documents",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("text", sa.Text(), nullable=False),
    )
    chunks = sa.Table(
        "chunks",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("text", sa.Text(), nullable=False),
    )
    engine = sa.create_engine("sqlite://")
    doc_id, chunk_id = uuid.uuid4(), uuid.uuid4()
    with engine.begin() as connection:
        metadata.create_all(connection)
        connection.execute(documents.insert().values(id=doc_id, text="legacy document"))
        connection.execute(chunks.insert().values(id=chunk_id, text="legacy child"))
        with Operations.context(MigrationContext.configure(connection)):
            revision["upgrade"]()
        inspector = sa.inspect(connection)
        assert "repository_snapshots" in inspector.get_table_names()
        assert {c["name"] for c in inspector.get_columns("documents") if c["nullable"]} == {
            "snapshot_id",
            "repository_path",
            "blob_sha",
            "content_sha256",
        }
        assert {c["name"] for c in inspector.get_columns("chunks") if c["nullable"]} == {
            "start_char",
            "end_char",
            "start_line",
            "end_line",
        }
        assert any(
            fk["name"] == "fk_documents_snapshot" for fk in inspector.get_foreign_keys("documents")
        )
        assert connection.execute(sa.select(documents.c.text)).scalar_one() == "legacy document"
        with Operations.context(MigrationContext.configure(connection)):
            revision["downgrade"]()
        assert "repository_snapshots" not in sa.inspect(connection).get_table_names()
        assert {c["name"] for c in sa.inspect(connection).get_columns("documents")} == {
            "id",
            "text",
        }
        assert connection.execute(sa.select(chunks.c.text)).scalar_one() == "legacy child"
    engine.dispose()


def test_revision_emits_postgresql_upgrade_and_downgrade_without_database() -> None:
    revision = runpy.run_path(str(REVISION))
    output = io.StringIO()
    context = MigrationContext.configure(
        dialect_name="postgresql",
        opts={
            "as_sql": True,
            "output_buffer": output,
        },
    )
    with Operations.context(context):
        revision["upgrade"]()
        revision["downgrade"]()
    sql = output.getvalue()
    assert "CREATE TABLE repository_snapshots" in sql
    assert "ALTER TABLE documents ADD COLUMN snapshot_id UUID" in sql
    assert "ADD CONSTRAINT fk_documents_snapshot FOREIGN KEY(snapshot_id)" in sql
    assert "DROP CONSTRAINT fk_documents_snapshot" in sql
    assert "DROP TABLE repository_snapshots" in sql
