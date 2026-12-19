"""Versioned repository evidence; existing documents retain nullable provenance.

Revision ID: c2d3e4f5a6b7
Revises: b1c2d3e4f5a6
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "c2d3e4f5a6b7"
down_revision = "b1c2d3e4f5a6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "repository_snapshots",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "workspace_id",
            sa.Uuid(),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "source_id", sa.Uuid(), sa.ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("repository_key", sa.String(128), nullable=False),
        sa.Column("commit_sha", sa.String(64), nullable=False),
        sa.Column("tree_sha", sa.String(64), nullable=False),
        sa.Column("manifest_sha256", sa.String(64), nullable=False),
        sa.Column("embedding_profile", sa.String(255), nullable=False),
        sa.Column("expected_head", sa.String(64), nullable=True),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index(
        "ix_repository_snapshots_workspace_id", "repository_snapshots", ["workspace_id"]
    )
    op.create_index("ix_repository_snapshots_source_id", "repository_snapshots", ["source_id"])
    op.create_index(
        "ix_repository_snapshot_source_commit",
        "repository_snapshots",
        ["source_id", "commit_sha"],
        unique=True,
    )
    with op.batch_alter_table("documents") as batch:
        for name, kind in [
            ("snapshot_id", sa.Uuid()),
            ("repository_path", sa.String(384)),
            ("blob_sha", sa.String(64)),
            ("content_sha256", sa.String(64)),
        ]:
            batch.add_column(sa.Column(name, kind, nullable=True))
        batch.create_foreign_key(
            "fk_documents_snapshot",
            "repository_snapshots",
            ["snapshot_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch.create_index("ix_documents_snapshot_id", ["snapshot_id"])
    for name in ("start_char", "end_char", "start_line", "end_line"):
        op.add_column("chunks", sa.Column(name, sa.Integer(), nullable=True))


def downgrade() -> None:
    for name in ("start_char", "end_char", "start_line", "end_line"):
        op.drop_column("chunks", name)
    with op.batch_alter_table("documents") as batch:
        batch.drop_index("ix_documents_snapshot_id")
        batch.drop_constraint("fk_documents_snapshot", type_="foreignkey")
        for name in ("snapshot_id", "repository_path", "blob_sha", "content_sha256"):
            batch.drop_column(name)
    op.drop_table("repository_snapshots")
