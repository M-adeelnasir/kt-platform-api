"""Document refresh revisions, synthesis fences, and retryable vector cleanup."""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "d3e4f5a6b7c8"
down_revision = "c2d3e4f5a6b7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("sources", sa.Column("sync_lease_id", sa.Uuid(), nullable=True))
    op.add_column(
        "sources", sa.Column("sync_lease_expires_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column(
        "knowledge_bases",
        sa.Column("content_revision", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "knowledge_items",
        sa.Column("content_revision", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "documents",
        sa.Column("ingestion_revision", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column("documents", sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True))
    op.create_table(
        "vector_cleanup_jobs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "workspace_id",
            sa.Uuid(),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "knowledge_base_id",
            sa.Uuid(),
            sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("namespace", sa.String(255), nullable=False),
        sa.Column("vector_ids_json", postgresql.JSONB(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_error", sa.String(128), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("ix_vector_cleanup_jobs_workspace_id", "vector_cleanup_jobs", ["workspace_id"])


def downgrade() -> None:
    op.drop_column("sources", "sync_lease_expires_at")
    op.drop_column("sources", "sync_lease_id")
    op.drop_index("ix_vector_cleanup_jobs_workspace_id", table_name="vector_cleanup_jobs")
    op.drop_table("vector_cleanup_jobs")
    op.drop_column("documents", "deleted_at")
    op.drop_column("documents", "ingestion_revision")
    op.drop_column("knowledge_items", "content_revision")
    op.drop_column("knowledge_bases", "content_revision")
