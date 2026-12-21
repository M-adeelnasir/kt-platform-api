"""Durable answer assessments and immutable developer search artifacts."""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "e4f5a6b7c8d9"
down_revision = "d3e4f5a6b7c8"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("qa_queries", sa.Column("content_revision", sa.Integer(), nullable=True))
    op.add_column("qa_queries", sa.Column("assessment_json", postgresql.JSONB(), nullable=True))
    op.create_table(
        "developer_indexes",
        sa.Column(
            "snapshot_id",
            sa.Uuid(),
            sa.ForeignKey("repository_snapshots.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "workspace_id",
            sa.Uuid(),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("payload_json", postgresql.JSONB(), nullable=False),
        sa.Column("payload_sha256", sa.String(64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("ix_developer_indexes_workspace_id", "developer_indexes", ["workspace_id"])


def downgrade() -> None:
    op.drop_index("ix_developer_indexes_workspace_id", table_name="developer_indexes")
    op.drop_table("developer_indexes")
    op.drop_column("qa_queries", "assessment_json")
    op.drop_column("qa_queries", "content_revision")
