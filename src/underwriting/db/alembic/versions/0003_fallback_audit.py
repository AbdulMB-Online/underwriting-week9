"""fallback audit: trace_spans.model/fallback, cases.fallback_models

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("trace_spans", sa.Column("model", sa.Text))
    op.add_column(
        "trace_spans", sa.Column("fallback", sa.Boolean, nullable=False, server_default="false")
    )
    op.add_column(
        "cases",
        sa.Column("fallback_models", pg.JSONB, nullable=False, server_default="[]"),
    )


def downgrade() -> None:
    op.drop_column("cases", "fallback_models")
    op.drop_column("trace_spans", "fallback")
    op.drop_column("trace_spans", "model")
