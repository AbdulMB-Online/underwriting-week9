"""trace_spans: status, attempt, error

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("trace_spans", sa.Column("status", sa.Text, nullable=False, server_default="ok"))
    op.add_column(
        "trace_spans", sa.Column("attempt", sa.Integer, nullable=False, server_default="1")
    )
    op.add_column("trace_spans", sa.Column("error", sa.Text))


def downgrade() -> None:
    op.drop_column("trace_spans", "error")
    op.drop_column("trace_spans", "attempt")
    op.drop_column("trace_spans", "status")
