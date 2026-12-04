"""cases.submitted_by: the login that submitted the case (web UI ownership)

Revision ID: 0004
Revises: 0003
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("cases", sa.Column("submitted_by", sa.Text, nullable=True))
    op.create_index("ix_cases_submitted_by", "cases", ["submitted_by"])


def downgrade() -> None:
    op.drop_index("ix_cases_submitted_by", table_name="cases")
    op.drop_column("cases", "submitted_by")
