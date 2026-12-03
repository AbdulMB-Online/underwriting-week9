"""initial schema: cases, provider_responses, trace_spans, decisions

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "cases",
        sa.Column("case_id", pg.UUID(as_uuid=True), primary_key=True),
        sa.Column("application_id", sa.Text, nullable=False),
        sa.Column("version", sa.Integer, nullable=False, server_default="1"),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("escalation_reason", sa.Text),
        sa.Column("supersedes_case_id", pg.UUID(as_uuid=True), sa.ForeignKey("cases.case_id")),
        sa.Column("superseded_by_case_id", pg.UUID(as_uuid=True), sa.ForeignKey("cases.case_id")),
        sa.Column("is_current", sa.Boolean, nullable=False, server_default=sa.true()),
        sa.Column("raw_application", pg.JSONB, nullable=False),
        sa.Column("intake", pg.JSONB),
        sa.Column("enrichment", pg.JSONB),
        sa.Column("risk", pg.JSONB),
        sa.Column("decision", pg.JSONB),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("ix_cases_application_id", "cases", ["application_id"])
    op.create_index(
        "uq_cases_one_current_per_application",
        "cases",
        ["application_id"],
        unique=True,
        postgresql_where=sa.text("is_current"),
    )

    op.create_table(
        "provider_responses",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("case_id", pg.UUID(as_uuid=True), sa.ForeignKey("cases.case_id"), nullable=False),
        sa.Column("provider", sa.Text, nullable=False),
        sa.Column("payload", pg.JSONB, nullable=False),
        sa.Column(
            "received_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("ix_provider_responses_case_id", "provider_responses", ["case_id"])

    op.create_table(
        "trace_spans",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("case_id", pg.UUID(as_uuid=True), sa.ForeignKey("cases.case_id"), nullable=False),
        sa.Column("agent_name", sa.Text, nullable=False),
        sa.Column("input", pg.JSONB),
        sa.Column("output", pg.JSONB),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("duration_ms", sa.Integer, nullable=False),
        sa.Column("input_tokens", sa.Integer),
        sa.Column("output_tokens", sa.Integer),
    )
    op.create_index("ix_trace_spans_case_id", "trace_spans", ["case_id"])

    op.create_table(
        "decisions",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column(
            "case_id",
            pg.UUID(as_uuid=True),
            sa.ForeignKey("cases.case_id"),
            nullable=False,
            unique=True,
        ),
        sa.Column("outcome", sa.Text, nullable=False),
        sa.Column("decision", pg.JSONB, nullable=False),
        sa.Column(
            "decided_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )


def downgrade() -> None:
    op.drop_table("decisions")
    op.drop_table("trace_spans")
    op.drop_table("provider_responses")
    op.drop_table("cases")
