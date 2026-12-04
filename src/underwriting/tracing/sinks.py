"""Where finished spans go: memory (tests) or the `trace_spans` table."""

from typing import Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from underwriting.db.tables import TraceSpanRow
from underwriting.tracing.spans import SpanRecord, SpanStatus


class SpanSink(Protocol):
    """`spans_for_case` returns one case's spans oldest first: by `started_at`, ties in the
    order they were written. `render_trace` keeps that order."""

    async def write(self, span: SpanRecord) -> None: ...

    async def spans_for_case(self, case_id: UUID) -> list[SpanRecord]: ...


class InMemorySpanSink:
    def __init__(self) -> None:
        self._spans: list[SpanRecord] = []

    async def write(self, span: SpanRecord) -> None:
        self._spans.append(span)

    async def spans_for_case(self, case_id: UUID) -> list[SpanRecord]:
        own = [s for s in self._spans if s.case_id == case_id]
        return sorted(own, key=lambda s: s.started_at)  # stable: ties keep write order


class PostgresSpanSink:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = session_factory

    async def write(self, span: SpanRecord) -> None:
        async with self._sessions() as session, session.begin():
            session.add(
                TraceSpanRow(
                    case_id=span.case_id,
                    agent_name=span.agent_name,
                    input=span.input,
                    output=span.output,
                    started_at=span.started_at,
                    duration_ms=span.duration_ms,
                    input_tokens=span.input_tokens,
                    output_tokens=span.output_tokens,
                    status=span.status.value,
                    attempt=span.attempt,
                    error=span.error,
                    model=span.model,
                    fallback=span.fallback,
                )
            )

    async def spans_for_case(self, case_id: UUID) -> list[SpanRecord]:
        async with self._sessions() as session:
            rows = await session.scalars(
                select(TraceSpanRow)
                .where(TraceSpanRow.case_id == case_id)
                .order_by(TraceSpanRow.started_at, TraceSpanRow.id)
            )
            return [
                SpanRecord(
                    case_id=r.case_id,
                    agent_name=r.agent_name,
                    input=r.input,
                    output=r.output,
                    started_at=r.started_at,
                    duration_ms=r.duration_ms,
                    input_tokens=r.input_tokens or 0,
                    output_tokens=r.output_tokens or 0,
                    status=SpanStatus(r.status),
                    attempt=r.attempt,
                    error=r.error,
                    model=r.model,
                    fallback=r.fallback,
                )
                for r in rows
            ]
