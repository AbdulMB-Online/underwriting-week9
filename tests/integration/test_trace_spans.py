"""PostgresSpanSink writes to the trace_spans table created in [06]."""

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from underwriting.db.repository import CaseRepository
from underwriting.db.tables import TraceSpanRow
from underwriting.models import RawApplication
from underwriting.tracing import PostgresSpanSink, SpanStatus, Tracer

pytestmark = pytest.mark.integration


async def _case(repo: CaseRepository):
    raw = RawApplication(application_id="APP-1", structured={"name": "Ada"}, notes="n")
    return await repo.create_case("APP-1", raw)


async def test_spans_round_trip_with_all_fields(
    session_factory: async_sessionmaker[AsyncSession],
    repo: CaseRepository,
):
    case = await _case(repo)
    sink = PostgresSpanSink(session_factory)
    tracer = Tracer(sink)

    with pytest.raises(RuntimeError):
        async with tracer.span(case.case_id, "enrichment_agent", input={"a": 1}, attempt=1):
            raise RuntimeError("vendor down")
    async with tracer.span(case.case_id, "enrichment_agent", input={"a": 1}, attempt=2) as span:
        span.set_output({"b": 2})

    failed, ok = await sink.spans_for_case(case.case_id)
    assert (failed.attempt, failed.status) == (1, SpanStatus.ERROR)
    assert failed.error is not None and "vendor down" in failed.error
    assert (ok.attempt, ok.status, ok.input, ok.output) == (2, SpanStatus.OK, {"a": 1}, {"b": 2})


async def test_two_cases_of_one_application_have_separate_traces(
    session_factory: async_sessionmaker[AsyncSession],
    repo: CaseRepository,
):
    old = await _case(repo)
    new = await _case(repo)  # re-request: new case, old one superseded
    sink = PostgresSpanSink(session_factory)
    tracer = Tracer(sink)
    async with tracer.span(old.case_id, "intake_agent", input={}):
        pass
    async with tracer.span(new.case_id, "intake_agent", input={}):
        pass
    async with tracer.span(new.case_id, "enrichment_agent", input={}):
        pass

    assert len(await sink.spans_for_case(old.case_id)) == 1
    assert len(await sink.spans_for_case(new.case_id)) == 2


async def test_row_without_case_id_fails_in_the_database(
    session_factory: async_sessionmaker[AsyncSession],
):
    async with session_factory() as session:
        session.add(TraceSpanRow(agent_name="intake_agent", duration_ms=1))
        with pytest.raises(IntegrityError):
            await session.commit()


async def test_span_model_and_fallback_flag_round_trip(
    session_factory: async_sessionmaker[AsyncSession],
    repo: CaseRepository,
):
    from datetime import UTC, datetime

    from underwriting.tracing import SpanRecord

    case = await _case(repo)
    sink = PostgresSpanSink(session_factory)
    started = datetime.now(UTC)
    await sink.write(
        SpanRecord(
            case_id=case.case_id,
            agent_name="intake_agent",
            started_at=started,
            duration_ms=1,
            model="fallback-m",
            fallback=True,
        )
    )
    await sink.write(
        SpanRecord(
            case_id=case.case_id, agent_name="enrichment_agent", started_at=started, duration_ms=1
        )
    )

    first, second = await sink.spans_for_case(case.case_id)
    assert (first.model, first.fallback) == ("fallback-m", True)
    assert (second.model, second.fallback) == (None, False)
