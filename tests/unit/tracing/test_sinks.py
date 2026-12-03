"""SpanSink contract: spans_for_case is oldest first by started_at, ties in write order."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from underwriting.tracing import InMemorySpanSink, SpanRecord

T0 = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)


def _span(case_id, agent: str, offset_s: float) -> SpanRecord:
    return SpanRecord(
        case_id=case_id,
        agent_name=agent,
        started_at=T0 + timedelta(seconds=offset_s),
        duration_ms=1,
    )


async def test_in_memory_sink_orders_by_start_time_not_write_order():
    sink, case_id = InMemorySpanSink(), uuid4()
    # A step that starts first but finishes last is written last.
    await sink.write(_span(case_id, "second_started", 2))
    await sink.write(_span(case_id, "first_started", 1))

    spans = await sink.spans_for_case(case_id)
    assert [s.agent_name for s in spans] == ["first_started", "second_started"]


async def test_in_memory_sink_keeps_write_order_for_equal_start_times():
    sink, case_id = InMemorySpanSink(), uuid4()
    await sink.write(_span(case_id, "attempt_1", 1))
    await sink.write(_span(case_id, "attempt_2", 1))

    spans = await sink.spans_for_case(case_id)
    assert [s.agent_name for s in spans] == ["attempt_1", "attempt_2"]
