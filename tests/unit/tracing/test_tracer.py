"""Tracer records one span per agent step: agent, input, output, duration, tokens, status."""

from uuid import uuid4

import pytest
from pydantic import BaseModel, ValidationError

from underwriting.llm import FakeLLM, TokenUsage
from underwriting.tracing import InMemorySpanSink, SpanRecord, SpanStatus, Tracer


class Payload(BaseModel):
    name: str


@pytest.fixture
def sink() -> InMemorySpanSink:
    return InMemorySpanSink()


@pytest.fixture
def tracer(sink: InMemorySpanSink) -> Tracer:
    return Tracer(sink)


async def test_span_records_agent_input_output_duration(tracer: Tracer, sink: InMemorySpanSink):
    case_id = uuid4()
    async with tracer.span(case_id, "intake_agent", input=Payload(name="in")) as span:
        span.set_output(Payload(name="out"))

    [rec] = await sink.spans_for_case(case_id)
    assert rec.case_id == case_id
    assert rec.agent_name == "intake_agent"
    assert rec.input == {"name": "in"}
    assert rec.output == {"name": "out"}
    assert rec.duration_ms >= 0
    assert rec.started_at.tzinfo is not None
    assert rec.status is SpanStatus.OK
    assert rec.attempt == 1
    assert rec.error is None


async def test_span_sums_token_usage_across_llm_calls(tracer: Tracer, sink: InMemorySpanSink):
    case_id = uuid4()
    fake = FakeLLM(["a", "b"], usage=TokenUsage(input_tokens=120, output_tokens=30))
    async with tracer.span(case_id, "risk_scoring_agent", input={}) as span:
        llm = span.wrap(fake)
        await llm.complete(system="s", prompt="p")
        await llm.complete(system="s", prompt="p")

    [rec] = await sink.spans_for_case(case_id)
    assert (rec.input_tokens, rec.output_tokens) == (240, 60)


async def test_span_without_llm_call_has_zero_tokens(tracer: Tracer, sink: InMemorySpanSink):
    case_id = uuid4()
    async with tracer.span(case_id, "enrichment_agent", input={}):
        pass
    [rec] = await sink.spans_for_case(case_id)
    assert (rec.input_tokens, rec.output_tokens) == (0, 0)


async def test_failed_step_is_recorded_and_reraised(tracer: Tracer, sink: InMemorySpanSink):
    case_id = uuid4()
    with pytest.raises(RuntimeError, match="vendor down"):
        async with tracer.span(case_id, "enrichment_agent", input={}):
            raise RuntimeError("vendor down")

    [rec] = await sink.spans_for_case(case_id)
    assert rec.status is SpanStatus.ERROR
    assert rec.output is None
    assert rec.error is not None and "vendor down" in rec.error


async def test_failed_step_keeps_tokens_spent_before_the_failure(
    tracer: Tracer, sink: InMemorySpanSink
):
    case_id = uuid4()
    fake = FakeLLM(["a"], usage=TokenUsage(input_tokens=10, output_tokens=5))
    with pytest.raises(ValueError):
        async with tracer.span(case_id, "intake_agent", input={}) as span:
            await span.wrap(fake).complete(system="s", prompt="p")
            raise ValueError("bad output")

    [rec] = await sink.spans_for_case(case_id)
    assert (rec.input_tokens, rec.output_tokens) == (10, 5)


async def test_retries_are_separate_spans_with_attempt_numbers(
    tracer: Tracer, sink: InMemorySpanSink
):
    case_id = uuid4()
    with pytest.raises(RuntimeError):
        async with tracer.span(case_id, "enrichment_agent", input={}, attempt=1):
            raise RuntimeError("timeout")
    async with tracer.span(case_id, "enrichment_agent", input={}, attempt=2) as span:
        span.set_output({"ok": True})

    first, second = await sink.spans_for_case(case_id)
    assert (first.attempt, first.status) == (1, SpanStatus.ERROR)
    assert (second.attempt, second.status) == (2, SpanStatus.OK)


async def test_spans_of_two_cases_for_one_application_stay_separate(
    tracer: Tracer, sink: InMemorySpanSink
):
    old_case, new_case = uuid4(), uuid4()
    async with tracer.span(old_case, "intake_agent", input={"application_id": "APP-1"}):
        pass
    async with tracer.span(new_case, "intake_agent", input={"application_id": "APP-1"}):
        pass
    async with tracer.span(new_case, "enrichment_agent", input={}):
        pass

    assert [s.agent_name for s in await sink.spans_for_case(old_case)] == ["intake_agent"]
    assert [s.agent_name for s in await sink.spans_for_case(new_case)] == [
        "intake_agent",
        "enrichment_agent",
    ]


async def test_span_without_case_id_is_rejected(tracer: Tracer):
    with pytest.raises(ValueError, match="case_id"):
        async with tracer.span(None, "intake_agent", input={}):  # type: ignore[arg-type]
            pass


def test_span_record_requires_case_id():
    with pytest.raises(ValidationError):
        SpanRecord.model_validate(
            {
                "agent_name": "intake_agent",
                "started_at": "2026-12-03T10:00:00+00:00",
                "duration_ms": 1,
            }
        )
