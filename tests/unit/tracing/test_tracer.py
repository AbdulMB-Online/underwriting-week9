"""Tracer records one span per agent step: agent, input, output, duration, tokens, status."""

import asyncio
from uuid import uuid4

import pytest
from pydantic import BaseModel, ValidationError

from underwriting.llm import FakeLLM, LLMSchemaError, TokenUsage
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


# --- review findings ---------------------------------------------------------------------


class FakeRun:
    def __init__(self) -> None:
        self.ended = 0
        self.outputs: dict | None = None
        self.metadata: dict = {}

    def add_metadata(self, metadata: dict) -> None:
        self.metadata.update(metadata)

    def add_outputs(self, outputs: dict) -> None:
        self.outputs = outputs

    def end(self, **_: object) -> None:
        self.ended += 1


class FakeLangSmithTrace:
    """Stands in for `langsmith.trace`; the context manager owns ending the run."""

    def __init__(self, run: FakeRun) -> None:
        self.run = run

    def __call__(self, **_: object) -> "FakeLangSmithTrace":
        return self

    def __enter__(self) -> FakeRun:
        return self.run

    def __exit__(self, *_: object) -> bool:
        return False


@pytest.fixture
def langsmith_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("underwriting.tracing.tracer._langsmith_enabled", lambda: True)


async def test_langsmith_run_is_ended_by_its_context_manager_only(
    tracer: Tracer, sink: InMemorySpanSink, langsmith_on: None, monkeypatch: pytest.MonkeyPatch
):
    run = FakeRun()
    monkeypatch.setattr("langsmith.trace", FakeLangSmithTrace(run))
    fake = FakeLLM(["a"], usage=TokenUsage(input_tokens=7, output_tokens=3))
    async with tracer.span(uuid4(), "intake_agent", input={}) as span:
        await span.wrap(fake).complete(system="s", prompt="p")
        span.set_output({"b": 2})

    assert run.ended == 0
    assert run.outputs == {"output": {"b": 2}}
    assert run.metadata["input_tokens"] == 7


async def test_langsmith_setup_failure_does_not_break_the_step(
    tracer: Tracer, sink: InMemorySpanSink, langsmith_on: None, monkeypatch: pytest.MonkeyPatch
):
    def boom(**_: object) -> None:
        raise ConnectionError("langsmith unreachable")

    monkeypatch.setattr("langsmith.trace", boom)
    case_id = uuid4()
    async with tracer.span(case_id, "intake_agent", input={}) as span:
        span.set_output({"ok": True})

    [rec] = await sink.spans_for_case(case_id)
    assert rec.status is SpanStatus.OK and rec.output == {"ok": True}


async def test_langsmith_teardown_failure_does_not_mask_the_step_error(
    tracer: Tracer, sink: InMemorySpanSink, langsmith_on: None, monkeypatch: pytest.MonkeyPatch
):
    class BadRun(FakeRun):
        def add_outputs(self, outputs: dict) -> None:
            raise ConnectionError("langsmith unreachable")

    monkeypatch.setattr("langsmith.trace", FakeLangSmithTrace(BadRun()))
    case_id = uuid4()
    with pytest.raises(RuntimeError, match="vendor down"):
        async with tracer.span(case_id, "enrichment_agent", input={}):
            raise RuntimeError("vendor down")

    [rec] = await sink.spans_for_case(case_id)
    assert rec.status is SpanStatus.ERROR and "vendor down" in (rec.error or "")


class SlowSink(InMemorySpanSink):
    async def write(self, span: SpanRecord) -> None:
        await asyncio.sleep(0.05)
        await super().write(span)


async def test_span_write_survives_a_second_cancellation():
    sink = SlowSink()
    tracer = Tracer(sink)
    case_id = uuid4()

    async def step() -> None:
        async with tracer.span(case_id, "risk_scoring_agent", input={}):
            await asyncio.sleep(10)

    task = asyncio.create_task(step())
    await asyncio.sleep(0.01)
    task.cancel()  # e.g. a timeout
    await asyncio.sleep(0.01)
    task.cancel()  # e.g. shutdown, while the span is being written
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.1)

    [rec] = await sink.spans_for_case(case_id)
    assert rec.status is SpanStatus.ERROR
    assert "cancel" in (rec.error or "").lower()


async def test_error_text_is_truncated(tracer: Tracer, sink: InMemorySpanSink):
    case_id = uuid4()
    with pytest.raises(ValueError):
        async with tracer.span(case_id, "intake_agent", input={}):
            raise ValueError("ssn=123-45-6789 " * 500)

    [rec] = await sink.spans_for_case(case_id)
    assert rec.error is not None and len(rec.error) <= 500


async def test_tokens_spent_on_a_failed_llm_call_are_recorded(
    tracer: Tracer, sink: InMemorySpanSink
):
    case_id = uuid4()
    bad = LLMSchemaError(
        "does not match schema", usage=TokenUsage(input_tokens=90, output_tokens=40)
    )
    fake = FakeLLM([bad])
    with pytest.raises(LLMSchemaError):
        async with tracer.span(case_id, "risk_scoring_agent", input={}) as span:
            await span.wrap(fake).complete(system="s", prompt="p")

    [rec] = await sink.spans_for_case(case_id)
    assert (rec.input_tokens, rec.output_tokens) == (90, 40)


async def test_llm_error_without_usage_still_works():
    assert LLMSchemaError("x").usage is None


async def test_application_id_as_case_id_is_rejected_up_front(tracer: Tracer):
    ran = False
    with pytest.raises(ValueError, match="case_id"):
        async with tracer.span("APP-1", "intake_agent", input={}):  # type: ignore[arg-type]
            ran = True
    assert not ran


# --- LangSmith token and cost columns --------------------------------------------------------


class RecordingTrace:
    """Stands in for `langsmith.trace`, handing out a fresh run per call and keeping each call."""

    def __init__(self, fail_for: str | None = None) -> None:
        self.calls: list[dict] = []
        self.runs: list[FakeRun] = []
        self._fail_for = fail_for

    def __call__(self, **kwargs: object) -> "RecordingTrace":
        if kwargs.get("run_type") == self._fail_for:
            raise ConnectionError("langsmith unreachable")
        self.calls.append(kwargs)
        self.runs.append(FakeRun())
        return self

    def __enter__(self) -> FakeRun:
        return self.runs[-1]

    def __exit__(self, *_: object) -> bool:
        return False

    def llm_runs(self) -> list[tuple[dict, FakeRun]]:
        return [
            (c, r) for c, r in zip(self.calls, self.runs, strict=True) if c.get("run_type") == "llm"
        ]


async def test_each_llm_call_is_an_llm_run_with_native_usage_and_model(
    tracer: Tracer, langsmith_on: None, monkeypatch: pytest.MonkeyPatch
):
    """LangSmith fills its token and cost columns only from `llm` runs carrying usage_metadata."""
    rec = RecordingTrace()
    monkeypatch.setattr("langsmith.trace", rec)
    fake = FakeLLM(
        ["a", {"name": "x"}], usage=TokenUsage(input_tokens=7, output_tokens=3), model="fable-x"
    )

    async with tracer.span(uuid4(), "intake_agent", input={}) as span:
        llm = span.wrap(fake)
        await llm.complete(system="s", prompt="p")
        await llm.structured(system="s", prompt="p", output_model=Payload)

    calls = rec.llm_runs()
    assert len(calls) == 2  # one per call, both kinds
    for kwargs, run in calls:
        assert run.outputs is not None
        assert run.outputs["usage_metadata"] == {
            "input_tokens": 7,
            "output_tokens": 3,
            "total_tokens": 10,
        }
        assert run.metadata["ls_model_name"] == "fable-x"
        assert kwargs["inputs"] == {"system": "s", "prompt": "p"}


async def test_a_failing_llm_call_is_still_raised_through_its_llm_run(
    tracer: Tracer, langsmith_on: None, monkeypatch: pytest.MonkeyPatch
):
    rec = RecordingTrace()
    monkeypatch.setattr("langsmith.trace", rec)
    fake = FakeLLM([LLMSchemaError("bad")])

    with pytest.raises(LLMSchemaError):
        async with tracer.span(uuid4(), "intake_agent", input={}) as span:
            await span.wrap(fake).complete(system="s", prompt="p")

    assert len(rec.llm_runs()) == 1  # the attempt is visible in LangSmith, error and all


async def test_langsmith_failure_on_an_llm_run_does_not_break_the_call(
    tracer: Tracer, sink: InMemorySpanSink, langsmith_on: None, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("langsmith.trace", RecordingTrace(fail_for="llm"))
    fake = FakeLLM(["a"], usage=TokenUsage(input_tokens=7, output_tokens=3))

    async with tracer.span(uuid4(), "intake_agent", input={}) as span:
        result = await span.wrap(fake).complete(system="s", prompt="p")

    assert result.text == "a"
    assert sink._spans[0].input_tokens == 7  # the local trace is unaffected


async def test_span_records_the_model_that_answered(tracer: Tracer, sink: InMemorySpanSink):
    case_id = uuid4()
    async with tracer.span(case_id, "risk_scoring_agent", input={}) as span:
        await span.wrap(FakeLLM(["a"], model="primary-m")).complete(system="s", prompt="p")

    [rec] = await sink.spans_for_case(case_id)
    assert rec.model == "primary-m"
    assert rec.fallback is False


async def test_span_flags_an_answer_from_the_fallback_model(tracer: Tracer, sink: InMemorySpanSink):
    from underwriting.llm import FallbackLLMClient, LLMTimeoutError

    case_id = uuid4()
    llm = FallbackLLMClient(
        FakeLLM([LLMTimeoutError("down")], model="primary-m"), FakeLLM(["a"], model="fallback-m")
    )
    async with tracer.span(case_id, "risk_scoring_agent", input={}) as span:
        await span.wrap(llm).complete(system="s", prompt="p")

    [rec] = await sink.spans_for_case(case_id)
    assert rec.model == "fallback-m"
    assert rec.fallback is True


async def test_span_without_an_llm_call_has_no_model(tracer: Tracer, sink: InMemorySpanSink):
    case_id = uuid4()
    async with tracer.span(case_id, "enrichment_agent", input={}):
        pass
    [rec] = await sink.spans_for_case(case_id)
    assert rec.model is None
    assert rec.fallback is False


async def test_a_failed_call_on_the_fallback_is_attributed_to_its_model(
    tracer: Tracer, sink: InMemorySpanSink
):
    case_id = uuid4()
    bad = LLMSchemaError("bad json", usage=TokenUsage(input_tokens=90, output_tokens=40))
    bad.model, bad.fallback = "fallback-m", True
    with pytest.raises(LLMSchemaError):
        async with tracer.span(case_id, "risk_scoring_agent", input={}) as span:
            await span.wrap(FakeLLM([bad])).complete(system="s", prompt="p")

    [rec] = await sink.spans_for_case(case_id)
    assert (rec.model, rec.fallback) == ("fallback-m", True)
    assert (rec.input_tokens, rec.output_tokens) == (90, 40)
