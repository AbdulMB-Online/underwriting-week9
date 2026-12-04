"""CLI renderer: a legible per-case trace."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from underwriting.tracing import SpanRecord, SpanStatus, render_trace

T0 = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)


def _span(case_id, agent, offset_s, **kw) -> SpanRecord:
    base = {
        "case_id": case_id,
        "agent_name": agent,
        "started_at": T0 + timedelta(seconds=offset_s),
        "duration_ms": 1500,
        "input_tokens": 120,
        "output_tokens": 30,
        "status": SpanStatus.OK,
        "attempt": 1,
        "input": {"k": "in"},
        "output": {"k": "out"},
    }
    return SpanRecord(**(base | kw))


def test_render_lists_steps_in_time_order_with_duration_and_tokens():
    cid = uuid4()
    text = render_trace(cid, [_span(cid, "enrichment_agent", 5), _span(cid, "intake_agent", 0)])

    assert str(cid) in text
    assert text.index("intake_agent") < text.index("enrichment_agent")
    assert "1500" in text or "1.5s" in text
    assert "120" in text and "30" in text


def test_render_shows_failed_attempt_and_error():
    cid = uuid4()
    failed = _span(
        cid,
        "enrichment_agent",
        0,
        status=SpanStatus.ERROR,
        error="RuntimeError: vendor down",
        output=None,
    )
    retry = _span(cid, "enrichment_agent", 3, attempt=2)
    text = render_trace(cid, [failed, retry])

    assert "error" in text.lower()
    assert "vendor down" in text
    assert "attempt 2" in text.lower() or "#2" in text


def test_render_empty_trace_says_so():
    cid = uuid4()
    assert "no spans" in render_trace(cid, []).lower()


def test_render_does_not_mix_other_cases():
    a, b = uuid4(), uuid4()
    text = render_trace(a, [_span(a, "intake_agent", 0), _span(b, "risk_scoring_agent", 1)])
    assert "intake_agent" in text
    assert "risk_scoring_agent" not in text


def test_full_render_keeps_the_whole_input_and_output() -> None:
    cid = uuid4()
    span = _span(cid, "intake_agent", 0).model_copy(
        update={"input": {"notes": "n" * 300}, "output": {"rationale": "r" * 300}}
    )

    short = render_trace(cid, [span])
    full = render_trace(cid, [span], full=True)

    assert "n" * 300 not in short and "r" * 300 not in short  # default stays one-line previews
    assert "n" * 300 in full and "r" * 300 in full


def test_full_render_aligns_continuation_lines_under_the_value() -> None:
    cid = uuid4()
    span = _span(cid, "intake_agent", 0, input={"a": 1})

    lines = render_trace(cid, [span], full=True).splitlines()

    first = next(i for i, line in enumerate(lines) if line.startswith("     input:"))
    value_col = lines[first].index("{")
    assert lines[first + 1] == " " * value_col + '  "a": 1'  # JSON indent of 2 under the brace
    assert lines[first + 2] == " " * value_col + "}"


def test_render_shows_the_model_and_flags_the_fallback():
    cid = uuid4()
    text = render_trace(
        cid,
        [
            _span(cid, "intake_agent", 0, model="primary-m"),
            _span(cid, "risk_scoring_agent", 5, model="fallback-m", fallback=True),
        ],
    )
    intake, risk = (ln for ln in text.splitlines() if ln[:2] in ("1.", "2."))
    assert "model primary-m" in intake and "FALLBACK" not in intake
    assert "model fallback-m" in risk and "FALLBACK" in risk


def test_render_of_a_span_without_a_model_is_unchanged():
    cid = uuid4()
    [line] = (
        ln
        for ln in render_trace(cid, [_span(cid, "intake_agent", 0)]).splitlines()
        if ln.startswith("1.")
    )
    assert line.endswith("tokens 120 in / 30 out")
