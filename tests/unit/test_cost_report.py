"""Cost/latency report: tokens, cost and latency per case, computed from captured trace files."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from mock_vendors.scenarios import load_scenarios
from underwriting.cost_report import (
    DEFAULT_TRACES_DIR,
    CaseCost,
    TraceFormatError,
    cost_of_trace_file,
    load_case_costs,
    main,
    render_cost_table,
)
from underwriting.llm.pricing import ModelPrice, PricingNotConfiguredError, PricingTable
from underwriting.models import CaseState, RawApplication
from underwriting.run_cases import write_trace_file
from underwriting.tracing import SpanRecord

PRICING = PricingTable(
    default_model="m",
    models={
        "m": ModelPrice(input_per_million_tokens=10.0, output_per_million_tokens=50.0),
        "fb": ModelPrice(input_per_million_tokens=2.0, output_per_million_tokens=6.0),
    },
)


def _span(  # type: ignore[no-untyped-def]
    case_id, agent: str, ms: int, tokens_in: int, tokens_out: int, *, attempt: int = 1, **kw
):
    return SpanRecord(
        case_id=case_id,
        agent_name=agent,
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
        duration_ms=ms,
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        attempt=attempt,
        **kw,
    )


def _write_known_trace(out_dir: Path) -> Path:
    """Two spans: 1000 ms 3000/400 tokens and 500 ms 1000/100 tokens, written by the real writer."""
    scenario = load_scenarios()["clean_approve"]
    case = CaseState(
        case_id=uuid4(),
        application_id=scenario.application_id,
        raw_application=RawApplication.model_validate(scenario.application),
    )
    spans = [
        _span(case.case_id, "intake_agent", 1000, 3000, 400),
        _span(case.case_id, "enrichment_agent", 500, 1000, 100),
    ]
    return write_trace_file(out_dir, scenario, case, spans, outcome="APPROVE")


def test_known_trace_gives_known_tokens_cost_and_latency(tmp_path: Path) -> None:
    path = _write_known_trace(tmp_path)

    row = cost_of_trace_file(path, PRICING)

    assert row.application_id == "APP-CLEAN-APPROVE"
    assert row.input_tokens == 4000
    assert row.output_tokens == 500
    assert row.latency_ms == 1500
    # (4000 * 10 + 500 * 50) / 1_000_000
    assert row.cost == pytest.approx(0.065)


def test_load_case_costs_reads_every_trace_file_in_a_directory(tmp_path: Path) -> None:
    _write_known_trace(tmp_path)
    (tmp_path / "notes.md").write_text("not a trace")

    rows = load_case_costs(tmp_path, PRICING)

    assert [r.application_id for r in rows] == ["APP-CLEAN-APPROVE"]


def test_table_lists_each_case_and_a_total_row() -> None:
    rows = [
        CaseCost("APP-A", input_tokens=4000, output_tokens=500, latency_ms=1500, cost=0.065),
        CaseCost("APP-B", input_tokens=2000, output_tokens=300, latency_ms=2500, cost=0.035),
    ]

    table = render_cost_table(rows, "USD")

    assert "APP-A" in table
    assert "APP-B" in table
    assert "0.0650" in table
    assert "TOTAL" in table
    assert "0.1000" in table  # summed cost
    assert "4.0" in table  # summed latency, seconds


def test_unconfigured_pricing_refuses_to_report_cost(tmp_path: Path) -> None:
    path = _write_known_trace(tmp_path)

    with pytest.raises(PricingNotConfiguredError):
        cost_of_trace_file(path, PricingTable(default_model="m", models={"m": ModelPrice()}))


def test_trace_with_no_spans_is_flagged_and_does_not_abort_the_report(tmp_path: Path) -> None:
    _write_known_trace(tmp_path)
    scenario = load_scenarios()["old_roof"]
    crashed = CaseState(
        case_id=uuid4(),
        application_id=scenario.application_id,
        raw_application=RawApplication.model_validate(scenario.application),
    )
    write_trace_file(tmp_path, scenario, crashed, [], outcome="ERROR", error="boom")

    rows = load_case_costs(tmp_path, PRICING)

    assert [r.application_id for r in rows] == ["APP-CLEAN-APPROVE", "APP-OLD-ROOF"]
    assert rows[1].cost == 0
    assert "no spans" in render_cost_table(rows, "USD")


def test_file_that_is_not_a_trace_raises(tmp_path: Path) -> None:
    path = tmp_path / "APP-JUNK.txt"
    path.write_text("hello")

    with pytest.raises(TraceFormatError):
        cost_of_trace_file(path, PRICING)


def test_parsed_totals_must_match_the_trace_header(tmp_path: Path) -> None:
    path = _write_known_trace(tmp_path)
    path.write_text(path.read_text().replace("2 spans, 1500 ms", "2 spans, 9999 ms"))

    with pytest.raises(TraceFormatError):
        cost_of_trace_file(path, PRICING)


def test_extra_fields_after_the_token_counts_are_tolerated(tmp_path: Path) -> None:
    path = _write_known_trace(tmp_path)
    path.write_text(path.read_text().replace("3000 in / 400 out", "3000 in / 400 out  cached 12"))

    assert cost_of_trace_file(path, PRICING).input_tokens == 4000


def test_non_ascii_trace_text_is_read_as_utf8(tmp_path: Path) -> None:
    path = _write_known_trace(tmp_path)
    path.write_bytes(path.read_bytes() + "\nnote: José …\n".encode())

    assert cost_of_trace_file(path, PRICING).latency_ms == 1500


def test_table_has_a_mean_row_and_handles_no_cases() -> None:
    rows = [
        CaseCost("APP-A", input_tokens=4000, output_tokens=500, latency_ms=1500, cost=0.06),
        CaseCost("APP-B", input_tokens=2000, output_tokens=300, latency_ms=2500, cost=0.04),
    ]

    table = render_cost_table(rows, "USD")

    assert "MEAN" in table
    assert "0.0500" in table  # mean cost
    assert "2.0" in table  # mean latency, seconds
    assert "MEAN" not in render_cost_table([], "USD")


def test_default_traces_dir_does_not_depend_on_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert DEFAULT_TRACES_DIR.is_absolute()
    assert DEFAULT_TRACES_DIR.is_dir()


def test_cli_prints_the_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_known_trace(tmp_path)

    main([str(tmp_path)])

    assert "APP-CLEAN-APPROVE" in capsys.readouterr().out


def test_cli_exits_1_when_there_are_no_traces(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path)])

    assert exc.value.code == 1
    assert "no APP-*.txt" in capsys.readouterr().err


def test_cli_exits_1_cleanly_when_pricing_file_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_known_trace(tmp_path)
    monkeypatch.setenv("UW_PRICING_PATH", str(tmp_path / "missing.yaml"))

    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path)])

    assert exc.value.code == 1
    assert capsys.readouterr().err.startswith("error:")


def test_cli_exits_1_when_pricing_is_unconfigured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_known_trace(tmp_path)
    unset = tmp_path / "unset.yaml"
    unset.write_text("model: m\n")
    monkeypatch.setenv("UW_PRICING_PATH", str(unset))

    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path)])

    assert exc.value.code == 1
    assert capsys.readouterr().err.startswith("error:")


def _write_mixed_model_trace(out_dir: Path) -> Path:
    scenario = load_scenarios()["clean_approve"]
    case = CaseState(
        case_id=uuid4(),
        application_id=scenario.application_id,
        raw_application=RawApplication.model_validate(scenario.application),
    )
    spans = [
        _span(case.case_id, "intake_agent", 1000, 3000, 400, model="m"),
        _span(case.case_id, "enrichment_agent", 500, 1000, 100, model="fb", fallback=True),
    ]
    return write_trace_file(out_dir, scenario, case, spans, outcome="APPROVE")


def test_each_span_is_priced_by_the_model_that_answered(tmp_path: Path) -> None:
    row = cost_of_trace_file(_write_mixed_model_trace(tmp_path), PRICING)

    assert (row.input_tokens, row.output_tokens) == (4000, 500)
    # (3000*10 + 400*50)/1e6 at "m"  +  (1000*2 + 100*6)/1e6 at "fb"
    assert row.cost == pytest.approx(0.05 + 0.0026)
    assert row.fallback_models == ("fb",)


def test_a_fallback_model_without_a_price_raises_instead_of_guessing(tmp_path: Path) -> None:
    path = _write_mixed_model_trace(tmp_path)
    only_primary = PricingTable(default_model="m", models={"m": PRICING.models["m"]})

    with pytest.raises(PricingNotConfiguredError, match="fb"):
        cost_of_trace_file(path, only_primary)


def test_spans_without_a_model_are_priced_at_the_default_model(tmp_path: Path) -> None:
    row = cost_of_trace_file(_write_known_trace(tmp_path), PRICING)  # no model on its spans

    assert row.cost == pytest.approx(0.065)
    assert row.fallback_models == ()


def test_table_marks_a_case_that_used_the_fallback() -> None:
    rows = [
        CaseCost("APP-A", 4000, 500, 1500, 0.05, fallback_models=("fb",)),
        CaseCost("APP-B", 2000, 300, 2500, 0.03),
    ]

    lines = render_cost_table(rows, "USD").splitlines()

    assert "fallback: fb" in next(ln for ln in lines if "APP-A" in ln)
    assert "fallback" not in next(ln for ln in lines if "APP-B" in ln)


def test_cli_header_lists_the_price_of_every_model_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_mixed_model_trace(tmp_path)
    prices = tmp_path / "prices.yaml"
    prices.write_text(
        "default_model: m\nmodels:\n"
        "  m: {input_per_million_tokens: 10, output_per_million_tokens: 50}\n"
        "  fb: {input_per_million_tokens: 2, output_per_million_tokens: 6}\n"
    )
    monkeypatch.setenv("UW_PRICING_PATH", str(prices))

    main([str(tmp_path)])

    out = capsys.readouterr().out
    assert "m: 10" in out and "fb: 2" in out
