"""Cost/latency report: tokens, cost and latency per case, computed from captured trace files."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from mock_vendors.scenarios import load_scenarios
from underwriting.cost_report import (
    CaseCost,
    cost_of_trace_file,
    load_case_costs,
    render_cost_table,
)
from underwriting.llm.pricing import Pricing, PricingNotConfiguredError
from underwriting.models import CaseState, RawApplication
from underwriting.run_cases import write_trace_file
from underwriting.tracing import SpanRecord

PRICING = Pricing(model="m", input_per_million_tokens=10.0, output_per_million_tokens=50.0)


def _span(case_id, agent: str, ms: int, tokens_in: int, tokens_out: int, *, attempt: int = 1):  # type: ignore[no-untyped-def]
    return SpanRecord(
        case_id=case_id,
        agent_name=agent,
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
        duration_ms=ms,
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        attempt=attempt,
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
        cost_of_trace_file(path, Pricing(model="m"))
