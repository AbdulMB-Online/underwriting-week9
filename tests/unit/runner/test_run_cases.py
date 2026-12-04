"""Live-run helpers: scenario aliases and one legible trace file per application."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from mock_vendors.scenarios import load_scenarios
from underwriting import run_cases
from underwriting.config import Settings
from underwriting.llm import LLMError
from underwriting.models import CaseState, CaseStatus, RawApplication
from underwriting.run_cases import (
    SCENARIO_ALIASES,
    InjectedFault,
    UnknownScenarioError,
    parse_inject_fault,
    resolve_scenarios,
    write_trace_file,
)
from underwriting.tracing import SpanRecord

AGENTS = ["intake_agent", "enrichment_agent", "risk_scoring_agent", "recommendation_agent"]


def test_aliases_resolve_to_one_scenario_per_outcome() -> None:
    scenarios = load_scenarios()

    picked = resolve_scenarios(["approve", "refer", "deny"], scenarios)

    assert [s.expected_outcome for s in picked] == ["APPROVE", "REFER_HUMAN", "DENY"]
    assert len({s.application_id for s in picked}) == 3
    assert set(SCENARIO_ALIASES) == {"approve", "refer", "deny"}


def test_a_scenario_key_is_accepted_as_is() -> None:
    scenarios = load_scenarios()

    assert [s.key for s in resolve_scenarios(["wildfire_zone"], scenarios)] == ["wildfire_zone"]


def test_unknown_name_is_reported_with_the_valid_choices() -> None:
    with pytest.raises(UnknownScenarioError, match="nope.*approve"):
        resolve_scenarios(["nope"], load_scenarios())


def _spans(case_id) -> list[SpanRecord]:
    return [
        SpanRecord(
            case_id=case_id,
            agent_name=name,
            input={"in": name + "-" * 200},
            output={"out": name + "+" * 200},
            started_at=datetime(2026, 12, 3, 12, 0, i, tzinfo=UTC),
            duration_ms=1000 + i,
            input_tokens=100 + i,
            output_tokens=50 + i,
        )
        for i, name in enumerate(AGENTS)
    ]


def _case(scenario_key: str):
    scenario = load_scenarios()[scenario_key]
    case = CaseState(
        case_id=uuid4(),
        application_id=scenario.application_id,
        raw_application=RawApplication.model_validate(scenario.application),
        status=CaseStatus.RECEIVED,
    )
    return scenario, case


def test_trace_file_is_named_after_the_application_and_shows_all_four_agents(
    tmp_path: Path,
) -> None:
    scenario, case = _case("clean_approve")

    path = write_trace_file(tmp_path, scenario, case, _spans(case.case_id), outcome="APPROVE")

    assert path == tmp_path / "APP-CLEAN-APPROVE.txt"
    text = path.read_text()
    for name in AGENTS:
        assert name in text
        assert name + "-" * 200 in text  # full input, not a preview
        assert name + "+" * 200 in text  # full output, not a preview
    assert "1000 ms" in text and "100 in / 50 out" in text  # duration and tokens per agent


def test_trace_file_states_expected_and_actual_outcome(tmp_path: Path) -> None:
    scenario, case = _case("severe_multi_hazard")

    text = write_trace_file(
        tmp_path, scenario, case, _spans(case.case_id), outcome="REFER_HUMAN"
    ).read_text()

    assert "expected: DENY" in text
    assert "actual:   REFER_HUMAN" in text
    assert str(case.case_id) in text


def test_trace_file_header_says_plainly_whether_the_outcome_matched(tmp_path: Path) -> None:
    scenario, case = _case("severe_multi_hazard")

    hit = write_trace_file(tmp_path, scenario, case, _spans(case.case_id), outcome="DENY")
    miss = write_trace_file(
        tmp_path / "m", scenario, case, _spans(case.case_id), outcome="REFER_HUMAN"
    )

    assert "result:   MATCH" in hit.read_text()
    assert "result:   MISMATCH" in miss.read_text()


def test_a_crashed_run_is_marked_error_with_its_reason(tmp_path: Path) -> None:
    scenario, case = _case("severe_multi_hazard")

    text = write_trace_file(
        tmp_path,
        scenario,
        case,
        _spans(case.case_id)[:2],  # the spans recorded before the crash
        outcome="ERROR",
        error="LLMTimeoutError: foundry timed out",
    ).read_text()

    assert "actual:   ERROR" in text
    assert "result:   MISMATCH" in text
    assert "error:    LLMTimeoutError: foundry timed out" in text
    assert "intake_agent" in text and "risk_scoring_agent" not in text


def test_inject_fault_spec_names_an_agent_and_a_failure_count() -> None:
    assert parse_inject_fault("risk_scoring_agent:3") == InjectedFault("risk_scoring_agent", 3)
    assert parse_inject_fault("risk_scoring_agent") == InjectedFault("risk_scoring_agent", 3)


@pytest.mark.parametrize("spec", ["nope:3", "risk_scoring_agent:0", "risk_scoring_agent:x", ""])
def test_a_bad_inject_fault_spec_is_rejected_with_a_reason(spec: str) -> None:
    with pytest.raises(ValueError, match="inject-fault"):
        parse_inject_fault(spec)


@pytest.mark.parametrize(
    ("argv", "expected"), [(["approve"], False), (["approve", "--rerun"], True)]
)
def test_rerun_flag_is_passed_to_the_runner(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: bool
) -> None:
    seen: dict[str, object] = {}

    async def fake_run_scenarios(*args: object, **kwargs: object) -> bool:
        seen.update(kwargs)
        return True

    monkeypatch.setattr(run_cases, "run_scenarios", fake_run_scenarios)

    run_cases.main(argv)

    assert seen["rerun"] is expected


@pytest.mark.parametrize(
    ("argv", "expected"), [(["approve"], False), (["approve", "--primary-down"], True)]
)
def test_primary_down_flag_is_passed_to_the_runner(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: bool
) -> None:
    seen: dict[str, object] = {}

    async def fake_run_scenarios(*args: object, **kwargs: object) -> bool:
        seen.update(kwargs)
        return True

    monkeypatch.setattr(run_cases, "run_scenarios", fake_run_scenarios)

    run_cases.main(argv)

    assert seen["primary_down"] is expected


async def test_primary_down_without_a_configured_fallback_is_refused(tmp_path: Path) -> None:
    [scenario] = resolve_scenarios(["approve"], load_scenarios())

    with pytest.raises(LLMError, match="UW_OPENAI_API_KEY"):
        await run_cases.run_scenarios(
            [scenario], tmp_path, Settings(_env_file=None), primary_down=True
        )


def test_main_reports_a_missing_fallback_and_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def refuse(*args: object, **kwargs: object) -> bool:
        raise LLMError(
            "--primary-down needs a fallback: set UW_OPENAI_API_KEY and UW_FALLBACK_MODEL"
        )

    monkeypatch.setattr(run_cases, "run_scenarios", refuse)

    with pytest.raises(SystemExit) as exc:
        run_cases.main(["approve", "--primary-down"])

    assert exc.value.code == 2
    assert "UW_FALLBACK_MODEL" in capsys.readouterr().err


def test_trace_file_header_names_the_fallback_models_that_answered(tmp_path: Path) -> None:
    scenario, case = _case("clean_approve")
    case = case.model_copy(update={"fallback_models": ["fb-model"]})

    text = write_trace_file(
        tmp_path, scenario, case, _spans(case.case_id), outcome="APPROVE"
    ).read_text()

    assert "fallback: fb-model" in text.split("Trace for case")[0]


def test_trace_file_without_fallback_has_no_fallback_header(tmp_path: Path) -> None:
    scenario, case = _case("clean_approve")

    text = write_trace_file(
        tmp_path, scenario, case, _spans(case.case_id), outcome="APPROVE"
    ).read_text()

    assert "fallback:" not in text.split("Trace for case")[0]
