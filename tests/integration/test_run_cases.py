"""The live runner keeps going when one scenario fails, and still writes every trace file."""

from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from mock_vendors.scenarios import Scenario, load_scenarios
from tests.pipeline_data import ENRICHMENT_OUT, INTAKE_OUT, RECOMMENDATION_OUT, RISK_OUT
from underwriting.config import Settings
from underwriting.db.repository import CaseRepository
from underwriting.llm import FakeLLM, LLMTruncatedError
from underwriting.models import CaseStatus, RawApplication
from underwriting.pipeline import RetryPolicy
from underwriting.run_cases import InjectedFault, resolve_scenarios, run_scenarios

pytestmark = pytest.mark.integration


async def test_one_failing_scenario_does_not_stop_the_others(
    test_db_url: str, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    # first scenario's intake fails with a non-retryable error and escalates; the second is decided
    llm = FakeLLM(
        [
            LLMTruncatedError("hit max_tokens"),
            INTAKE_OUT,
            ENRICHMENT_OUT,
            RISK_OUT,
            RECOMMENDATION_OUT,
        ]
    )
    scenarios = resolve_scenarios(["clean_approve", "undisclosed_claim"], load_scenarios())

    all_match = await run_scenarios(
        scenarios, tmp_path, Settings(database_url=test_db_url), llm=llm
    )

    assert all_match is False  # an escalated scenario is not the expected outcome
    failed = (tmp_path / "APP-CLEAN-APPROVE.txt").read_text()
    assert "actual:   ESCALATED" in failed
    assert "intake_agent" in failed  # the failed attempt is traced
    assert "result:   MISMATCH" in failed
    ran = (tmp_path / "APP-UNDISCLOSED-CLAIM.txt").read_text()
    assert "recommendation_agent" in ran  # the next scenario still ran all four agents


def _scripted_scenario() -> list[Scenario]:
    """undisclosed_claim, expecting the APPROVE that the scripted model returns."""
    [scenario] = resolve_scenarios(["undisclosed_claim"], load_scenarios())
    return [scenario.model_copy(update={"expected_outcome": "APPROVE"})]


async def _no_sleep(_delay: float) -> None:
    return None


async def test_injected_risk_timeout_retries_then_escalates_and_saves_the_case(
    test_db_url: str, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT])  # risk never reaches the model
    [scenario] = resolve_scenarios(["clean_approve"], load_scenarios())

    all_match = await run_scenarios(
        [scenario],
        tmp_path,
        Settings(database_url=test_db_url),
        llm=llm,
        fault=InjectedFault("risk_scoring_agent", 3),
        retry=RetryPolicy(max_attempts=3, base_delay_s=0.5, sleep=_no_sleep),
    )

    assert all_match is True  # a handled failure is the expected outcome of this run
    trace = (tmp_path / "APP-CLEAN-APPROVE.txt").read_text()
    assert "expected: ESCALATED" in trace and "actual:   ESCALATED" in trace
    assert trace.count("risk_scoring_agent") >= 3  # the three attempts are visible
    assert "escalate_to_human" in trace
    assert "recommendation_agent" not in trace  # no recommendation was produced
    saved = await CaseRepository(session_factory).get_current_case("APP-CLEAN-APPROVE")
    assert saved is not None
    assert saved.status is CaseStatus.ESCALATED
    assert saved.escalation_reason is not None and "3 attempts" in saved.escalation_reason
    assert saved.decision is None and saved.risk is None
    assert saved.intake is not None and saved.enrichment is not None


async def test_a_decided_case_is_saved_to_the_cases_row(
    test_db_url: str, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT])
    [scenario] = resolve_scenarios(["undisclosed_claim"], load_scenarios())

    await run_scenarios([scenario], tmp_path, Settings(database_url=test_db_url), llm=llm)

    saved = await CaseRepository(session_factory).get_current_case(scenario.application_id)
    assert saved is not None
    assert saved.status is CaseStatus.DECIDED
    assert saved.decision is not None and saved.risk is not None


async def test_a_fault_that_fails_once_recovers_and_the_case_is_decided(
    test_db_url: str, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT])
    [scenario] = resolve_scenarios(["undisclosed_claim"], load_scenarios())

    await run_scenarios(
        [scenario],
        tmp_path,
        Settings(database_url=test_db_url),
        llm=llm,
        fault=InjectedFault("risk_scoring_agent", 1),
        retry=RetryPolicy(max_attempts=3, base_delay_s=0.5, sleep=_no_sleep),
    )

    saved = await CaseRepository(session_factory).get_current_case(scenario.application_id)
    assert saved is not None and saved.status is CaseStatus.DECIDED
    trace = (tmp_path / f"{scenario.application_id}.txt").read_text()
    assert "escalate_to_human" not in trace


async def test_a_failed_save_does_not_hide_the_outcome_the_graph_produced(
    test_db_url: str,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def broken_save(self: CaseRepository, case: object) -> object:
        raise RuntimeError("database went away")

    monkeypatch.setattr(CaseRepository, "save_case", broken_save)
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT])
    [scenario] = resolve_scenarios(["clean_approve"], load_scenarios())

    all_match = await run_scenarios(
        [scenario],
        tmp_path,
        Settings(database_url=test_db_url),
        llm=llm,
        fault=InjectedFault("risk_scoring_agent", 3),
        retry=RetryPolicy(max_attempts=3, base_delay_s=0.5, sleep=_no_sleep),
    )

    assert all_match is False  # a case that could not be saved is not a clean run
    trace = (tmp_path / "APP-CLEAN-APPROVE.txt").read_text()
    assert "actual:   ESCALATED" in trace  # what the pipeline really did
    assert "escalate_to_human" in trace  # and its spans are still shown
    assert "error:    save failed: RuntimeError: database went away" in trace


async def test_an_application_with_a_case_is_skipped_unless_rerun_is_asked_for(
    test_db_url: str, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT])
    [scenario] = _scripted_scenario()
    settings = Settings(database_url=test_db_url)
    repo = CaseRepository(session_factory)
    await run_scenarios([scenario], tmp_path, settings, llm=llm)
    first = await repo.get_current_case(scenario.application_id)

    again = await run_scenarios([scenario], tmp_path, settings, llm=FakeLLM([]))

    assert again is True  # skipping is not a mismatch, and the model was never called
    assert first is not None
    current = await repo.get_current_case(scenario.application_id)
    assert current is not None and current.case_id == first.case_id


async def test_rerun_creates_a_new_case_that_supersedes_the_old_one(
    test_db_url: str, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    script = [INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT]
    [scenario] = resolve_scenarios(["undisclosed_claim"], load_scenarios())
    settings = Settings(database_url=test_db_url)
    repo = CaseRepository(session_factory)
    await run_scenarios([scenario], tmp_path, settings, llm=FakeLLM(script))
    first = await repo.get_current_case(scenario.application_id)

    await run_scenarios([scenario], tmp_path, settings, llm=FakeLLM(script), rerun=True)

    assert first is not None
    new = await repo.get_current_case(scenario.application_id)
    assert new is not None and new.case_id != first.case_id
    assert new.supersedes_case_id == first.case_id
    old = await repo.get_case(first.case_id)
    assert old is not None and old.is_current is False
    assert old.superseded_by_case_id == new.case_id


async def test_a_current_case_that_never_finished_is_run_again_without_rerun(
    test_db_url: str, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    [scenario] = _scripted_scenario()
    repo = CaseRepository(session_factory)
    raw = RawApplication.model_validate(scenario.application)
    stranded = await repo.create_case(scenario.application_id, raw)  # a crashed earlier run
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT])

    ok = await run_scenarios([scenario], tmp_path, Settings(database_url=test_db_url), llm=llm)

    assert ok is True
    current = await repo.get_current_case(scenario.application_id)
    assert current is not None and current.status is CaseStatus.DECIDED
    assert current.supersedes_case_id == stranded.case_id


async def test_a_skipped_case_whose_outcome_is_not_the_expected_one_is_a_mismatch(
    test_db_url: str, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    [scenario] = resolve_scenarios(["clean_approve"], load_scenarios())
    repo = CaseRepository(session_factory)
    raw = RawApplication.model_validate(scenario.application)
    case = await repo.create_case(scenario.application_id, raw)
    await repo.save_case(
        case.model_copy(
            update={"status": CaseStatus.ESCALATED, "escalation_reason": "earlier bad run"}
        )
    )

    ok = await run_scenarios(
        [scenario], tmp_path, Settings(database_url=test_db_url), llm=FakeLLM([])
    )

    assert ok is False  # the stored ESCALATED outcome is not the expected APPROVE


async def test_primary_down_completes_the_case_on_the_fallback_and_traces_it(
    test_db_url: str, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    secondary = FakeLLM(
        [INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT], model="fb-model"
    )

    all_match = await run_scenarios(
        _scripted_scenario(),
        tmp_path,
        Settings(database_url=test_db_url),
        primary_down=True,
        secondary=secondary,
    )

    assert all_match is True
    trace = (tmp_path / "APP-UNDISCLOSED-CLAIM.txt").read_text()
    assert "actual:   APPROVE" in trace
    assert "fallback: fb-model" in trace.split("Trace for case")[0]
    assert "primary" in trace.split("Trace for case")[0]  # says the outage was simulated
    assert trace.count("model fb-model  FALLBACK") == 4  # all four agents answered on it
    assert "escalate_to_human" not in trace
    saved = await CaseRepository(session_factory).get_current_case("APP-UNDISCLOSED-CLAIM")
    assert saved is not None
    assert saved.status is CaseStatus.DECIDED
    assert saved.fallback_models == ["fb-model"]
