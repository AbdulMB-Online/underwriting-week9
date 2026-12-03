"""The live runner keeps going when one scenario fails, and still writes every trace file."""

from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from mock_vendors.scenarios import load_scenarios
from tests.pipeline_data import ENRICHMENT_OUT, INTAKE_OUT, RECOMMENDATION_OUT, RISK_OUT
from underwriting.config import Settings
from underwriting.llm import FakeLLM, LLMTimeoutError
from underwriting.run_cases import resolve_scenarios, run_scenarios

pytestmark = pytest.mark.integration


async def test_one_failing_scenario_does_not_stop_the_others(
    test_db_url: str, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    # first scenario's intake call times out; the second runs to a decision
    llm = FakeLLM(
        [
            LLMTimeoutError("foundry timed out"),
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

    assert all_match is False  # a crashed scenario is never a match
    failed = (tmp_path / "APP-CLEAN-APPROVE.txt").read_text()
    assert "actual:   ERROR" in failed and "LLMTimeoutError" in failed
    assert "intake_agent" in failed  # the partial span recorded before the crash
    assert "result:   MISMATCH" in failed
    ran = (tmp_path / "APP-UNDISCLOSED-CLAIM.txt").read_text()
    assert "recommendation_agent" in ran  # the next scenario still ran all four agents
