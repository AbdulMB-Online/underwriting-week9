"""Unit tests for `recommendation_agent`: isolated (FakeLLM only, no scorecard, no other agents).

The LLM drafts the decision, rationale and conditions. A deterministic guardrail may override an
unsafe APPROVE to REFER_HUMAN: when the risk score is at or above the approval cutoff (400, the
bottom of the HIGH tier), when any referral trigger is a hard stop, or when intake has a BLOCKING
issue. The guardrail never overrides DENY or REFER_HUMAN, and never turns anything into APPROVE.
"""

from typing import Any

import pytest

from underwriting.agents.recommendation import recommendation_agent
from underwriting.llm import FakeLLM, LLMSchemaError
from underwriting.models.decision import DecisionOutcome
from underwriting.models.enrichment import EnrichedProfile
from underwriting.models.intake import IntakeResult, NormalizedApplication
from underwriting.models.risk import ReferralTrigger, RiskAssessment, RiskTier

APP = NormalizedApplication.model_validate(
    {
        "application_id": "APP-REC-001",
        "applicant": {"full_name": "Jordan Rivera"},
        "property": {
            "address": {
                "street": "412 Maple Ridge Dr",
                "city": "Columbus",
                "state": "OH",
                "zip_code": "43215",
            },
            "year_built": 2008,
            "square_feet": 2100,
            "roof_age_years": 6,
        },
        "coverage": {"dwelling_limit": 380000, "deductible": 1000},
    }
)

# Hardcoded known input: a clean, low-risk case (score 120, LOW) with one minor data gap.
INTAKE = IntakeResult(application=APP, completeness=1.0, issues=[])
PROFILE = EnrichedProfile(flood_zone="X", data_gaps=["wildfire_score"])
RISK = RiskAssessment(score=120, tier=RiskTier.LOW, scorecard_version="1.0.0")


def _draft(outcome: str = "APPROVE", **kw: Any) -> dict[str, Any]:
    return {
        "outcome": outcome,
        "rationale": kw.pop("rationale", "Low risk, complete application, no hard stops."),
        "reasons": kw.pop("reasons", ["Score 120 is in the LOW tier"]),
        "conditions": kw.pop("conditions", []),
        "adverse_action_codes": kw.pop("adverse_action_codes", []),
    }


def _risk(score: int, tier: RiskTier, hard_stop: bool = False) -> RiskAssessment:
    triggers = [ReferralTrigger(code="FLOOD_ZONE_V", description="Zone V", hard_stop=True)]
    return RiskAssessment(
        score=score,
        tier=tier,
        referral_triggers=triggers if hard_stop else [],
        scorecard_version="1.0.0",
    )


def _intake(severity: str) -> IntakeResult:
    return IntakeResult.model_validate(
        {
            "application": APP.model_dump(),
            "completeness": 0.8,
            "issues": [{"field": "roof_age_years", "severity": severity, "message": "unclear"}],
        }
    )


async def test_known_input_returns_valid_approve_with_rationale() -> None:
    llm = FakeLLM([_draft("APPROVE", conditions=["Roof inspection within 60 days"])])

    decision = await recommendation_agent(INTAKE, PROFILE, RISK, llm)

    assert decision.outcome is DecisionOutcome.APPROVE
    assert decision.rationale == "Low risk, complete application, no hard stops."
    assert decision.reasons == ["Score 120 is in the LOW tier"]
    assert decision.conditions == ["Roof inspection within 60 days"]
    assert decision.guardrail_override is False


async def test_makes_exactly_one_structured_llm_call_that_sees_the_case() -> None:
    llm = FakeLLM([_draft()])

    await recommendation_agent(INTAKE, PROFILE, RISK, llm)

    assert len(llm.calls) == 1
    assert llm.calls[0].kind == "structured"
    prompt = llm.calls[0].prompt
    assert "APP-REC-001" in prompt and "120" in prompt and "wildfire_score" in prompt


@pytest.mark.parametrize("outcome", ["DENY", "REFER_HUMAN"])
async def test_non_approve_outcomes_pass_through_untouched(outcome: str) -> None:
    llm = FakeLLM([_draft(outcome, adverse_action_codes=["AA-01"])])

    decision = await recommendation_agent(INTAKE, PROFILE, RISK, llm)

    assert decision.outcome is DecisionOutcome(outcome)
    assert decision.adverse_action_codes == ["AA-01"]
    assert decision.guardrail_override is False


async def test_guardrail_overrides_approve_above_cutoff_to_refer_human() -> None:
    llm = FakeLLM([_draft("APPROVE")])

    decision = await recommendation_agent(INTAKE, PROFILE, _risk(510, RiskTier.HIGH), llm)

    assert decision.outcome is DecisionOutcome.REFER_HUMAN
    assert decision.guardrail_override is True
    assert "guardrail" in decision.rationale.lower()
    assert "510" in decision.rationale
    # the model's own text is kept for the reviewer, not discarded
    assert "Low risk, complete application, no hard stops." in decision.rationale


@pytest.mark.parametrize(
    ("score", "tier", "overridden"),
    [(399, RiskTier.MODERATE, False), (400, RiskTier.HIGH, True)],
)
async def test_cutoff_boundary_is_400_inclusive(
    score: int, tier: RiskTier, overridden: bool
) -> None:
    llm = FakeLLM([_draft("APPROVE")])

    decision = await recommendation_agent(INTAKE, PROFILE, _risk(score, tier), llm)

    assert decision.guardrail_override is overridden
    expected = DecisionOutcome.REFER_HUMAN if overridden else DecisionOutcome.APPROVE
    assert decision.outcome is expected


async def test_guardrail_overrides_approve_when_a_hard_stop_is_unresolved() -> None:
    llm = FakeLLM([_draft("APPROVE")])

    decision = await recommendation_agent(
        INTAKE, PROFILE, _risk(150, RiskTier.LOW, hard_stop=True), llm
    )

    assert decision.outcome is DecisionOutcome.REFER_HUMAN
    assert decision.guardrail_override is True
    assert "FLOOD_ZONE_V" in decision.rationale


async def test_guardrail_overrides_approve_when_intake_has_a_blocking_issue() -> None:
    llm = FakeLLM([_draft("APPROVE")])

    decision = await recommendation_agent(_intake("BLOCKING"), PROFILE, RISK, llm)

    assert decision.outcome is DecisionOutcome.REFER_HUMAN
    assert decision.guardrail_override is True
    assert "roof_age_years" in decision.rationale


async def test_warning_level_intake_issue_does_not_trigger_the_guardrail() -> None:
    llm = FakeLLM([_draft("APPROVE")])

    decision = await recommendation_agent(_intake("WARNING"), PROFILE, RISK, llm)

    assert decision.outcome is DecisionOutcome.APPROVE
    assert decision.guardrail_override is False


async def test_guardrail_never_changes_a_deny_even_with_hard_stop_and_high_score() -> None:
    llm = FakeLLM([_draft("DENY", adverse_action_codes=["AA-07"])])

    decision = await recommendation_agent(
        INTAKE, PROFILE, _risk(700, RiskTier.SEVERE, hard_stop=True), llm
    )

    assert decision.outcome is DecisionOutcome.DENY
    assert decision.guardrail_override is False


@pytest.mark.parametrize("bad_outcome", ["ESCALATED", "MAYBE", "approve"])
async def test_outcome_outside_the_three_allowed_values_is_rejected(bad_outcome: str) -> None:
    llm = FakeLLM([_draft(bad_outcome)])

    with pytest.raises(LLMSchemaError):
        await recommendation_agent(INTAKE, PROFILE, RISK, llm)


async def test_blank_rationale_is_rejected() -> None:
    llm = FakeLLM([_draft(rationale="   ")])

    with pytest.raises(LLMSchemaError):
        await recommendation_agent(INTAKE, PROFILE, RISK, llm)
