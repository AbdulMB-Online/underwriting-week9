"""Unit tests for `risk_scoring_agent`: isolated (FakeLLM + real scorecard.yaml only).

Scorecard v1.0.0 (higher score = higher risk): factor points are summed, tiers are
LOW <200, MODERATE <400, HIGH <600, SEVERE >=600. The LLM only explains factors and may
propose an adjustment of at most +/-50 points, which is always flagged for human review.
"""

from typing import Any

import pytest

from underwriting.agents.risk import risk_scoring_agent
from underwriting.llm import FakeLLM, LLMSchemaError
from underwriting.models.enrichment import EnrichedProfile
from underwriting.models.intake import NormalizedApplication
from underwriting.models.risk import RiskTier
from underwriting.scorecard import Scorecard, load_scorecard

# Hardcoded known input: 1975 build, 14-year roof, coastal-ish wind/hail, fair insurance score,
# and one vendor claim the applicant never disclosed.
APP = NormalizedApplication.model_validate(
    {
        "application_id": "APP-RISK-001",
        "applicant": {"full_name": "Jordan Rivera"},
        "property": {
            "address": {
                "street": "412 Maple Ridge Dr",
                "city": "Columbus",
                "state": "OH",
                "zip_code": "43215",
            },
            "year_built": 1975,
            "square_feet": 2100,
            "roof_age_years": 14,
        },
        "coverage": {"dwelling_limit": 380000, "deductible": 1000},
        "self_disclosed_claims": [],
    }
)

PROFILE = EnrichedProfile.model_validate(
    {
        "flood_zone": "X",
        "wildfire_score": 30,
        "ppc_class": 6,
        "replacement_cost": 395000,
        "vendor_roof_age_years": 14,
        "insurance_score_band": "FAIR",
        "wind_hail_score": 65,
        "wind_hail_coastal": False,
        "vendor_claims": [{"year": 2023, "peril": "WATER", "amount": 31000}],
    }
)

# Deterministic points for APP + PROFILE under scorecard v1.0.0; they sum to 510 (HIGH).
EXPECTED_POINTS = {
    "year_built": 70,  # 1960-1979
    "roof_age": 40,  # 11-15 years
    "flood_zone": 0,  # X
    "wildfire": 40,  # 25-49
    "ppc_class": 30,  # 5-6
    "wind_hail": 80,  # 60-79, not coastal
    "insurance_score": 70,  # FAIR
    "prior_claims": 100,  # 60 per claim + 40 when the claim is over $25,000
    "undisclosed_claims": 80,  # vendor claim absent from the application
    "occupancy": 0,  # owner occupied
    "data_gaps": 0,
}


def _explanations(**overrides: str) -> list[dict[str, str]]:
    base = {name: f"LLM note on {name}" for name in EXPECTED_POINTS}
    base.update(overrides)
    return [{"factor": k, "explanation": v} for k, v in base.items()]


def _llm_output(adjustment: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    return {
        "factors": kw.pop("factors", _explanations()),
        "summary": kw.pop("summary", "Older home with an undisclosed water claim."),
        "adjustment": adjustment,
    }


def _llm(adjustment: dict[str, Any] | None = None, **kw: Any) -> FakeLLM:
    return FakeLLM([_llm_output(adjustment, **kw)])


def _profile(**changes: Any) -> EnrichedProfile:
    return EnrichedProfile.model_validate({**PROFILE.model_dump(), **changes})


def _app_property(**changes: Any) -> NormalizedApplication:
    return APP.model_copy(update={"property": APP.property.model_copy(update=changes)})


async def test_known_input_scores_510_high_with_factor_explanations() -> None:
    llm = _llm()

    result = await risk_scoring_agent(APP, PROFILE, llm)

    assert result.score == 510
    assert result.tier is RiskTier.HIGH
    assert result.scorecard_version == "1.0.0"
    assert {f.factor: f.points for f in result.factors} == EXPECTED_POINTS
    assert all(f.explanation == f"LLM note on {f.factor}" for f in result.factors)
    assert result.explanation == "Older home with an undisclosed water claim."
    assert result.adjustment is None
    assert [t.code for t in result.referral_triggers] == ["UNDISCLOSED_CLAIM"]
    assert not any(t.hard_stop for t in result.referral_triggers)


async def test_makes_exactly_one_structured_llm_call_that_sees_the_scored_factors() -> None:
    llm = _llm()

    await risk_scoring_agent(APP, PROFILE, llm)

    assert len(llm.calls) == 1
    assert llm.calls[0].kind == "structured"
    assert "undisclosed_claims" in llm.calls[0].prompt and "510" in llm.calls[0].prompt


async def test_factor_the_llm_does_not_explain_gets_a_deterministic_explanation() -> None:
    factors = [f for f in _explanations() if f["factor"] != "roof_age"]

    result = await risk_scoring_agent(APP, PROFILE, _llm(factors=factors))

    roof = next(f for f in result.factors if f.factor == "roof_age")
    assert roof.points == 40 and roof.explanation  # fallback text, never empty


async def test_llm_cannot_change_points_or_invent_factors() -> None:
    factors = _explanations() + [{"factor": "vibes", "explanation": "seems fine"}]

    result = await risk_scoring_agent(APP, PROFILE, _llm(factors=factors))

    assert "vibes" not in {f.factor for f in result.factors}
    assert result.score == 510


async def test_adjustment_within_bound_is_applied_and_flagged_for_review() -> None:
    adj = {"points": 30, "reason": "Claim was a recent, severe loss."}

    result = await risk_scoring_agent(APP, PROFILE, _llm(adj))

    assert result.score == 540
    assert result.adjustment is not None and result.adjustment.points == 30
    flagged = [t for t in result.referral_triggers if t.code == "LLM_ADJUSTMENT"]
    assert len(flagged) == 1 and not flagged[0].hard_stop


@pytest.mark.parametrize(("proposed", "applied", "score"), [(200, 50, 560), (-200, -50, 460)])
async def test_adjustment_is_clamped_to_the_scorecard_bound(
    proposed: int, applied: int, score: int
) -> None:
    result = await risk_scoring_agent(APP, PROFILE, _llm({"points": proposed, "reason": "x"}))

    assert result.adjustment is not None and result.adjustment.points == applied
    assert result.score == score


async def test_adjustment_can_cross_a_tier_boundary_and_stays_flagged() -> None:
    near = _profile(insurance_score_band="GOOD")  # 20 instead of 70 -> 460; +50 stays HIGH
    result = await risk_scoring_agent(APP, near, _llm({"points": 50, "reason": "x"}))
    assert (result.score, result.tier) == (510, RiskTier.HIGH)

    edge = _profile(ppc_class=7)  # 70 instead of 30 -> 550; +50 reaches 600
    result = await risk_scoring_agent(APP, edge, _llm({"points": 50, "reason": "x"}))
    assert (result.score, result.tier) == (600, RiskTier.SEVERE)
    assert any(t.code == "LLM_ADJUSTMENT" for t in result.referral_triggers)


async def test_score_is_clamped_to_0_1000() -> None:
    worst = _profile(
        flood_zone="VE",
        wildfire_score=95,
        ppc_class=10,
        wind_hail_score=95,
        wind_hail_coastal=True,
        insurance_score_band="POOR",
        vendor_roof_age_years=30,
        vendor_claims=[{"year": y, "peril": "WIND", "amount": 40000} for y in range(2018, 2024)],
    )
    app = _app_property(year_built=1930, roof_age_years=30)

    result = await risk_scoring_agent(app, worst, _llm({"points": 50, "reason": "x"}))

    assert result.score == 1000
    assert result.tier is RiskTier.SEVERE


async def test_vendor_roof_age_wins_when_it_is_older_than_the_application() -> None:
    result = await risk_scoring_agent(
        _app_property(roof_age_years=3), _profile(vendor_roof_age_years=22), _llm()
    )

    assert next(f for f in result.factors if f.factor == "roof_age").points == 160


async def test_disclosed_claim_is_not_reported_as_undisclosed() -> None:
    app = NormalizedApplication.model_validate(
        {
            **APP.model_dump(),
            "self_disclosed_claims": [{"year": 2023, "peril": "water", "amount": 31000}],
        }
    )

    result = await risk_scoring_agent(app, PROFILE, _llm())

    points = {f.factor: f.points for f in result.factors}
    assert points["undisclosed_claims"] == 0 and points["prior_claims"] == 100
    assert result.score == 430
    assert result.referral_triggers == []


async def test_missing_vendor_data_adds_unknown_penalty_and_names_the_gaps() -> None:
    sparse = _profile(flood_zone=None, ppc_class=None, data_gaps=["flood_zone", "ppc_class"])

    result = await risk_scoring_agent(APP, sparse, _llm())

    points = {f.factor: f.points for f in result.factors}
    assert points["flood_zone"] == 0 and points["ppc_class"] == 0
    assert points["data_gaps"] == 60  # 30 per gap
    assert result.score == 510 - 30 + 60


async def test_vacant_home_is_a_hard_stop_trigger() -> None:
    from underwriting.models.intake import Occupancy

    result = await risk_scoring_agent(_app_property(occupancy=Occupancy.VACANT), PROFILE, _llm())

    stops = [t for t in result.referral_triggers if t.hard_stop]
    assert [t.code for t in stops] == ["VACANT_OCCUPANCY"]
    assert next(f for f in result.factors if f.factor == "occupancy").points == 200


async def test_coverage_above_replacement_cost_is_flagged() -> None:
    app = APP.model_copy(
        update={"coverage": APP.coverage.model_copy(update={"dwelling_limit": 500000})}
    )

    result = await risk_scoring_agent(app, PROFILE, _llm())

    codes = [t.code for t in result.referral_triggers]
    assert "COVERAGE_EXCEEDS_REPLACEMENT_COST" in codes
    assert result.score == 510  # a flag, not a scored factor


async def test_flood_velocity_zone_is_a_hard_stop() -> None:
    result = await risk_scoring_agent(APP, _profile(flood_zone="VE"), _llm())

    assert next(f for f in result.factors if f.factor == "flood_zone").points == 250
    assert "FLOOD_VELOCITY_ZONE" in [t.code for t in result.referral_triggers if t.hard_stop]


async def test_llm_schema_error_propagates() -> None:
    llm = FakeLLM([{"factors": "not-a-list", "summary": "x"}])

    with pytest.raises(LLMSchemaError):
        await risk_scoring_agent(APP, PROFILE, llm)


async def test_same_input_gives_same_score_regardless_of_llm_wording() -> None:
    a = await risk_scoring_agent(APP, PROFILE, _llm(summary="one"))
    b = await risk_scoring_agent(
        APP, PROFILE, _llm(summary="two", factors=_explanations(roof_age="z"))
    )

    assert (a.score, a.tier) == (b.score, b.tier)


def test_scorecard_loads_with_version_and_bounds() -> None:
    card = load_scorecard()

    assert isinstance(card, Scorecard)
    assert card.version == "1.0.0"
    assert card.max_adjustment == 50
    assert card.tier_for(199) is RiskTier.LOW
    assert card.tier_for(200) is RiskTier.MODERATE
    assert card.tier_for(399) is RiskTier.MODERATE
    assert card.tier_for(400) is RiskTier.HIGH
    assert card.tier_for(599) is RiskTier.HIGH
    assert card.tier_for(600) is RiskTier.SEVERE
