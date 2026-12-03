"""Scenario fixtures: count, coverage of edge cases, and contract-compatibility."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from mock_vendors.scenarios import DEFAULT_DATA_DIR, Scenario, ScenarioDataError, load_scenarios
from underwriting.models import RawApplication
from underwriting.models.enrichment import EnrichedProfile
from underwriting.models.intake import NormalizedApplication, PriorClaim
from underwriting.models.risk import RiskTier
from underwriting.scorecard import load_scorecard

REQUIRED_SCENARIOS = {
    "clean_approve",
    "high_wind_coastal",
    "wildfire_zone",
    "flood_zone_ae",
    "old_roof",
    "multiple_prior_claims",
    "undisclosed_claim",
    "address_mismatch",
    "missing_required_fields",
    "coverage_exceeds_replacement_cost",
    "vacant_secondary_home",
    "ppc_10",
    "provider_timeout",
    "malformed_provider_response",
    "borderline_score",
}
VENDOR_SECTIONS = {"clue", "property", "flood", "wildfire", "ppc", "wind_hail", "insurance_score"}


@pytest.fixture(scope="module")
def scenarios() -> dict[str, Scenario]:
    return load_scenarios()


def test_at_least_fourteen_scenarios_with_all_named_edge_cases(
    scenarios: dict[str, Scenario],
) -> None:
    assert len(scenarios) >= 14
    assert set(scenarios) >= REQUIRED_SCENARIOS


def test_application_ids_are_unique_and_match_the_raw_application(
    scenarios: dict[str, Scenario],
) -> None:
    ids = [s.application_id for s in scenarios.values()]
    assert len(ids) == len(set(ids))
    for s in scenarios.values():
        raw = RawApplication.model_validate(s.application)
        assert raw.application_id == s.application_id


def test_outcomes_cover_approve_deny_and_refer(scenarios: dict[str, Scenario]) -> None:
    outcomes = {s.expected_outcome for s in scenarios.values()}
    assert {"APPROVE", "DENY", "REFER_HUMAN"} <= outcomes


def test_every_scenario_has_a_description_and_known_outcome(
    scenarios: dict[str, Scenario],
) -> None:
    for s in scenarios.values():
        assert s.description
        assert s.expected_outcome in {"APPROVE", "DENY", "REFER_HUMAN", "ESCALATED"}


def test_vendor_sections_are_complete_unless_the_scenario_breaks_them(
    scenarios: dict[str, Scenario],
) -> None:
    for s in scenarios.values():
        broken = set(s.faults)
        assert VENDOR_SECTIONS - broken <= set(s.vendors), s.key


def test_failure_scenarios_declare_faults(scenarios: dict[str, Scenario]) -> None:
    assert scenarios["provider_timeout"].faults["ppc"]["type"] == "latency"
    assert scenarios["malformed_provider_response"].faults["property"]["type"] == "malformed"


def test_signal_scenarios_carry_the_data_that_defines_them(
    scenarios: dict[str, Scenario],
) -> None:
    assert scenarios["flood_zone_ae"].vendors["flood"]["zone"] == "AE"
    assert scenarios["wildfire_zone"].vendors["wildfire"]["score"] >= 80
    assert scenarios["ppc_10"].vendors["ppc"]["ppc_class"] == 10
    assert len(scenarios["multiple_prior_claims"].vendors["clue"]["claims"]) >= 3
    assert scenarios["old_roof"].vendors["property"]["roof_age_years"] >= 20
    assert scenarios["clean_approve"].vendors["clue"]["claims"] == []


def _clean() -> dict[str, object]:
    return json.loads((DEFAULT_DATA_DIR / "clean_approve.json").read_text())


def test_missing_data_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(ScenarioDataError, match="not found"):
        load_scenarios(tmp_path / "nope")


def test_empty_data_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(ScenarioDataError, match="no scenario"):
        load_scenarios(tmp_path)


def test_duplicate_key_raises(tmp_path: Path) -> None:
    for name in ("a.json", "b.json"):
        data = _clean()
        data["application_id"] = f"APP-{name}"
        (tmp_path / name).write_text(json.dumps(data))
    with pytest.raises(ScenarioDataError, match="duplicate key"):
        load_scenarios(tmp_path)


def test_duplicate_application_id_raises(tmp_path: Path) -> None:
    for name in ("a.json", "b.json"):
        data = _clean()
        data["key"] = name
        (tmp_path / name).write_text(json.dumps(data))
    with pytest.raises(ScenarioDataError, match="duplicate application_id"):
        load_scenarios(tmp_path)


@pytest.mark.parametrize("section", sorted(VENDOR_SECTIONS))
def test_scenario_missing_a_vendor_section_is_rejected(section: str) -> None:
    data = _clean()
    del data["vendors"][section]  # type: ignore[attr-defined]
    with pytest.raises(ValidationError, match=section):
        Scenario.model_validate(data)


def test_clue_section_must_have_a_claims_list() -> None:
    data = _clean()
    data["vendors"]["clue"] = {}  # type: ignore[index]
    with pytest.raises(ValidationError, match="claims"):
        Scenario.model_validate(data)


def test_severe_multi_hazard_is_a_genuine_deny_by_the_scorecard(
    scenarios: dict[str, Scenario],
) -> None:
    """A deny the model can reach on the merits: SEVERE tier, no hard stop, nothing undisclosed."""
    scenario = scenarios["severe_multi_hazard"]
    assert scenario.expected_outcome == "DENY"
    app = NormalizedApplication.model_validate(
        {"application_id": scenario.application_id, **scenario.application["structured"]}
    )
    v = scenario.vendors
    profile = EnrichedProfile(
        flood_zone=v["flood"]["zone"],
        wildfire_score=v["wildfire"]["score"],
        ppc_class=v["ppc"]["ppc_class"],
        vendor_roof_age_years=v["property"]["roof_age_years"],
        insurance_score_band=v["insurance_score"]["band"],
        wind_hail_score=v["wind_hail"]["score"],
        wind_hail_coastal=v["wind_hail"]["coastal"],
        vendor_claims=[PriorClaim.model_validate(c) for c in v["clue"]["claims"]],
    )

    result = load_scorecard().score(app, profile)

    assert load_scorecard().tier_for(result.base_score) is RiskTier.SEVERE
    assert result.triggers == []  # a hard stop or undisclosed claim would refer, not deny


def test_ppc_10_is_a_referral_not_a_deny_or_approve(scenarios: dict[str, Scenario]) -> None:
    """No fire protection is a hard stop: a human decides (conditions, E&S, FAIR plan)."""
    assert scenarios["ppc_10"].expected_outcome == "REFER_HUMAN"
