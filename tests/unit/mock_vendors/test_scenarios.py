"""Scenario fixtures: count, coverage of edge cases, and contract-compatibility."""

import pytest

from mock_vendors.scenarios import Scenario, load_scenarios
from underwriting.models import RawApplication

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
    assert REQUIRED_SCENARIOS <= set(scenarios)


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
