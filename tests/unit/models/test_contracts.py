from uuid import uuid4

import pytest
from pydantic import ValidationError

from underwriting.models import (
    CaseState,
    CaseStatus,
    Decision,
    DecisionOutcome,
    RawApplication,
    RiskAssessment,
)
from underwriting.models.enrichment import EnrichedProfile
from underwriting.models.intake import (
    Address,
    Applicant,
    CoverageRequest,
    IntakeResult,
    NormalizedApplication,
    PropertyDetails,
)


def _raw(application_id: str = "APP-1") -> RawApplication:
    return RawApplication(application_id=application_id, structured={"name": "Ada"}, notes="n")


def _case(**overrides: object) -> CaseState:
    data: dict[str, object] = {"application_id": "APP-1", "raw_application": _raw()}
    data.update(overrides)
    return CaseState.model_validate(data)


def _full(**overrides: object) -> dict[str, object]:
    """Sections a fully processed case carries."""
    app = NormalizedApplication(
        application_id="APP-1",
        applicant=Applicant(full_name="Ada"),
        property=PropertyDetails(
            address=Address(street="1 Main St", city="Austin", state="TX", zip_code="78701")
        ),
        coverage=CoverageRequest(dwelling_limit=400_000, deductible=2_500),
    )
    sections: dict[str, object] = {
        "intake": IntakeResult(application=app, completeness=1.0),
        "enrichment": EnrichedProfile(),
        "risk": RiskAssessment.model_validate(
            {"score": 500, "tier": "MODERATE", "scorecard_version": "1"}
        ),
    }
    sections.update(overrides)
    return sections


def _decision(outcome: str = "APPROVE") -> Decision:
    return Decision.model_validate({"outcome": outcome, "rationale": "ok"})


# --- Decision -------------------------------------------------------------------------


@pytest.mark.parametrize("outcome", ["APPROVE", "DENY", "REFER_HUMAN"])
def test_decision_accepts_the_three_outcomes(outcome: str) -> None:
    assert _decision(outcome).outcome is DecisionOutcome(outcome)


@pytest.mark.parametrize("bad", ["ESCALATED", "approve", "MAYBE", "", "REFER", None, 1])
def test_decision_rejects_any_value_outside_the_three_outcomes(bad: object) -> None:
    with pytest.raises(ValidationError):
        Decision.model_validate({"outcome": bad, "rationale": "x"})


def test_decision_outcomes_are_exactly_three() -> None:
    assert {o.value for o in DecisionOutcome} == {"APPROVE", "DENY", "REFER_HUMAN"}


# --- CaseState ------------------------------------------------------------------------


def test_case_defaults() -> None:
    case = _case()
    assert case.status is CaseStatus.RECEIVED
    assert case.version == 1
    assert case.is_current is True
    assert case.supersedes_case_id is None and case.superseded_by_case_id is None
    assert case.intake is None and case.enrichment is None
    assert case.risk is None and case.decision is None
    assert case.escalation_reason is None


def test_case_status_values() -> None:
    assert {s.value for s in CaseStatus} == {
        "RECEIVED",
        "INTAKE_DONE",
        "ENRICHED",
        "SCORED",
        "DECIDED",
        "ESCALATED",
    }


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_escalation_reason_required_when_escalated(reason: str | None) -> None:
    with pytest.raises(ValidationError, match="escalation_reason is required"):
        _case(status=CaseStatus.ESCALATED, escalation_reason=reason)


def test_escalated_case_with_reason_is_valid() -> None:
    case = _case(status=CaseStatus.ESCALATED, escalation_reason="risk scoring timed out 3x")
    assert case.escalation_reason == "risk scoring timed out 3x"


def test_escalation_reason_rejected_when_not_escalated() -> None:
    with pytest.raises(ValidationError, match="only be set when status is ESCALATED"):
        _case(status=CaseStatus.SCORED, escalation_reason="oops")


def test_escalated_case_cannot_carry_a_decision() -> None:
    with pytest.raises(ValidationError, match="must not carry a decision"):
        _case(status=CaseStatus.ESCALATED, escalation_reason="x", decision=_decision())


def test_decided_case_requires_a_decision() -> None:
    with pytest.raises(ValidationError, match="must have a decision"):
        _case(status=CaseStatus.DECIDED, **_full())
    decided = _case(status=CaseStatus.DECIDED, decision=_decision("REFER_HUMAN"), **_full())
    assert decided.decision


def test_raw_application_must_match_application_id() -> None:
    with pytest.raises(ValidationError, match="must match application_id"):
        _case(raw_application=_raw("APP-2"))


def test_supersession_rules() -> None:
    old = uuid4()
    new_case = _case(supersedes_case_id=old)
    assert new_case.supersedes_case_id == old
    with pytest.raises(ValidationError, match="supersede itself"):
        _case(case_id=old, supersedes_case_id=old)
    with pytest.raises(ValidationError, match="superseded case cannot be current"):
        _case(superseded_by_case_id=uuid4(), is_current=True)
    assert _case(superseded_by_case_id=uuid4(), is_current=False).is_current is False


def test_case_version_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        _case(version=0)


def test_case_round_trips_through_json() -> None:
    app = NormalizedApplication(
        application_id="APP-1",
        applicant=Applicant(full_name="Ada Lovelace"),
        property=PropertyDetails(
            address=Address(street="1 Main St", city="Austin", state="TX", zip_code="78701")
        ),
        coverage=CoverageRequest(dwelling_limit=400_000, deductible=2_500),
    )
    case = _case(
        status=CaseStatus.INTAKE_DONE,
        intake=IntakeResult(application=app, completeness=0.9),
        enrichment=EnrichedProfile(flood_zone="X"),
    )
    assert CaseState.model_validate_json(case.model_dump_json()) == case


# --- Section contracts ------------------------------------------------------------------


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Decision.model_validate({"outcome": "APPROVE", "rationale": "x", "surprise": 1})


@pytest.mark.parametrize("score", [-1, 1001])
def test_risk_score_bounded(score: int) -> None:
    with pytest.raises(ValidationError):
        RiskAssessment.model_validate({"score": score, "tier": "LOW", "scorecard_version": "1"})


def test_risk_assessment_valid() -> None:
    risk = RiskAssessment.model_validate(
        {"score": 640, "tier": "MODERATE", "scorecard_version": "1"}
    )
    assert risk.score == 640


def test_coverage_requires_positive_limit() -> None:
    with pytest.raises(ValidationError):
        CoverageRequest(dwelling_limit=0, deductible=1000)


@pytest.mark.parametrize(
    ("status", "missing"),
    [
        (CaseStatus.INTAKE_DONE, "intake"),
        (CaseStatus.ENRICHED, "enrichment"),
        (CaseStatus.SCORED, "risk"),
        (CaseStatus.DECIDED, "risk"),
    ],
)
def test_status_requires_the_upstream_sections_it_implies(status: CaseStatus, missing: str) -> None:
    sections = _full()
    sections.pop(missing)
    extra: dict[str, object] = {"decision": _decision()} if status is CaseStatus.DECIDED else {}
    with pytest.raises(ValidationError, match=missing):
        _case(status=status, **sections, **extra)


@pytest.mark.parametrize("status", [CaseStatus.RECEIVED, CaseStatus.SCORED])
def test_only_a_decided_case_may_carry_a_decision(status: CaseStatus) -> None:
    with pytest.raises(ValidationError, match="only a DECIDED case"):
        _case(status=status, decision=_decision(), **_full())


def test_scored_case_with_all_upstream_sections_is_valid() -> None:
    assert _case(status=CaseStatus.SCORED, **_full()).risk is not None


def test_non_current_case_must_name_its_successor() -> None:
    with pytest.raises(ValidationError, match="must name superseded_by_case_id"):
        _case(is_current=False)


def test_predecessor_and_successor_cannot_be_the_same_case() -> None:
    other = uuid4()
    with pytest.raises(ValidationError, match="same case"):
        _case(supersedes_case_id=other, superseded_by_case_id=other, is_current=False)


# --- submitted_by (SAN-62) --------------------------------------------------------------


def test_a_case_records_who_submitted_it_and_defaults_to_nobody() -> None:
    assert _case().submitted_by is None
    owned = _case(submitted_by="applicant")

    assert owned.submitted_by == "applicant"
    assert CaseState.model_validate(owned.model_dump(mode="json")) == owned
