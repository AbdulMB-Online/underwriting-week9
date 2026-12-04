"""What each role is shown. The applicant's view is a separate model so internals cannot leak."""

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel

from underwriting.models import CaseState, CaseStatus, DecisionOutcome


class ApplicantStatus(StrEnum):
    APPROVED = "approved"
    DENIED = "denied"
    UNDER_REVIEW = "under_review"


_MESSAGES = {
    ApplicantStatus.APPROVED: "Your application has been approved.",
    ApplicantStatus.DENIED: "We are unable to offer coverage for this application.",
    ApplicantStatus.UNDER_REVIEW: "Your application is under review by an underwriter.",
}
_DENIAL_REASON = (
    "Based on the information provided, the application does not meet our underwriting "
    "guidelines at this time."
)


class ApplicantCaseView(BaseModel):
    """Status only: no score, factors, trace, escalation reason or model names."""

    case_id: UUID
    application_id: str
    status: ApplicantStatus
    message: str
    reason: str | None
    submitted_at: datetime


def _applicant_status(case: CaseState) -> ApplicantStatus:
    # Referred, escalated and still-running cases all read the same: a human has it.
    if case.status is CaseStatus.DECIDED and case.decision is not None:
        if case.decision.outcome is DecisionOutcome.APPROVE:
            return ApplicantStatus.APPROVED
        if case.decision.outcome is DecisionOutcome.DENY:
            return ApplicantStatus.DENIED
    return ApplicantStatus.UNDER_REVIEW


def to_applicant_view(case: CaseState) -> ApplicantCaseView:
    status = _applicant_status(case)
    return ApplicantCaseView(
        case_id=case.case_id,
        application_id=case.application_id,
        status=status,
        message=_MESSAGES[status],
        reason=_DENIAL_REASON if status is ApplicantStatus.DENIED else None,
        submitted_at=case.created_at,
    )


def needs_review(case: CaseState) -> bool:
    """A human must act: the pipeline failed or recommended referral."""
    if case.status is CaseStatus.ESCALATED:
        return True
    return case.decision is not None and case.decision.outcome is DecisionOutcome.REFER_HUMAN


class CaseSummary(BaseModel):
    """One row of the underwriter's case list."""

    case_id: UUID
    application_id: str
    status: CaseStatus
    outcome: DecisionOutcome | None
    needs_review: bool
    risk_score: int | None
    risk_tier: str | None
    submitted_by: str | None
    created_at: datetime
    used_fallback: bool


def summarize(case: CaseState) -> CaseSummary:
    return CaseSummary(
        case_id=case.case_id,
        application_id=case.application_id,
        status=case.status,
        outcome=None if case.decision is None else case.decision.outcome,
        needs_review=needs_review(case),
        risk_score=None if case.risk is None else case.risk.score,
        risk_tier=None if case.risk is None else case.risk.tier.value,
        submitted_by=case.submitted_by,
        created_at=case.created_at,
        used_fallback=bool(case.fallback_models),
    )


def matches_filter(case: CaseState, value: str) -> bool:
    """`value` is a case status or a decision outcome."""
    if case.status.value == value:
        return True
    return case.decision is not None and case.decision.outcome.value == value


FILTER_VALUES = frozenset({*(s.value for s in CaseStatus), *(o.value for o in DecisionOutcome)})
