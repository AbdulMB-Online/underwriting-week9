"""CaseState: the single case record every agent reads from and the pipeline writes to."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Self
from uuid import UUID, uuid4

from pydantic import Field, model_validator

from underwriting.models.base import Contract
from underwriting.models.decision import Decision
from underwriting.models.enrichment import EnrichedProfile
from underwriting.models.intake import IntakeResult, RawApplication
from underwriting.models.risk import RiskAssessment


class CaseStatus(StrEnum):
    RECEIVED = "RECEIVED"
    INTAKE_DONE = "INTAKE_DONE"
    ENRICHED = "ENRICHED"
    SCORED = "SCORED"
    DECIDED = "DECIDED"
    ESCALATED = "ESCALATED"


# Pipeline order of the happy path; ESCALATED is outside it (partial results are allowed).
_ORDER = {
    CaseStatus.RECEIVED: 0,
    CaseStatus.INTAKE_DONE: 1,
    CaseStatus.ENRICHED: 2,
    CaseStatus.SCORED: 3,
    CaseStatus.DECIDED: 4,
    CaseStatus.ESCALATED: -1,
}
_REQUIRED_SECTIONS = [
    (CaseStatus.INTAKE_DONE, "intake"),
    (CaseStatus.ENRICHED, "enrichment"),
    (CaseStatus.SCORED, "risk"),
]


class CaseState(Contract):
    case_id: UUID = Field(default_factory=uuid4)
    application_id: str
    version: int = Field(default=1, ge=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    supersedes_case_id: UUID | None = None
    superseded_by_case_id: UUID | None = None
    is_current: bool = True

    raw_application: RawApplication
    intake: IntakeResult | None = None
    enrichment: EnrichedProfile | None = None
    risk: RiskAssessment | None = None
    decision: Decision | None = None

    status: CaseStatus = CaseStatus.RECEIVED
    escalation_reason: str | None = None
    # Fallback models that answered any LLM call of this case; empty when the primary did.
    fallback_models: list[str] = Field(default_factory=list)
    # Login name of the applicant who submitted the case; None for cases created without a login.
    submitted_by: str | None = None

    @model_validator(mode="after")
    def _check_invariants(self) -> Self:
        if self.status is CaseStatus.ESCALATED:
            if not (self.escalation_reason and self.escalation_reason.strip()):
                raise ValueError("escalation_reason is required when status is ESCALATED")
        elif self.escalation_reason is not None:
            raise ValueError("escalation_reason may only be set when status is ESCALATED")

        if self.status is CaseStatus.DECIDED and self.decision is None:
            raise ValueError("a DECIDED case must have a decision")
        if self.status is CaseStatus.ESCALATED and self.decision is not None:
            raise ValueError("an ESCALATED case must not carry a decision")
        # (ESCALATED + decision was rejected above with its own message)
        if self.decision is not None and self.status is not CaseStatus.DECIDED:
            raise ValueError("only a DECIDED case may carry a decision")

        for status, section in _REQUIRED_SECTIONS:
            if _ORDER[self.status] >= _ORDER[status] and getattr(self, section) is None:
                raise ValueError(f"status {self.status} requires the {section} section")

        if self.raw_application.application_id != self.application_id:
            raise ValueError("raw_application.application_id must match application_id")
        if self.supersedes_case_id == self.case_id or self.superseded_by_case_id == self.case_id:
            raise ValueError("a case cannot supersede itself")
        if self.superseded_by_case_id is not None and self.is_current:
            raise ValueError("a superseded case cannot be current")
        if not self.is_current and self.superseded_by_case_id is None:
            raise ValueError("a non-current case must name superseded_by_case_id")
        if (
            self.supersedes_case_id is not None
            and self.supersedes_case_id == self.superseded_by_case_id
        ):
            raise ValueError("predecessor and successor cannot be the same case")
        return self
