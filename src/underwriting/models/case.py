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

        if self.raw_application.application_id != self.application_id:
            raise ValueError("raw_application.application_id must match application_id")
        if self.supersedes_case_id == self.case_id or self.superseded_by_case_id == self.case_id:
            raise ValueError("a case cannot supersede itself")
        if self.superseded_by_case_id is not None and self.is_current:
            raise ValueError("a superseded case cannot be current")
        return self
