"""Decision contract. ESCALATED is a case status, never a decision outcome."""

from enum import StrEnum

from pydantic import Field

from underwriting.models.base import Contract


class DecisionOutcome(StrEnum):
    APPROVE = "APPROVE"
    DENY = "DENY"
    REFER_HUMAN = "REFER_HUMAN"


class Decision(Contract):
    """Written to `CaseState.decision` by `recommendation_agent`."""

    outcome: DecisionOutcome
    rationale: str
    reasons: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    adverse_action_codes: list[str] = Field(default_factory=list)
    guardrail_override: bool = False
