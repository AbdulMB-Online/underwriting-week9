"""Decision contract. ESCALATED is a case status, never a decision outcome."""

from enum import StrEnum
from typing import Self

from pydantic import Field, field_validator, model_validator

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


class DecisionDraft(Contract):
    """What the LLM returns. The guardrail flag is never the model's to set."""

    outcome: DecisionOutcome
    rationale: str
    reasons: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    adverse_action_codes: list[str] = Field(default_factory=list)

    @field_validator("rationale")
    @classmethod
    def _rationale_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("rationale must not be blank")
        return value

    @model_validator(mode="after")
    def _deny_needs_adverse_action_codes(self) -> Self:
        if self.outcome is DecisionOutcome.DENY and not self.adverse_action_codes:
            raise ValueError("a DENY requires at least one adverse_action_code")
        return self
