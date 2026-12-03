"""Risk contracts: deterministic score plus LLM explanation."""

from enum import StrEnum

from pydantic import Field

from underwriting.models.base import Contract


class RiskTier(StrEnum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    SEVERE = "SEVERE"


class FactorContribution(Contract):
    factor: str
    points: int
    explanation: str


class ReferralTrigger(Contract):
    code: str
    description: str
    hard_stop: bool = False


class ScoreAdjustment(Contract):
    """Bounded adjustment the LLM may propose; always flagged for review."""

    points: int
    reason: str


class RiskAssessment(Contract):
    """Written to `CaseState.risk` by `risk_scoring_agent`."""

    score: int = Field(ge=0, le=1000)
    tier: RiskTier
    factors: list[FactorContribution] = Field(default_factory=list)
    referral_triggers: list[ReferralTrigger] = Field(default_factory=list)
    adjustment: ScoreAdjustment | None = None
    explanation: str = ""
    scorecard_version: str


class FactorNote(Contract):
    """The LLM's plain-language explanation of one scored factor."""

    factor: str
    explanation: str


class RiskExplanation(Contract):
    """What the LLM returns: explanations and an optional proposed adjustment, never points."""

    factors: list[FactorNote] = Field(default_factory=list)
    summary: str = ""
    adjustment: ScoreAdjustment | None = None
