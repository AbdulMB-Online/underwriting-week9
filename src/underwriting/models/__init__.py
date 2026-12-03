"""Typed contracts for agent inputs/outputs and the case record."""

from underwriting.models.case import CaseState, CaseStatus
from underwriting.models.decision import Decision, DecisionOutcome
from underwriting.models.enrichment import EnrichedProfile
from underwriting.models.intake import IntakeResult, NormalizedApplication, RawApplication
from underwriting.models.risk import RiskAssessment, RiskTier

__all__ = [
    "CaseState",
    "CaseStatus",
    "Decision",
    "DecisionOutcome",
    "EnrichedProfile",
    "IntakeResult",
    "NormalizedApplication",
    "RawApplication",
    "RiskAssessment",
    "RiskTier",
]
