"""recommendation_agent: LLM-drafted decision with a deterministic guardrail (SAN-51)."""

from underwriting.llm import LLMClient
from underwriting.models.decision import Decision
from underwriting.models.enrichment import EnrichedProfile
from underwriting.models.intake import IntakeResult
from underwriting.models.risk import RiskAssessment


async def recommendation_agent(
    intake: IntakeResult,
    enrichment: EnrichedProfile,
    risk: RiskAssessment,
    llm: LLMClient,
) -> Decision:
    raise NotImplementedError
