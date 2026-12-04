"""Build the production LLM client from settings: Foundry, plus OpenAI failover if configured."""

from underwriting.config import Settings
from underwriting.llm.client import LLMClient
from underwriting.llm.errors import LLMError
from underwriting.llm.fallback import FallbackLLMClient
from underwriting.llm.foundry import FoundryLLMClient
from underwriting.llm.openai_client import OpenAILLMClient


def build_llm(settings: Settings) -> LLMClient:
    primary = FoundryLLMClient.from_settings(settings)
    if not settings.fallback_enabled or settings.openai_api_key is None:
        return primary
    if not settings.fallback_model:
        # A key without a model is a half-configured fallback: fail loudly, never skip silently.
        raise LLMError("UW_OPENAI_API_KEY is set but UW_FALLBACK_MODEL is not")
    return FallbackLLMClient(
        primary,
        OpenAILLMClient.from_settings(settings),
        failure_threshold=settings.fallback_failure_threshold,
        cooldown_seconds=settings.fallback_cooldown_seconds,
    )
