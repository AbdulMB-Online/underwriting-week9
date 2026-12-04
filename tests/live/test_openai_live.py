"""Real OpenAI calls. Run on demand: `pytest tests/live -m live` (needs UW_OPENAI_API_KEY and
UW_FALLBACK_MODEL in .env). Never part of CI."""

import pytest
from pydantic import BaseModel

from underwriting.config import Settings
from underwriting.llm import OpenAILLMClient

pytestmark = pytest.mark.live


class Answer(BaseModel):
    word: str


def _client() -> OpenAILLMClient:
    settings = Settings()
    if not settings.fallback_active:
        pytest.skip("UW_OPENAI_API_KEY and UW_FALLBACK_MODEL are not set")
    return OpenAILLMClient.from_settings(settings)


async def test_live_complete_returns_text_usage_and_model() -> None:
    result = await _client().complete(
        system="Follow instructions exactly.", prompt="Reply with the single word: ready"
    )
    assert "ready" in result.text.lower()
    assert result.usage.input_tokens > 0 and result.usage.output_tokens > 0
    assert result.model == Settings().fallback_model


async def test_live_structured_call_parses_a_tool_call() -> None:
    result = await _client().structured(
        system="Follow instructions exactly.",
        prompt="Return the word 'ready'.",
        output_model=Answer,
    )
    assert result.parsed.word.lower() == "ready"
    assert result.usage.input_tokens > 0 and result.usage.output_tokens > 0
