"""Real Foundry calls. Run on demand: `pytest tests/live -m live` (needs UW_FOUNDRY_* in .env)."""

import pytest
from pydantic import BaseModel

from underwriting.config import Settings
from underwriting.llm import FoundryLLMClient

pytestmark = pytest.mark.live


class Answer(BaseModel):
    word: str


async def test_live_structured_call_returns_usage() -> None:
    client = FoundryLLMClient.from_settings(Settings())
    result = await client.structured(
        system="Follow instructions exactly.",
        prompt="Return the word 'ready'.",
        output_model=Answer,
    )
    assert result.parsed.word.lower() == "ready"
    assert result.usage.input_tokens > 0 and result.usage.output_tokens > 0
