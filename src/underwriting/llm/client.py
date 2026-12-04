"""LLMClient protocol and its result types.

Agents depend on this Protocol only, so tests use `FakeLLM` and production uses the
Foundry-backed client without any agent change.
"""

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class TextResult(BaseModel):
    text: str
    usage: TokenUsage
    model: str
    fallback: bool = False  # True when a fallback model answered (set by FallbackLLMClient)


class StructuredResult[T: BaseModel](BaseModel):
    parsed: T
    usage: TokenUsage
    model: str
    fallback: bool = False


@runtime_checkable
class LLMClient(Protocol):
    async def complete(self, *, system: str, prompt: str) -> TextResult:
        """Free-text completion."""
        ...

    async def structured[T: BaseModel](
        self, *, system: str, prompt: str, output_model: type[T]
    ) -> StructuredResult[T]:
        """Completion constrained to `output_model`; raises LLMSchemaError on mismatch."""
        ...
