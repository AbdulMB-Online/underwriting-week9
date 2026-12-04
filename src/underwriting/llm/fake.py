"""Scripted LLM for tests: no network, deterministic, records every call."""

from collections import deque
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from underwriting.llm.client import StructuredResult, TextResult, TokenUsage
from underwriting.llm.errors import LLMSchemaError, LLMTimeoutError

Scripted = BaseModel | dict[str, Any] | str | Exception


@dataclass(frozen=True)
class RecordedCall:
    kind: str  # "complete" | "structured"
    system: str
    prompt: str
    output_model: type[BaseModel] | None = None


class FakeLLM:
    """Returns scripted responses in order. An Exception in the script is raised.

    Structured scripts may be a model instance, a dict (validated against the requested
    model, so bad dicts raise LLMSchemaError like the real client), or an Exception.
    """

    def __init__(
        self,
        responses: list[Scripted] | None = None,
        *,
        usage: TokenUsage | None = None,
        model: str = "fake-llm",
    ) -> None:
        self._queue: deque[Scripted] = deque(responses or [])
        self._usage = usage or TokenUsage(input_tokens=100, output_tokens=50)
        self._model = model
        self.calls: list[RecordedCall] = []

    def push(self, response: Scripted) -> None:
        self._queue.append(response)

    def _next(self) -> Scripted:
        if not self._queue:
            raise AssertionError("FakeLLM script exhausted: no response queued for this call")
        item = self._queue.popleft()
        if isinstance(item, Exception):
            raise item
        return item

    async def complete(self, *, system: str, prompt: str) -> TextResult:
        self.calls.append(RecordedCall("complete", system, prompt))
        item = self._next()
        if not isinstance(item, str):
            raise AssertionError(f"complete() needs a str script entry, got {type(item).__name__}")
        return TextResult(text=item, usage=self._usage, model=self._model)

    async def structured[T: BaseModel](
        self, *, system: str, prompt: str, output_model: type[T]
    ) -> StructuredResult[T]:
        self.calls.append(RecordedCall("structured", system, prompt, output_model))
        item = self._next()
        if isinstance(item, str):
            raise AssertionError("structured() needs a model or dict script entry, got str")
        try:
            if isinstance(item, output_model):
                parsed = item
            elif isinstance(item, BaseModel):
                raise AssertionError(
                    f"script entry is a {type(item).__name__}, but {output_model.__name__} "
                    "was requested; script a dict to test schema mismatch"
                )
            else:
                parsed = output_model.model_validate(item)
        except ValidationError as exc:
            raise LLMSchemaError(f"scripted output does not match {output_model.__name__}") from exc
        return StructuredResult(parsed=parsed, usage=self._usage, model=self._model)


class OutageLLM:
    """Simulates a provider outage: every call times out (a retryable `LLMTimeoutError`).

    Used by `run_cases --primary-down` as the primary of a `FallbackLLMClient`, to demo failover.
    """

    async def complete(self, *, system: str, prompt: str) -> TextResult:
        raise LLMTimeoutError("primary LLM is down (simulated outage)")

    async def structured[T: BaseModel](
        self, *, system: str, prompt: str, output_model: type[T]
    ) -> StructuredResult[T]:
        raise LLMTimeoutError("primary LLM is down (simulated outage)")
