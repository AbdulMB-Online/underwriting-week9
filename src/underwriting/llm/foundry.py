"""Foundry-backed LLMClient (Anthropic SDK against an Azure AI Foundry deployment).

Structured output uses tool use: the output model's JSON schema becomes a single tool and
the model is told to call it; its input is validated back into the model. The deployed model
rejects forced `tool_choice` ("tool"/"any"), so we use "auto" plus an instruction. If the
model answers in text instead, we try to parse a JSON object from it; failing that, a
retryable LLMSchemaError is raised. Output cut off at max_tokens raises LLMTruncatedError.
"""

import json
import re
from typing import Any

import anthropic
import httpx2
from anthropic import AsyncAnthropicFoundry
from pydantic import BaseModel, ValidationError

from underwriting.config import Settings
from underwriting.llm.client import StructuredResult, TextResult, TokenUsage
from underwriting.llm.errors import (
    LLMError,
    LLMSchemaError,
    LLMTimeoutError,
    LLMTransientError,
    LLMTruncatedError,
)

_TOOL_NAME = "emit_result"
_TRANSIENT_STATUS = {408, 409, 429}
_FENCE = re.compile(r"```(?:json)?")


def _translate(exc: Exception) -> LLMError:
    if isinstance(exc, anthropic.APITimeoutError):
        return LLMTimeoutError(str(exc))
    if isinstance(exc, anthropic.APIConnectionError | anthropic.RateLimitError):
        return LLMTransientError(str(exc))
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code in _TRANSIENT_STATUS or exc.status_code >= 500:
            return LLMTransientError(str(exc))
        return LLMError(str(exc))
    return LLMError(str(exc))


class FoundryLLMClient:
    def __init__(self, *, client: Any, model: str, max_tokens: int = 4096) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    @classmethod
    def from_settings(cls, settings: Settings) -> "FoundryLLMClient":
        if not settings.foundry_endpoint or settings.foundry_api_key is None:
            raise LLMError("UW_FOUNDRY_ENDPOINT and UW_FOUNDRY_API_KEY must be set")
        client = AsyncAnthropicFoundry(
            base_url=settings.foundry_endpoint,
            api_key=settings.foundry_api_key.get_secret_value(),
            timeout=settings.llm_timeout_seconds,
            max_retries=0,  # retries belong to our retry-then-escalate policy, not the SDK
        )
        return cls(
            client=client, model=settings.foundry_deployment, max_tokens=settings.llm_max_tokens
        )

    @staticmethod
    def _usage(response: Any) -> TokenUsage:
        return TokenUsage(
            input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens
        )

    async def _create(self, **kwargs: Any) -> Any:
        try:
            return await self._client.messages.create(
                model=self._model, max_tokens=self._max_tokens, **kwargs
            )
        except anthropic.AnthropicError as exc:
            raise _translate(exc) from exc
        except TimeoutError as exc:
            raise LLMTimeoutError(str(exc) or "timed out") from exc
        except httpx2.TransportError as exc:
            raise LLMTransientError(str(exc)) from exc

    def _check_complete(self, response: Any) -> None:
        if getattr(response, "stop_reason", None) == "max_tokens":
            raise LLMTruncatedError(
                "output hit max_tokens and is incomplete",
                usage=self._usage(response),
                model=self._model,
            )

    @staticmethod
    def _json_from_text(response: Any) -> Any | None:
        text = _FENCE.sub("", "".join(b.text for b in response.content if b.type == "text"))
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None

    async def complete(self, *, system: str, prompt: str) -> TextResult:
        response = await self._create(system=system, messages=[{"role": "user", "content": prompt}])
        self._check_complete(response)
        text = "".join(b.text for b in response.content if b.type == "text")
        return TextResult(text=text, usage=self._usage(response), model=self._model)

    async def structured[T: BaseModel](
        self, *, system: str, prompt: str, output_model: type[T]
    ) -> StructuredResult[T]:
        response = await self._create(
            system=f"{system}\n\nRespond only by calling the `{_TOOL_NAME}` tool.",
            messages=[{"role": "user", "content": prompt}],
            tools=[
                {
                    "name": _TOOL_NAME,
                    "description": f"Return the {output_model.__name__} result.",
                    "input_schema": output_model.model_json_schema(),
                }
            ],
            tool_choice={"type": "auto"},
        )
        self._check_complete(response)
        block = next((b for b in response.content if b.type == "tool_use"), None)
        payload = block.input if block is not None else self._json_from_text(response)
        if payload is None:
            raise LLMSchemaError(
                "model returned no tool_use block and no JSON in text",
                usage=self._usage(response),
                model=self._model,
            )
        try:
            parsed = output_model.model_validate(payload)
        except ValidationError as exc:
            raise LLMSchemaError(
                f"output does not match {output_model.__name__}: {exc}",
                usage=self._usage(response),
                model=self._model,
            ) from exc
        return StructuredResult(parsed=parsed, usage=self._usage(response), model=self._model)
