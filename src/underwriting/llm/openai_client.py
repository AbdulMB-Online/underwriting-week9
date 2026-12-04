"""OpenAI-backed LLMClient, the fallback provider behind `FallbackLLMClient`.

Mirrors the Foundry client so agent prompts stay identical: structured output is a single
function tool built from the output model's JSON schema (non-strict, because OpenAI strict
mode requires every field to be required and our models use defaults and optionals). If the
model answers in text instead, a JSON object is parsed from it. Errors map onto the
taxonomy in `llm/errors.py`.
"""

import json
import re
from typing import Any

import httpx
import openai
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
    # APITimeoutError subclasses APIConnectionError, so it must be checked first.
    if isinstance(exc, openai.APITimeoutError):
        return LLMTimeoutError(str(exc))
    if isinstance(exc, openai.APIConnectionError | openai.RateLimitError):
        return LLMTransientError(str(exc))
    if isinstance(exc, openai.APIStatusError):
        if exc.status_code in _TRANSIENT_STATUS or exc.status_code >= 500:
            return LLMTransientError(str(exc))
        return LLMError(str(exc))
    return LLMError(str(exc))


class OpenAILLMClient:
    def __init__(self, *, client: Any, model: str, max_tokens: int = 4096) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    @classmethod
    def from_settings(cls, settings: Settings) -> "OpenAILLMClient":
        if settings.openai_api_key is None:
            raise LLMError("UW_OPENAI_API_KEY must be set")
        if not settings.fallback_model:
            raise LLMError("UW_FALLBACK_MODEL must be set (a model that supports tool calling)")
        client = openai.AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout=settings.llm_timeout_seconds,
            max_retries=0,  # retries belong to our retry-then-escalate policy, not the SDK
        )
        return cls(client=client, model=settings.fallback_model, max_tokens=settings.llm_max_tokens)

    @staticmethod
    def _usage(response: Any) -> TokenUsage:
        usage = response.usage
        if usage is None:  # some endpoints omit it; the answer is still good
            return TokenUsage()
        return TokenUsage(input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens)

    async def _create(self, **kwargs: Any) -> Any:
        try:
            return await self._client.chat.completions.create(
                model=self._model, max_completion_tokens=self._max_tokens, **kwargs
            )
        except openai.OpenAIError as exc:
            raise _translate(exc) from exc
        except TimeoutError as exc:
            raise LLMTimeoutError(str(exc) or "timed out") from exc
        except httpx.TransportError as exc:
            raise LLMTransientError(str(exc)) from exc

    def _check_complete(self, response: Any) -> None:
        if response.choices[0].finish_reason == "length":
            raise LLMTruncatedError(
                "output hit max tokens and is incomplete",
                usage=self._usage(response),
                model=self._model,
            )

    @staticmethod
    def _json_from_text(text: str) -> Any | None:
        text = _FENCE.sub("", text)
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _messages(system: str, prompt: str) -> list[dict[str, str]]:
        return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]

    async def complete(self, *, system: str, prompt: str) -> TextResult:
        response = await self._create(messages=self._messages(system, prompt))
        self._check_complete(response)
        text = response.choices[0].message.content or ""
        return TextResult(text=text, usage=self._usage(response), model=self._model)

    async def structured[T: BaseModel](
        self, *, system: str, prompt: str, output_model: type[T]
    ) -> StructuredResult[T]:
        response = await self._create(
            messages=self._messages(
                f"{system}\n\nRespond only by calling the `{_TOOL_NAME}` tool.", prompt
            ),
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": _TOOL_NAME,
                        "description": f"Return the {output_model.__name__} result.",
                        "parameters": output_model.model_json_schema(),
                    },
                }
            ],
            tool_choice="auto",
        )
        self._check_complete(response)
        message = response.choices[0].message
        call = next((c for c in message.tool_calls or [] if c.type == "function"), None)
        if call is not None:
            try:
                payload = json.loads(call.function.arguments)
            except json.JSONDecodeError:
                payload = None
        else:
            payload = self._json_from_text(message.content or "")
        if payload is None:
            raise LLMSchemaError(
                "model returned no usable tool call and no JSON in text",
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
