import json
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from pydantic import BaseModel

from underwriting.llm import (
    LLMClient,
    LLMError,
    LLMSchemaError,
    LLMTimeoutError,
    LLMTransientError,
    LLMTruncatedError,
)
from underwriting.llm.openai_client import OpenAILLMClient


class Out(BaseModel):
    n: int


class StubCompletions:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _client(result: Any) -> tuple[OpenAILLMClient, StubCompletions]:
    completions = StubCompletions(result)
    stub = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return OpenAILLMClient(client=stub, model="fb-model"), completions


def _response(
    *, content: str | None = None, tool_args: str | None = None, finish_reason: str = "stop"
) -> Any:
    tool_calls = (
        [
            SimpleNamespace(
                type="function", function=SimpleNamespace(name="emit_result", arguments=tool_args)
            )
        ]
        if tool_args is not None
        else None
    )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=5),
        model="fb-model-2026-01-01",
    )


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://api.openai.example/v1/chat/completions")


def test_satisfies_protocol() -> None:
    client, _ = _client(_response(content="hi"))
    assert isinstance(client, LLMClient)


async def test_complete_returns_text_usage_and_model() -> None:
    client, completions = _client(_response(content="hi"))
    result = await client.complete(system="sys", prompt="p")
    assert result.text == "hi"
    assert (result.usage.input_tokens, result.usage.output_tokens) == (11, 5)
    assert result.model == "fb-model"  # the configured name, which pricing is keyed on
    assert completions.kwargs["model"] == "fb-model"
    assert completions.kwargs["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "p"},
    ]


async def test_structured_parses_tool_call_with_non_strict_schema() -> None:
    client, completions = _client(_response(tool_args=json.dumps({"n": 3})))
    result = await client.structured(system="s", prompt="p", output_model=Out)
    assert result.parsed == Out(n=3)
    assert result.model == "fb-model"
    tool = completions.kwargs["tools"][0]
    assert tool["type"] == "function"
    assert tool["function"]["parameters"] == Out.model_json_schema()
    assert tool["function"].get("strict", False) is False


async def test_structured_parses_json_in_text_when_no_tool_call() -> None:
    client, _ = _client(_response(content='Sure:\n```json\n{"n": 4}\n```'))
    result = await client.structured(system="", prompt="", output_model=Out)
    assert result.parsed == Out(n=4)


async def test_structured_invalid_output_is_schema_error_with_usage() -> None:
    client, _ = _client(_response(tool_args=json.dumps({"n": "not a number"})))
    with pytest.raises(LLMSchemaError) as info:
        await client.structured(system="", prompt="", output_model=Out)
    assert info.value.retryable is True
    assert info.value.usage is not None
    assert info.value.usage.input_tokens == 11


async def test_structured_prose_without_json_is_schema_error() -> None:
    client, _ = _client(_response(content="Here is my assessment."))
    with pytest.raises(LLMSchemaError):
        await client.structured(system="", prompt="", output_model=Out)


async def test_length_finish_reason_is_truncated_and_not_retryable() -> None:
    client, _ = _client(_response(tool_args=json.dumps({"n": 1}), finish_reason="length"))
    with pytest.raises(LLMTruncatedError) as info:
        await client.structured(system="", prompt="", output_model=Out)
    assert info.value.retryable is False
    complete_client, _ = _client(_response(content="half a rationa", finish_reason="length"))
    with pytest.raises(LLMTruncatedError):
        await complete_client.complete(system="", prompt="")


async def test_timeout_is_translated() -> None:
    client, _ = _client(openai.APITimeoutError(request=_request()))
    with pytest.raises(LLMTimeoutError):
        await client.complete(system="", prompt="")


async def test_connection_error_is_transient() -> None:
    client, _ = _client(openai.APIConnectionError(request=_request()))
    with pytest.raises(LLMTransientError):
        await client.complete(system="", prompt="")


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(408, True), (429, True), (500, True), (503, True), (400, False), (401, False)],
)
async def test_status_errors_are_classified(status: int, retryable: bool) -> None:
    response = httpx.Response(status, request=_request())
    exc: openai.APIStatusError
    if status == 429:
        exc = openai.RateLimitError("limited", response=response, body=None)
    else:
        exc = openai.APIStatusError("boom", response=response, body=None)
    client, _ = _client(exc)
    with pytest.raises(LLMError) as info:
        await client.complete(system="", prompt="")
    assert info.value.retryable is retryable


async def test_reasoning_effort_is_sent_when_configured() -> None:
    """gpt-6.2-sol rejects function tools on chat completions unless reasoning_effort is 'none'."""
    completions = StubCompletions(_response(content="hi"))
    stub = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    client = OpenAILLMClient(client=stub, model="fb-model", reasoning_effort="none")

    await client.complete(system="", prompt="")
    assert completions.kwargs["reasoning_effort"] == "none"

    completions.result = _response(tool_args=json.dumps({"n": 1}))
    await client.structured(system="", prompt="", output_model=Out)
    assert completions.kwargs["reasoning_effort"] == "none"


async def test_reasoning_effort_is_not_sent_by_default() -> None:
    client, completions = _client(_response(content="hi"))
    await client.complete(system="", prompt="")
    assert "reasoning_effort" not in completions.kwargs  # other models may reject the parameter
