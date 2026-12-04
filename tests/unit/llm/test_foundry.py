from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2 as httpx
import pytest
from pydantic import BaseModel, SecretStr

from underwriting.config import Settings
from underwriting.llm import (
    FoundryLLMClient,
    LLMClient,
    LLMError,
    LLMSchemaError,
    LLMTimeoutError,
    LLMTransientError,
    errors,
)


class Out(BaseModel):
    n: int


class StubMessages:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _client(result: Any) -> tuple[FoundryLLMClient, StubMessages]:
    messages = StubMessages(result)
    stub = SimpleNamespace(messages=messages)
    return FoundryLLMClient(client=stub, model="dep"), messages


def _response(*blocks: Any, stop_reason: str = "end_turn") -> Any:
    return SimpleNamespace(
        content=list(blocks),
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=11, output_tokens=5),
        model="claude-opus-5-5-fast",
    )


def _tool(payload: dict[str, Any]) -> Any:
    return SimpleNamespace(type="tool_use", input=payload)


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://x.example/v1/messages")


def test_satisfies_protocol() -> None:
    client, _ = _client(_response())
    assert isinstance(client, LLMClient)


async def test_complete_returns_text_and_usage() -> None:
    client, messages = _client(_response(SimpleNamespace(type="text", text="hi")))
    result = await client.complete(system="sys", prompt="p")
    assert result.text == "hi"
    assert (result.usage.input_tokens, result.usage.output_tokens) == (11, 5)
    assert messages.kwargs["model"] == "dep"
    assert messages.kwargs["system"] == "sys"


async def test_structured_uses_auto_tool_choice_and_parses() -> None:
    client, messages = _client(_response(_tool({"n": 3})))
    result = await client.structured(system="s", prompt="p", output_model=Out)
    assert result.parsed == Out(n=3)
    assert result.usage.total_tokens == 16
    assert messages.kwargs["tool_choice"] == {"type": "auto"}  # model rejects forced choice
    assert "emit_result" in messages.kwargs["system"]
    assert messages.kwargs["tools"][0]["input_schema"]["properties"]["n"]


async def test_structured_invalid_payload_is_schema_error() -> None:
    client, _ = _client(_response(_tool({"n": "x"})))
    with pytest.raises(LLMSchemaError) as info:
        await client.structured(system="", prompt="", output_model=Out)
    assert info.value.retryable


async def test_structured_without_tool_block_is_schema_error() -> None:
    client, _ = _client(_response(SimpleNamespace(type="text", text="no tool")))
    with pytest.raises(LLMSchemaError):
        await client.structured(system="", prompt="", output_model=Out)


async def test_timeout_maps_to_retryable_timeout() -> None:
    client, _ = _client(anthropic.APITimeoutError(request=_request()))
    with pytest.raises(LLMTimeoutError) as info:
        await client.complete(system="", prompt="")
    assert info.value.retryable


async def test_connection_error_is_transient() -> None:
    client, _ = _client(anthropic.APIConnectionError(request=_request()))
    with pytest.raises(LLMTransientError):
        await client.complete(system="", prompt="")


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(408, True), (409, True), (429, True), (503, True), (529, True), (400, False), (401, False)],
)
async def test_status_errors_are_classified(status: int, retryable: bool) -> None:
    response = httpx.Response(status, request=_request())
    exc: anthropic.APIStatusError
    if status == 429:
        exc = anthropic.RateLimitError("limited", response=response, body=None)
    else:
        exc = anthropic.APIStatusError("boom", response=response, body=None)
    client, _ = _client(exc)
    with pytest.raises(LLMError) as info:
        await client.complete(system="", prompt="")
    assert info.value.retryable is retryable


def test_from_settings_requires_endpoint_and_key() -> None:
    with pytest.raises(LLMError, match="UW_FOUNDRY_ENDPOINT"):
        FoundryLLMClient.from_settings(Settings(_env_file=None))


def test_from_settings_builds_client() -> None:
    settings = Settings(
        _env_file=None,
        foundry_endpoint="https://example.services.ai.azure.com/anthropic",
        foundry_api_key=SecretStr("k"),
    )
    assert isinstance(FoundryLLMClient.from_settings(settings), LLMClient)


# --- review fixes: fallback parsing, truncation, transport errors, max_tokens -------------


async def test_structured_falls_back_to_json_in_text() -> None:
    client, _ = _client(
        _response(SimpleNamespace(type="text", text='Sure:\n```json\n{"n": 4}\n```'))
    )
    result = await client.structured(system="", prompt="", output_model=Out)
    assert result.parsed == Out(n=4)


async def test_structured_prose_without_json_is_schema_error() -> None:
    client, _ = _client(_response(SimpleNamespace(type="text", text="Here is my assessment.")))
    with pytest.raises(LLMSchemaError, match="no tool_use"):
        await client.structured(system="", prompt="", output_model=Out)


async def test_structured_truncation_is_distinct_and_not_retryable() -> None:
    client, _ = _client(_response(_tool({"n": 1}), stop_reason="max_tokens"))
    with pytest.raises(errors.LLMTruncatedError) as info:
        await client.structured(system="", prompt="", output_model=Out)
    assert info.value.retryable is False


async def test_complete_truncation_raises_instead_of_returning_cut_text() -> None:
    client, _ = _client(
        _response(SimpleNamespace(type="text", text="half a rationa"), stop_reason="max_tokens")
    )
    with pytest.raises(errors.LLMTruncatedError):
        await client.complete(system="", prompt="")


async def test_builtin_timeout_is_translated() -> None:
    client, _ = _client(TimeoutError("deadline"))
    with pytest.raises(LLMTimeoutError):
        await client.complete(system="", prompt="")


async def test_transport_error_is_transient() -> None:
    client, _ = _client(httpx.ConnectError("refused"))
    with pytest.raises(LLMTransientError):
        await client.complete(system="", prompt="")


async def test_max_tokens_is_sent_to_the_model() -> None:
    messages = StubMessages(_response(SimpleNamespace(type="text", text="x")))
    client = FoundryLLMClient(client=SimpleNamespace(messages=messages), model="d", max_tokens=123)
    await client.complete(system="", prompt="")
    assert messages.kwargs["max_tokens"] == 123


def test_max_tokens_comes_from_settings() -> None:
    settings = Settings(
        _env_file=None,
        foundry_endpoint="https://example.services.ai.azure.com/anthropic",
        foundry_api_key=SecretStr("k"),
        llm_max_tokens=777,
    )
    assert FoundryLLMClient.from_settings(settings)._max_tokens == 777


async def test_results_name_the_deployment_not_the_base_model_the_api_reports() -> None:
    """Billing and pricing are keyed on the deployment ("-fast"); the API echoes the base model."""
    reply = _response(SimpleNamespace(type="text", text="hi"))
    reply.model = "claude-opus-5-5"
    client, _ = _client(reply)

    result = await client.complete(system="s", prompt="p")

    assert result.model == "dep"

    structured_reply = _response(_tool({"n": 3}))
    structured_reply.model = "claude-opus-5-5"
    client, _ = _client(structured_reply)

    structured = await client.structured(system="s", prompt="p", output_model=Out)

    assert structured.model == "dep"


async def test_errors_that_spent_tokens_name_the_model_that_spent_them() -> None:
    client, _ = _client(_response(SimpleNamespace(type="text", text="no tool")))
    with pytest.raises(LLMSchemaError) as info:
        await client.structured(system="", prompt="", output_model=Out)
    assert info.value.model is not None
