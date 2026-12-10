"""`run_risk`: one agent, one saved input, one result file (Week 9 lab).

Isolated: FakeLLM for the model, a stub client for S3, and the real scorecard.yaml.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.s3_stub import StubS3
from underwriting import run_risk as runner
from underwriting import storage
from underwriting.llm import (
    FakeLLM,
    FallbackLLMClient,
    FoundryLLMClient,
    LLMSchemaError,
    LLMTimeoutError,
    LLMTruncatedError,
    OpenAILLMClient,
    OutageLLM,
    TokenUsage,
)
from underwriting.models.risk import RiskExplanation, RiskTier
from underwriting.run_risk import (
    ConfigError,
    RiskInputError,
    RiskRunSettings,
    SchemaAsResponseFormat,
    build_llm,
    result_file_name,
    run_risk,
    strict_schema,
    summary_line,
)

FIXTURE = (
    Path(__file__).resolve().parents[3] / "data" / "risk_inputs" / "APP-SEVERE-MULTI-HAZARD.json"
)
EXPLANATION: dict[str, Any] = {
    "factors": [{"factor": "wildfire", "explanation": "Wildfire score 91 is in the top band."}],
    "summary": "Extreme wildfire exposure, an old wood shake roof and three prior claims.",
    "adjustment": None,
}
AMBIENT = (
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_PROFILE",
    "AWS_BEARER_TOKEN_BEDROCK",
    "AWS_BEDROCK_BASE_URL",
)


@pytest.fixture(autouse=True)
def _no_ambient_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No developer `.env` (it is read from the working directory) and no AWS shell settings."""
    monkeypatch.chdir(tmp_path)
    for name in AMBIENT:
        monkeypatch.delenv(name, raising=False)
    # A machine with ~/.aws/config must behave like CI, which has none.
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


def _settings(tmp_path: Path, **overrides: Any) -> RiskRunSettings:
    values: dict[str, Any] = {
        "llm_provider": "ollama",
        "ollama_model": "gpt-oss:20b",
        "risk_input_uri": str(FIXTURE),
        "risk_output_uri": str(tmp_path / "risk_results"),
        **overrides,
    }
    return RiskRunSettings(_env_file=None, **values)


def _fake(adjustment: dict[str, Any] | None = None) -> FakeLLM:
    return FakeLLM(
        [{**EXPLANATION, "adjustment": adjustment}],
        usage=TokenUsage(input_tokens=1400, output_tokens=2100),
        model="fake-model",
    )


# --- the run itself ---------------------------------------------------------------------------


async def test_the_fixture_scores_920_severe(tmp_path: Path) -> None:
    result, _ = await run_risk(_settings(tmp_path), llm=_fake())

    assert (result.base_score, result.base_tier) == (920, RiskTier.SEVERE)
    assert (result.assessment.score, result.assessment.tier) == (920, RiskTier.SEVERE)
    assert result.assessment.adjustment is None
    assert result.application_id == "APP-SEVERE-MULTI-HAZARD"


async def test_the_result_file_records_model_tokens_duration_and_the_assessment(
    tmp_path: Path,
) -> None:
    result, location = await run_risk(_settings(tmp_path), llm=_fake())

    assert Path(location).parent == tmp_path / "risk_results"
    saved = json.loads(Path(location).read_text())
    assert saved["provider"] == "ollama"
    assert saved["model"] == "fake-model"
    assert saved["usage"] == {"input_tokens": 1400, "output_tokens": 2100}
    assert saved["duration_ms"] >= 0
    assert saved["input_uri"] == str(FIXTURE)
    assert (saved["base_score"], saved["base_tier"]) == (920, "SEVERE")
    assert saved["assessment"]["explanation"] == EXPLANATION["summary"]
    assert len(saved["assessment"]["factors"]) == 11
    assert saved == json.loads(result.model_dump_json())


async def test_a_model_adjustment_is_capped_and_never_changes_the_base_score(
    tmp_path: Path,
) -> None:
    llm = _fake({"points": 80, "reason": "Unpermitted wood stove noted."})

    result, location = await run_risk(_settings(tmp_path), llm=llm)

    assert result.base_score == 920
    assert result.assessment.score == 970  # +80 proposed, capped at the scorecard's +50
    assert "LLM_ADJUSTMENT" in [t.code for t in result.assessment.referral_triggers]
    line = summary_line(result, location)
    assert "base_score=920" in line and "score=970" in line and "adjustment=+50" in line


async def test_the_agent_gets_exactly_one_model_call(tmp_path: Path) -> None:
    llm = _fake()

    await run_risk(_settings(tmp_path), llm=llm)

    assert [c.kind for c in llm.calls] == ["structured"]
    assert "application_id: APP-SEVERE-MULTI-HAZARD" in llm.calls[0].prompt
    assert "score: 920 (SEVERE)" in llm.calls[0].prompt


async def test_input_is_read_from_s3_and_the_result_written_to_the_output_prefix(
    tmp_path: Path,
) -> None:
    s3 = StubS3({("lab-bucket", "risk_inputs/APP-SEVERE-MULTI-HAZARD.json"): FIXTURE.read_bytes()})
    settings = _settings(
        tmp_path,
        llm_provider="bedrock",
        risk_input_uri="s3://lab-bucket/risk_inputs/APP-SEVERE-MULTI-HAZARD.json",
        risk_output_uri="s3://lab-bucket/risk_results/",
    )

    result, location = await run_risk(settings, llm=_fake(), s3=s3)

    written = [key for bucket, key in s3.objects if key.startswith("risk_results/")]
    assert len(written) == 1
    assert location == f"s3://lab-bucket/{written[0]}"
    assert written[0].startswith("risk_results/APP-SEVERE-MULTI-HAZARD_bedrock_")
    saved = json.loads(s3.objects[("lab-bucket", written[0])])
    assert (saved["base_score"], saved["base_tier"]) == (920, "SEVERE")
    assert not (tmp_path / "risk_results").exists()  # nothing local on the AWS run
    assert result.provider == "bedrock"


async def test_the_s3_client_is_built_for_the_configured_region_when_a_location_is_s3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s3 = StubS3()
    regions: list[str | None] = []

    def fake_client(region: str | None = None) -> StubS3:
        regions.append(region)
        return s3

    monkeypatch.setattr(storage, "s3_client", fake_client)
    settings = _settings(
        tmp_path, risk_output_uri="s3://lab-bucket/risk_results", aws_region="us-east-2"
    )

    await run_risk(settings, llm=_fake())

    assert regions == ["us-east-2"]
    assert len(s3.objects) == 1


async def test_a_local_run_never_builds_an_s3_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_client(region: str | None = None) -> StubS3:
        raise AssertionError("the on-prem run must not touch S3")

    monkeypatch.setattr(storage, "s3_client", no_client)

    await run_risk(_settings(tmp_path), llm=_fake())


def test_each_run_gets_its_own_file_name_safe_for_a_path() -> None:
    at = datetime(2026, 12, 8, 14, 21, 5, tzinfo=UTC)

    assert result_file_name("APP-1", "bedrock", at) == "APP-1_bedrock_20261208T142105Z.json"
    assert result_file_name("../x y", "ollama", at) == ".._x_y_ollama_20261208T142105Z.json"


# --- failures ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        '{"application": {}, "enrichment": {}}',
        json.dumps({"application": json.loads(FIXTURE.read_text())["application"]}),
    ],
)
async def test_a_bad_input_file_fails_before_any_model_call(tmp_path: Path, content: str) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(content)
    llm = _fake()

    with pytest.raises(RiskInputError, match="bad.json is not a valid risk input"):
        await run_risk(_settings(tmp_path, risk_input_uri=str(bad)), llm=llm)

    assert llm.calls == []
    assert not (tmp_path / "risk_results").exists()


@pytest.mark.parametrize(
    ("overrides", "names"),
    [
        ({"llm_provider": None}, "UW_LLM_PROVIDER"),
        ({"llm_provider": "foundry"}, "UW_LLM_PROVIDER.*bedrock, ollama.*'foundry'"),
        ({"risk_input_uri": None}, "UW_RISK_INPUT_URI"),
        ({"risk_output_uri": ""}, "UW_RISK_OUTPUT_URI"),
    ],
)
async def test_a_missing_or_wrong_setting_is_named_and_nothing_runs(
    tmp_path: Path, overrides: dict[str, Any], names: str
) -> None:
    llm = _fake()

    with pytest.raises(ConfigError, match=names):
        await run_risk(_settings(tmp_path, **overrides), llm=llm)

    assert llm.calls == []


async def test_a_failed_model_call_writes_no_result_file(tmp_path: Path) -> None:
    llm = FakeLLM([LLMSchemaError("model answered in prose")])

    with pytest.raises(LLMSchemaError):
        await run_risk(_settings(tmp_path), llm=llm)

    assert not (tmp_path / "risk_results").exists()


# --- the model connection ---------------------------------------------------------------------


def test_bedrock_uses_the_existing_client_on_the_runtime_endpoint_of_the_region(
    tmp_path: Path,
) -> None:
    settings = _settings(
        tmp_path,
        llm_provider="bedrock",
        bedrock_model_id="us.openai.gpt-6.1-sol",
        aws_region="us-east-1",
        llm_max_tokens=8000,
    )

    llm = build_llm(settings)

    assert isinstance(llm, OpenAILLMClient)
    assert isinstance(llm._client, SchemaAsResponseFormat)
    connection = llm._client.wrapped
    # runtime, not the SDK's default mantle endpoint: it decides the IAM action and VPC endpoint
    assert connection.base_url.host == "bedrock-runtime.us-east-1.amazonaws.com"
    assert connection.max_retries == 0
    assert (llm._model, llm._max_tokens) == ("us.openai.gpt-6.1-sol", 8000)


def test_bedrock_ignores_an_openai_key_left_in_the_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ambient")
    settings = _settings(
        tmp_path, llm_provider="bedrock", bedrock_model_id="m", aws_region="us-east-1"
    )

    llm = build_llm(settings)

    assert isinstance(llm, OpenAILLMClient)
    assert llm._client.wrapped.api_key == ""


def test_bedrock_without_a_region_is_a_config_error(tmp_path: Path) -> None:
    settings = _settings(tmp_path, llm_provider="bedrock", bedrock_model_id="m")

    with pytest.raises(ConfigError, match="Bedrock.*region"):
        build_llm(settings)


def test_ollama_uses_the_same_client_class_pointed_at_the_local_address(tmp_path: Path) -> None:
    llm = build_llm(_settings(tmp_path, ollama_model="qwen3:8b"))

    assert isinstance(llm, OpenAILLMClient)
    # Local models fill the tool in the wrong shape: the adapter makes Ollama enforce the schema.
    assert isinstance(llm._client, SchemaAsResponseFormat)
    assert str(llm._client.wrapped.base_url) == "http://localhost:11434/v1/"
    assert (llm._model, llm._max_tokens) == ("qwen3:8b", 4096)


@pytest.mark.parametrize(
    ("overrides", "name"),
    [
        ({"llm_provider": "bedrock", "aws_region": "us-east-1"}, "UW_BEDROCK_MODEL_ID"),
        ({"llm_provider": "ollama", "ollama_model": None}, "UW_OLLAMA_MODEL"),
        ({"llm_provider": "openai"}, "UW_LLM_PROVIDER"),
    ],
)
def test_no_model_is_guessed_when_the_setting_is_missing(
    tmp_path: Path, overrides: dict[str, Any], name: str
) -> None:
    with pytest.raises(ConfigError, match=name):
        build_llm(_settings(tmp_path, **overrides))


def test_region_comes_from_the_standard_aws_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    assert RiskRunSettings(_env_file=None).aws_region is None
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-2")
    assert RiskRunSettings(_env_file=None).aws_region == "us-east-2"
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    assert RiskRunSettings(_env_file=None).aws_region == "us-west-2"


# --- the fallback model ------------------------------------------------------------------------


def test_on_prem_the_fallback_is_a_second_local_model_on_the_same_server(tmp_path: Path) -> None:
    llm = build_llm(
        _settings(tmp_path, ollama_model="qwen3:8b", ollama_fallback_model="gpt-oss:20b")
    )

    assert isinstance(llm, FallbackLLMClient)
    first, second = llm._primary, llm._secondary
    assert isinstance(first, OpenAILLMClient) and isinstance(second, OpenAILLMClient)
    assert (first._model, second._model) == ("qwen3:8b", "gpt-oss:20b")
    assert first._client is second._client  # same local server


def test_on_prem_an_external_fallback_is_never_used(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path, fallback_provider="openai", openai_api_key="sk-test", fallback_model="gpt-x"
    )

    assert isinstance(build_llm(settings), OpenAILLMClient)  # not wrapped: nothing external


BEDROCK = {
    "llm_provider": "bedrock",
    "aws_region": "us-east-2",
    "bedrock_model_id": "us.openai.gpt-6.1-sol",
}


def test_on_aws_the_fallback_is_openai_outside_aws_with_the_same_adapter(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        **BEDROCK,
        fallback_provider="openai",
        openai_api_key="sk-test",
        fallback_model="gpt-backup",
        llm_max_tokens=8000,
    )

    llm = build_llm(settings)

    assert isinstance(llm, FallbackLLMClient)
    first, second = llm._primary, llm._secondary
    assert isinstance(first, OpenAILLMClient) and isinstance(second, OpenAILLMClient)
    assert first._model == "us.openai.gpt-6.1-sol"
    assert first._client.wrapped.base_url.host == "bedrock-runtime.us-east-2.amazonaws.com"
    assert (second._model, second._max_tokens) == ("gpt-backup", 8000)
    assert isinstance(second._client, SchemaAsResponseFormat)
    assert second._client.wrapped.base_url.host == "api.openai.com"  # outside AWS: needs the NAT
    assert second._client.wrapped.api_key == "sk-test"
    assert second._client.wrapped.max_retries == 0
    assert "sk-test" not in repr(settings)


def test_on_aws_the_fallback_can_be_foundry(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        **BEDROCK,
        fallback_provider="foundry",
        foundry_endpoint="https://example.services.ai.azure.com/anthropic",
        foundry_api_key="foundry-key",
    )

    llm = build_llm(settings)

    assert isinstance(llm, FallbackLLMClient)
    assert isinstance(llm._secondary, FoundryLLMClient)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"fallback_provider": "openai"}, "UW_OPENAI_API_KEY and UW_FALLBACK_MODEL"),
        ({"fallback_provider": "openai", "openai_api_key": "sk-test"}, "UW_FALLBACK_MODEL"),
        ({"fallback_provider": "foundry"}, "UW_FOUNDRY_ENDPOINT and UW_FOUNDRY_API_KEY"),
        ({"fallback_provider": "bedrock"}, "UW_FALLBACK_PROVIDER must be one of openai, foundry"),
    ],
)
def test_a_half_configured_external_fallback_is_an_error_not_a_silent_skip(
    tmp_path: Path, overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        build_llm(_settings(tmp_path, **BEDROCK, **overrides))


def test_without_a_fallback_model_the_client_is_not_wrapped(tmp_path: Path) -> None:
    assert isinstance(build_llm(_settings(tmp_path)), OpenAILLMClient)


async def test_when_the_primary_is_unavailable_the_fallback_answers_and_is_recorded(
    tmp_path: Path,
) -> None:
    primary = FakeLLM([LLMTimeoutError("primary timed out")], model="primary-model")
    secondary = FakeLLM(
        [EXPLANATION], usage=TokenUsage(input_tokens=500, output_tokens=700), model="backup-model"
    )

    result, location = await run_risk(
        _settings(tmp_path), llm=FallbackLLMClient(primary, secondary)
    )

    assert (result.fallback, result.model) == (True, "backup-model")
    assert (result.base_score, result.assessment.tier) == (920, RiskTier.SEVERE)
    assert result.usage == TokenUsage(input_tokens=500, output_tokens=700)
    assert json.loads(Path(location).read_text())["fallback"] is True
    line = summary_line(result, location)
    assert "model=backup-model" in line and "fallback=true" in line


async def test_a_normal_run_records_that_the_primary_answered(tmp_path: Path) -> None:
    primary, secondary = _fake(), FakeLLM([], model="backup-model")

    result, location = await run_risk(
        _settings(tmp_path), llm=FallbackLLMClient(primary, secondary)
    )

    assert (result.fallback, result.model) == (False, "fake-model")
    assert secondary.calls == []
    assert "fallback=false" in summary_line(result, location)


async def test_an_unusable_primary_answer_does_not_fail_over(tmp_path: Path) -> None:
    # The fallback is for an unavailable model. A bad answer means the model is up.
    primary = FakeLLM([LLMSchemaError("model answered in prose")])
    secondary = FakeLLM([EXPLANATION], model="backup-model")

    with pytest.raises(LLMSchemaError):
        await run_risk(_settings(tmp_path), llm=FallbackLLMClient(primary, secondary))

    assert secondary.calls == []


def test_simulating_an_outage_puts_a_down_primary_in_front_of_the_fallback(
    tmp_path: Path,
) -> None:
    llm = build_llm(
        _settings(tmp_path, ollama_fallback_model="gpt-oss:20b", simulate_primary_down=True)
    )

    assert isinstance(llm, FallbackLLMClient)
    assert isinstance(llm._primary, OutageLLM)
    assert isinstance(llm._secondary, OpenAILLMClient)
    assert llm._secondary._model == "gpt-oss:20b"


def test_simulating_an_outage_without_a_fallback_model_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="UW_SIMULATE_PRIMARY_DOWN needs a fallback"):
        build_llm(_settings(tmp_path, simulate_primary_down=True))


def test_fallback_settings_are_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UW_FALLBACK_PROVIDER", "openai")
    monkeypatch.setenv("UW_OLLAMA_FALLBACK_MODEL", "gpt-oss:20b")
    monkeypatch.setenv("UW_SIMULATE_PRIMARY_DOWN", "true")

    settings = RiskRunSettings(_env_file=None)

    assert settings.fallback_provider == "openai"
    assert settings.ollama_fallback_model == "gpt-oss:20b"
    assert settings.simulate_primary_down is True


# --- Bedrock: the schema goes as a response format, not as a function tool ---------------------


class RecordingChat:
    """Stands in for the Bedrock connection: records each request and answers with JSON text."""

    def __init__(self, content: str) -> None:
        self.requests: list[dict[str, Any]] = []
        self._content = content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **request: Any) -> Any:
        self.requests.append(request)
        message = SimpleNamespace(content=self._content, tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=message)],
            usage=SimpleNamespace(prompt_tokens=613, completion_tokens=556),
        )


async def test_on_bedrock_the_existing_client_gets_its_structured_answer_without_a_tool() -> None:
    # GPT-6.1 Sol on Bedrock answers HTTP 400 to a function tool on the chat completions route.
    connection = RecordingChat(json.dumps(EXPLANATION))
    llm = OpenAILLMClient(
        client=SchemaAsResponseFormat(connection),  # type: ignore[arg-type]
        model="us.openai.gpt-6.1-sol",
        max_tokens=4096,
    )

    result = await llm.structured(
        system="Explain the score.", prompt="<scored_case>", output_model=RiskExplanation
    )

    assert result.parsed == RiskExplanation.model_validate(EXPLANATION)
    assert result.usage == TokenUsage(input_tokens=613, output_tokens=556)
    (request,) = connection.requests
    assert "tools" not in request and "tool_choice" not in request
    assert request["model"] == "us.openai.gpt-6.1-sol"
    assert request["max_completion_tokens"] == 4096
    response_format = request["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"] == strict_schema(
        RiskExplanation.model_json_schema()
    )
    system, user = request["messages"]
    assert system["content"].startswith("Explain the score.")
    assert "tool" not in system["content"] and "JSON object" in system["content"]
    assert user == {"role": "user", "content": "<scored_case>"}


async def test_a_bedrock_call_without_a_tool_is_passed_through_unchanged() -> None:
    connection = RecordingChat("plain text")
    llm = OpenAILLMClient(
        client=SchemaAsResponseFormat(connection),  # type: ignore[arg-type]
        model="m",
    )

    result = await llm.complete(system="s", prompt="p")

    assert result.text == "plain text"
    (request,) = connection.requests
    assert "response_format" not in request
    assert request["messages"][0] == {"role": "system", "content": "s"}


def test_the_strict_schema_requires_every_field_and_keeps_optional_ones_nullable() -> None:
    schema = strict_schema(RiskExplanation.model_json_schema())

    assert schema["required"] == ["factors", "summary", "adjustment"]
    assert schema["additionalProperties"] is False
    assert {"type": "null"} in schema["properties"]["adjustment"]["anyOf"]
    assert schema["$defs"]["FactorNote"]["required"] == ["factor", "explanation"]
    assert "default" not in json.dumps(schema)


def test_the_strict_schema_treats_field_names_as_names_not_keywords() -> None:
    schema = {
        "type": "object",
        "properties": {"default": {"type": "string", "default": "x"}, "tags": {"type": "array"}},
    }

    assert strict_schema(schema) == {
        "type": "object",
        "properties": {"default": {"type": "string"}, "tags": {"type": "array"}},
        "required": ["default", "tags"],
        "additionalProperties": False,
    }


async def test_the_meter_passes_text_calls_through_and_adds_up_usage() -> None:
    meter = runner._MeteredLLM(FakeLLM(["first", "second"], model="fake-model"))

    first = await meter.complete(system="s", prompt="p")
    await meter.complete(system="s", prompt="p")

    assert first.text == "first"
    assert meter.model == "fake-model"
    assert meter.usage == TokenUsage(input_tokens=200, output_tokens=100)


# --- the command ------------------------------------------------------------------------------


def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **overrides: str) -> None:
    values = {
        "UW_LLM_PROVIDER": "ollama",
        "UW_OLLAMA_MODEL": "gpt-oss:20b",
        "UW_RISK_INPUT_URI": str(FIXTURE),
        "UW_RISK_OUTPUT_URI": str(tmp_path / "risk_results"),
        **overrides,
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def test_main_prints_one_summary_line_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _env(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "build_llm", lambda settings: _fake())

    runner.main()  # returning normally is exit code 0

    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1
    assert out[0].startswith("risk_run ok application=APP-SEVERE-MULTI-HAZARD provider=ollama ")
    assert "base_score=920 base_tier=SEVERE score=920 tier=SEVERE adjustment=+0" in out[0]
    assert "tokens_in=1400 tokens_out=2100" in out[0]
    (written,) = (tmp_path / "risk_results").iterdir()
    assert out[0].endswith(f"result={written}")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"UW_LLM_PROVIDER": "foundry"}, "UW_LLM_PROVIDER"),
        ({"UW_LLM_MAX_TOKENS": "plenty"}, "llm_max_tokens"),
    ],
)
def test_main_exits_two_on_a_configuration_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    overrides: dict[str, str],
    message: str,
) -> None:
    _env(monkeypatch, tmp_path, **overrides)

    with pytest.raises(SystemExit) as stopped:
        runner.main()

    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "risk_run config error" in captured.err and message in captured.err


def test_main_exits_one_and_reports_spent_tokens_when_the_answer_is_cut_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _env(monkeypatch, tmp_path)
    cut_off = LLMTruncatedError(
        "output hit max tokens and is incomplete",
        usage=TokenUsage(input_tokens=1400, output_tokens=4096),
    )
    monkeypatch.setattr(runner, "build_llm", lambda settings: FakeLLM([cut_off]))

    with pytest.raises(SystemExit) as stopped:
        runner.main()

    assert stopped.value.code == 1
    err = capsys.readouterr().err
    assert "risk_run failed: LLMTruncatedError" in err
    assert "raise UW_LLM_MAX_TOKENS" in err and "tokens_in=1400 tokens_out=4096" in err
    assert not (tmp_path / "risk_results").exists()


def test_main_exits_one_when_the_model_does_not_return_the_structured_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _env(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "build_llm", lambda settings: FakeLLM([{"factors": "prose"}]))

    with pytest.raises(SystemExit) as stopped:
        runner.main()

    assert stopped.value.code == 1
    err = capsys.readouterr().err
    assert "risk_run failed: LLMSchemaError" in err and "UW_LLM_MAX_TOKENS" not in err


@pytest.mark.parametrize("content", [None, "{}"])
def test_main_exits_one_when_the_input_is_missing_or_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    content: str | None,
) -> None:
    target = tmp_path / "input.json"
    if content is not None:
        target.write_text(content)
    _env(monkeypatch, tmp_path, UW_RISK_INPUT_URI=str(target))
    monkeypatch.setattr(runner, "build_llm", lambda settings: _fake())

    with pytest.raises(SystemExit) as stopped:
        runner.main()

    assert stopped.value.code == 1
    assert "risk_run failed" in capsys.readouterr().err
