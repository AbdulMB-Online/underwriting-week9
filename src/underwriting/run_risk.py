"""Run `risk_scoring_agent` once on one saved input and write one result file (Week 9 lab).

    python -m underwriting.run_risk

Everything is read from the environment (see `.env.example`). The input is the saved output of
intake and enrichment. Input and output locations are local paths or `s3://` URIs, and the model
is reached through Bedrock (`UW_LLM_PROVIDER=bedrock`) or a local Ollama (`ollama`): the agent,
prompt, scorecard and client class are the same in both.

The pipeline's retry, tracing and checkpointing are bypassed on purpose: one agent runs one step.
Exit code 0 on success, 1 when the run fails, 2 when the configuration is wrong.
"""

import asyncio
import re
import sys
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import openai
from openai.providers import bedrock
from pydantic import AliasChoices, BaseModel, Field, ValidationError
from pydantic_settings import SettingsConfigDict

from underwriting import storage
from underwriting.agents.risk import risk_scoring_agent
from underwriting.config import Settings
from underwriting.llm import (
    FallbackLLMClient,
    FoundryLLMClient,
    LLMClient,
    LLMError,
    LLMTruncatedError,
    OpenAILLMClient,
    OutageLLM,
    StructuredResult,
    TextResult,
    TokenUsage,
)
from underwriting.models.base import Contract
from underwriting.models.enrichment import EnrichedProfile
from underwriting.models.intake import NormalizedApplication
from underwriting.models.risk import RiskAssessment, RiskTier
from underwriting.scorecard import load_scorecard

if TYPE_CHECKING:
    from mypy_boto3_s3.client import S3Client

PROVIDERS = ("bedrock", "ollama")
_UNSAFE_IN_FILE_NAME = re.compile(r"[^A-Za-z0-9._-]")


class ConfigError(Exception):
    """A setting is missing or wrong: nothing was run."""


class RiskInputError(Exception):
    """The input file is not a saved intake + enrichment result."""


class RiskRunSettings(Settings):
    """The existing settings plus what this runner needs. `Settings` itself is not edited."""

    model_config = SettingsConfigDict(populate_by_name=True)

    llm_provider: str | None = None
    bedrock_model_id: str | None = None
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str | None = None
    # Fallback when the primary model is unavailable. On AWS it is an external provider, reached
    # through a NAT gateway, configured with the pipeline's existing fallback settings
    # (UW_OPENAI_API_KEY and UW_FALLBACK_MODEL, or UW_FOUNDRY_*). On-prem it is a second local
    # model: an on-prem run never calls an external provider.
    fallback_provider: str | None = None  # "openai" or "foundry"
    ollama_fallback_model: str | None = None
    # Demo only: treat the primary model as down so the fallback answers.
    simulate_primary_down: bool = False
    risk_input_uri: str | None = None
    risk_output_uri: str | None = None
    # No UW_ prefix: these are the standard AWS names, which ECS also sets inside the task.
    aws_region: str | None = Field(
        default=None, validation_alias=AliasChoices("AWS_REGION", "AWS_DEFAULT_REGION")
    )


class RiskInput(Contract):
    """What `risk_scoring_agent` takes: the outputs of intake and enrichment."""

    application: NormalizedApplication
    enrichment: EnrichedProfile


class RiskRunResult(Contract):
    """The result file. `base_score` is the scorecard alone, before any model adjustment."""

    application_id: str
    provider: str
    model: str
    fallback: bool = False  # True when the fallback model answered, not the primary
    input_uri: str
    started_at: datetime
    duration_ms: int
    usage: TokenUsage
    base_score: int
    base_tier: RiskTier
    assessment: RiskAssessment


class _MeteredLLM:
    """Passes calls through and keeps the token counts and model name the agent does not return."""

    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self.usage = TokenUsage()
        self.model = ""
        self.fallback = False

    async def complete(self, *, system: str, prompt: str) -> TextResult:
        result = await self._inner.complete(system=system, prompt=prompt)
        self.usage += result.usage
        self.model, self.fallback = result.model, result.fallback
        return result

    async def structured[T: BaseModel](
        self, *, system: str, prompt: str, output_model: type[T]
    ) -> StructuredResult[T]:
        result = await self._inner.structured(
            system=system, prompt=prompt, output_model=output_model
        )
        self.usage += result.usage
        self.model, self.fallback = result.model, result.fallback
        return result


def strict_schema(node: Any) -> Any:
    """A JSON schema in the form strict structured output needs: every property required and no
    defaults. A field that was optional stays nullable, so the model writes null for it."""
    if isinstance(node, list):
        return [strict_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "default":
            continue
        if key in ("properties", "$defs") and isinstance(value, dict):
            # The keys here are field and type names, not schema keywords.
            out[key] = {name: strict_schema(sub) for name, sub in value.items()}
        else:
            out[key] = strict_schema(value)
    if isinstance(out.get("properties"), dict):
        out["required"] = list(out["properties"])
        out["additionalProperties"] = False
    return out


class SchemaAsResponseFormat:
    """Stands between the existing `OpenAILLMClient` and the model connection, on both paths.

    The client asks for its structured answer as one function tool. This adapter sends the same
    schema as a `response_format` instead, and the model answers with the JSON as text, which the
    client already parses. Calls without a tool pass through untouched.

    Bedrock: on the chat completions route GPT-6.1 Sol always reasons, and with reasoning on it
    rejects function tools (HTTP 400). It does accept the same schema as a `response_format`, on
    the same route, endpoint and IAM permission.

    Ollama: local models take the tool but fill it in the wrong shape (they do not follow the
    schema's `$ref` to a nested object). As a `response_format`, Ollama enforces the schema during
    generation, so the answer always has the right shape.
    """

    _TOOL_INSTRUCTION = re.compile(r"Respond only by calling the `\w+` tool\.")

    def __init__(self, client: openai.AsyncOpenAI) -> None:
        self.wrapped = client
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **request: Any) -> Any:
        tools = request.pop("tools", None)
        request.pop("tool_choice", None)
        if tools:
            function = tools[0]["function"]
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": function["name"],
                    "schema": strict_schema(function["parameters"]),
                    "strict": True,
                },
            }
            # The client's system prompt still tells the model to call the tool it no longer has.
            request["messages"] = [
                {
                    **message,
                    "content": self._TOOL_INSTRUCTION.sub(
                        "Respond only with the JSON object.", message["content"]
                    ),
                }
                if message.get("role") == "system"
                else message
                for message in request["messages"]
            ]
        return await self.wrapped.chat.completions.create(**request)


def _provider(settings: RiskRunSettings) -> str:
    if settings.llm_provider not in PROVIDERS:
        raise ConfigError(
            f"UW_LLM_PROVIDER must be one of {', '.join(PROVIDERS)}; got {settings.llm_provider!r}"
        )
    return settings.llm_provider


EXTERNAL_FALLBACKS = ("openai", "foundry")


def _external_fallback(settings: RiskRunSettings) -> LLMClient | None:
    """The backup LLM for the AWS run: a provider outside AWS, or None when not configured.

    It is outside AWS on purpose. A second Bedrock model would fail together with Bedrock; an
    external provider does not. The task reaches it through a NAT gateway, and its API key
    comes from the environment (Secrets Manager on ECS).
    """
    name = settings.fallback_provider
    if not name:
        return None
    if name == "openai":
        if settings.openai_api_key is None or not settings.fallback_model:
            raise ConfigError(
                "UW_FALLBACK_PROVIDER=openai needs UW_OPENAI_API_KEY and UW_FALLBACK_MODEL"
            )
        # Same adapter as the primary: the schema goes as a response_format, which also works
        # for models that reject function tools on the chat completions route.
        connection = SchemaAsResponseFormat(
            openai.AsyncOpenAI(
                api_key=settings.openai_api_key.get_secret_value(),
                timeout=settings.llm_timeout_seconds,
                max_retries=0,
            )
        )
        return OpenAILLMClient(
            client=connection, model=settings.fallback_model, max_tokens=settings.llm_max_tokens
        )
    if name == "foundry":
        try:
            return FoundryLLMClient.from_settings(settings)
        except LLMError as exc:
            raise ConfigError(f"UW_FALLBACK_PROVIDER=foundry: {exc}") from exc
    raise ConfigError(
        f"UW_FALLBACK_PROVIDER must be one of {', '.join(EXTERNAL_FALLBACKS)}; got {name!r}"
    )


def build_llm(settings: RiskRunSettings) -> LLMClient:
    """The repo's `OpenAILLMClient`, connected to Bedrock (AWS) or to Ollama (on-prem).

    With a fallback configured, the pipeline's existing `FallbackLLMClient` wraps the two: when
    the primary model times out, is throttled or is unreachable, the same call goes to the
    fallback. On AWS the fallback is an external provider; on-prem it is a second local model.
    """
    client: Any
    secondary: LLMClient | None
    if _provider(settings) == "bedrock":
        model = settings.bedrock_model_id
        if not model:
            raise ConfigError("UW_BEDROCK_MODEL_ID must be set (the inference profile ID)")
        try:
            # endpoint="runtime" is deliberate: the SDK default (mantle) needs a different IAM
            # permission and a different VPC endpoint. The AWS credential chain signs each
            # request (the task role on ECS), so there is no API key.
            client = SchemaAsResponseFormat(
                openai.AsyncOpenAI(
                    provider=bedrock(endpoint="runtime", region=settings.aws_region),
                    timeout=settings.llm_timeout_seconds,
                    max_retries=0,
                )
            )
        except openai.OpenAIError as exc:
            raise ConfigError(f"cannot set up the Bedrock connection: {exc}") from exc
        secondary = _external_fallback(settings)
    else:
        model = settings.ollama_model
        if not model:
            raise ConfigError("UW_OLLAMA_MODEL must be set (a local model with tool calling)")
        # Ollama ignores the key, but the SDK will not start without one.
        client = SchemaAsResponseFormat(
            openai.AsyncOpenAI(
                base_url=settings.ollama_base_url,
                api_key="ollama",
                timeout=settings.llm_timeout_seconds,
                max_retries=0,
            )
        )
        # A second model on the same local server. UW_FALLBACK_PROVIDER is ignored here, so an
        # on-prem run can never send data to an external provider.
        secondary = (
            OpenAILLMClient(
                client=client,
                model=settings.ollama_fallback_model,
                max_tokens=settings.llm_max_tokens,
            )
            if settings.ollama_fallback_model
            else None
        )
    primary: LLMClient = OpenAILLMClient(
        client=client, model=model, max_tokens=settings.llm_max_tokens
    )
    if settings.simulate_primary_down:
        if secondary is None:
            raise ConfigError("UW_SIMULATE_PRIMARY_DOWN needs a fallback to be configured")
        primary = OutageLLM()
    if secondary is None:
        return primary
    return FallbackLLMClient(primary, secondary)


def result_file_name(application_id: str, provider: str, started_at: datetime) -> str:
    """One file per run, so a rerun never replaces the evidence of an earlier one."""
    safe_id = _UNSAFE_IN_FILE_NAME.sub("_", application_id)
    return f"{safe_id}_{provider}_{started_at:%Y%m%dT%H%M%SZ}.json"


async def run_risk(
    settings: RiskRunSettings,
    *,
    llm: LLMClient | None = None,
    s3: "S3Client | None" = None,
) -> tuple[RiskRunResult, str]:
    """Score the input, write the result file, and return the result with where it was written.

    `llm` and `s3` are for tests; by default both are built from `settings`.
    """
    provider = _provider(settings)
    input_uri, output_uri = settings.risk_input_uri, settings.risk_output_uri
    if not input_uri:
        raise ConfigError("UW_RISK_INPUT_URI must be set (a local path or s3://BUCKET/KEY)")
    if not output_uri:
        raise ConfigError("UW_RISK_OUTPUT_URI must be set (a local folder or s3://BUCKET/PREFIX/)")
    meter = _MeteredLLM(llm or build_llm(settings))
    if s3 is None and (storage.is_s3(input_uri) or storage.is_s3(output_uri)):
        s3 = storage.s3_client(settings.aws_region)

    try:
        risk_input = RiskInput.model_validate_json(storage.read_text(input_uri, s3=s3))
    except ValidationError as exc:
        raise RiskInputError(f"{input_uri} is not a valid risk input: {exc}") from exc
    application, enrichment = risk_input.application, risk_input.enrichment

    card = load_scorecard()
    base_score = card.score(application, enrichment).base_score
    started_at = datetime.now(UTC)
    clock = time.perf_counter()
    assessment = await risk_scoring_agent(application, enrichment, meter, card)
    duration_ms = round((time.perf_counter() - clock) * 1000)

    result = RiskRunResult(
        application_id=application.application_id,
        provider=provider,
        model=meter.model,
        fallback=meter.fallback,
        input_uri=input_uri,
        started_at=started_at,
        duration_ms=duration_ms,
        usage=meter.usage,
        base_score=base_score,
        base_tier=card.tier_for(max(0, min(1000, base_score))),
        assessment=assessment,
    )
    location = storage.join(
        output_uri, result_file_name(application.application_id, provider, started_at)
    )
    storage.write_text(location, result.model_dump_json(indent=2) + "\n", s3=s3)
    return result, location


def summary_line(result: RiskRunResult, location: str) -> str:
    adjustment = result.assessment.adjustment
    return (
        f"risk_run ok application={result.application_id} provider={result.provider} "
        f"model={result.model} base_score={result.base_score} base_tier={result.base_tier.value} "
        f"score={result.assessment.score} tier={result.assessment.tier.value} "
        f"adjustment={adjustment.points if adjustment else 0:+d} "
        f"tokens_in={result.usage.input_tokens} tokens_out={result.usage.output_tokens} "
        f"duration_ms={result.duration_ms} fallback={str(result.fallback).lower()} "
        f"result={location}"
    )


def _one_line(exc: Exception) -> str:
    return " ".join(f"{type(exc).__name__}: {exc}".split())


def main() -> None:
    try:
        settings = RiskRunSettings()
        result, location = asyncio.run(run_risk(settings))
    except (ConfigError, ValidationError) as exc:
        print(f"risk_run config error: {_one_line(exc)}", file=sys.stderr)
        raise SystemExit(2) from None
    except LLMError as exc:
        detail = " (raise UW_LLM_MAX_TOKENS)" if isinstance(exc, LLMTruncatedError) else ""
        if exc.usage is not None:  # the model answered and was billed, but the answer was unusable
            detail += f" tokens_in={exc.usage.input_tokens} tokens_out={exc.usage.output_tokens}"
        print(f"risk_run failed: {_one_line(exc)}{detail}", file=sys.stderr)
        raise SystemExit(1) from None
    except (storage.StorageError, RiskInputError) as exc:
        print(f"risk_run failed: {_one_line(exc)}", file=sys.stderr)
        raise SystemExit(1) from None
    print(summary_line(result, location))


if __name__ == "__main__":
    main()
