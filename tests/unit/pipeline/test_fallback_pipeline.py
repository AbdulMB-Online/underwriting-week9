"""SAN-61: a case completes on the fallback model, visibly; both providers down still escalates."""

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from mock_vendors.app import create_app
from tests.pipeline_data import ENRICHMENT_OUT, INTAKE_OUT, RAW, RECOMMENDATION_OUT, RISK_OUT
from underwriting.llm import (
    FakeLLM,
    FallbackLLMClient,
    LLMSchemaError,
    LLMTimeoutError,
    TokenUsage,
)
from underwriting.models import CaseState, CaseStatus
from underwriting.pipeline import RetryPolicy, build_graph, run_pipeline
from underwriting.providers import VendorClients
from underwriting.tracing import InMemorySpanSink, Tracer

LLM_AGENTS = {"intake_agent", "enrichment_agent", "risk_scoring_agent", "recommendation_agent"}
HAPPY = [INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT]


class Sleeps:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def _graph(llm: FallbackLLMClient | FakeLLM, sink: InMemorySpanSink, sleeps: Sleeps):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://v")
    return build_graph(
        llm=llm,
        providers=VendorClients(http, max_attempts=1, retry_backoff_s=0),
        tracer=Tracer(sink),
        checkpointer=InMemorySaver(),
        retry=RetryPolicy(max_attempts=3, base_delay_s=0.5, sleep=sleeps),
    )


def _case() -> CaseState:
    return CaseState(application_id=RAW.application_id, raw_application=RAW)


@pytest.fixture
def sink() -> InMemorySpanSink:
    return InMemorySpanSink()


@pytest.fixture
def sleeps() -> Sleeps:
    return Sleeps()


async def test_primary_down_case_completes_on_the_fallback_and_says_so(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    primary = FakeLLM([LLMTimeoutError("foundry down")], model="primary-m")
    secondary = FakeLLM(list(HAPPY), model="fallback-m")
    llm = FallbackLLMClient(primary, secondary, failure_threshold=1)
    case = _case()

    done = await run_pipeline(_graph(llm, sink, sleeps), case)

    assert done.status is CaseStatus.DECIDED
    assert done.decision is not None  # the outcome itself is unchanged: no forced referral
    assert done.fallback_models == ["fallback-m"]
    spans = [s for s in await sink.spans_for_case(case.case_id) if s.agent_name in LLM_AGENTS]
    assert {s.agent_name for s in spans} == LLM_AGENTS
    assert all((s.model, s.fallback) == ("fallback-m", True) for s in spans)
    assert sleeps.delays == []  # failover is not a retry


async def test_healthy_primary_leaves_no_fallback_trace(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    primary = FakeLLM(list(HAPPY), model="primary-m")
    llm = FallbackLLMClient(primary, FakeLLM([], model="fallback-m"))
    case = _case()

    done = await run_pipeline(_graph(llm, sink, sleeps), case)

    assert done.status is CaseStatus.DECIDED
    assert done.fallback_models == []
    spans = [s for s in await sink.spans_for_case(case.case_id) if s.agent_name in LLM_AGENTS]
    assert all((s.model, s.fallback) == ("primary-m", False) for s in spans)


async def test_both_providers_down_retries_three_times_then_escalates(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    primary = FakeLLM([LLMTimeoutError("foundry down")], model="primary-m")
    secondary = FakeLLM([LLMTimeoutError("openai down")] * 3, model="fallback-m")
    llm = FallbackLLMClient(primary, secondary, failure_threshold=1)
    case = _case()

    done = await run_pipeline(_graph(llm, sink, sleeps), case)

    assert done.status is CaseStatus.ESCALATED
    assert done.decision is None  # no silent decision
    assert done.escalation_reason is not None
    assert "intake_agent failed after 3 attempts" in done.escalation_reason
    assert "openai down" in done.escalation_reason  # the secondary's error is the one raised
    assert sleeps.delays == [0.5, 1.0]
    assert done.fallback_models == []


async def test_fallback_answering_unusably_is_still_attributed_and_the_case_says_so(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    primary = FakeLLM([LLMTimeoutError("foundry down")], model="primary-m")
    spent = TokenUsage(input_tokens=500, output_tokens=60)
    bad = [LLMSchemaError("bad json", usage=spent) for _ in range(3)]
    for error in bad:
        error.model = "fallback-m"
    secondary = FakeLLM(bad, model="fallback-m")
    llm = FallbackLLMClient(primary, secondary, failure_threshold=1)
    case = _case()

    done = await run_pipeline(_graph(llm, sink, sleeps), case)

    assert done.status is CaseStatus.ESCALATED
    assert done.fallback_models == ["fallback-m"]  # tokens went to the fallback: say so
    spans = [s for s in await sink.spans_for_case(case.case_id) if s.agent_name in LLM_AGENTS]
    assert len(spans) == 3
    assert all((s.model, s.fallback) == ("fallback-m", True) for s in spans)
