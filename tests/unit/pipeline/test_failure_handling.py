"""Part 5: per-node retry with backoff, then escalate to a human. No crash, no silent answer.

Faults are injected per (agent, application) by `FaultInjector`, before the agent runs, so a test
can fail a node a chosen number of times. Backoff sleeps are recorded, never waited for.
"""

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from mock_vendors.app import create_app
from tests.pipeline_data import ENRICHMENT_OUT, INTAKE_OUT, RAW, RECOMMENDATION_OUT, RISK_OUT
from underwriting.llm import FakeLLM
from underwriting.llm.errors import LLMTimeoutError, LLMTruncatedError
from underwriting.models import CaseState, CaseStatus
from underwriting.models.decision import DecisionOutcome
from underwriting.pipeline import FaultInjector, RetryPolicy, build_graph, run_pipeline
from underwriting.providers import VendorClients
from underwriting.tracing import InMemorySpanSink, SpanStatus, Tracer

RISK = "risk_scoring_agent"


class Sleeps:
    """Stands in for asyncio.sleep: records the requested backoff delays."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


@pytest.fixture
def sink() -> InMemorySpanSink:
    return InMemorySpanSink()


@pytest.fixture
def sleeps() -> Sleeps:
    return Sleeps()


def _graph(
    llm: FakeLLM, sink: InMemorySpanSink, sleeps: Sleeps, faults: FaultInjector | None = None
):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://v")
    return build_graph(
        llm=llm,
        providers=VendorClients(http, max_attempts=1, retry_backoff_s=0),
        tracer=Tracer(sink),
        checkpointer=InMemorySaver(),
        retry=RetryPolicy(max_attempts=3, base_delay_s=0.5, sleep=sleeps),
        faults=faults,
    )


def _case() -> CaseState:
    return CaseState(application_id=RAW.application_id, raw_application=RAW)


def _risk_timeout(times: int) -> FaultInjector:
    faults = FaultInjector()
    faults.fail(
        RISK,
        application_id=RAW.application_id,
        error=LLMTimeoutError("risk scoring timed out after 30s"),
        times=times,
    )
    return faults


def test_the_default_policy_matches_the_documented_backoff() -> None:
    policy = RetryPolicy()  # what build_graph and run_cases use

    assert policy.max_attempts == 3
    assert [policy.delay_before(n) for n in (2, 3)] == [0.5, 1.0]  # design.md section 6


async def test_retry_policy_backs_off_exponentially() -> None:
    policy = RetryPolicy(max_attempts=4, base_delay_s=0.5)

    assert [policy.delay_before(n) for n in (2, 3, 4)] == [0.5, 1.0, 2.0]


async def test_risk_timeout_is_retried_three_times_with_backoff_then_escalated(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RISK_OUT, RISK_OUT])
    case = _case()

    done = await run_pipeline(_graph(llm, sink, sleeps, _risk_timeout(times=3)), case)

    risk_spans = [s for s in await sink.spans_for_case(case.case_id) if s.agent_name == RISK]
    assert [(s.attempt, s.status) for s in risk_spans] == [(n, SpanStatus.ERROR) for n in (1, 2, 3)]
    assert all("LLMTimeoutError" in (s.error or "") for s in risk_spans)
    assert sleeps.delays == [0.5, 1.0]  # between attempts only, not after the last one
    assert done.status is CaseStatus.ESCALATED


async def test_escalation_issues_no_decision_and_says_why(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT])
    case = _case()

    done = await run_pipeline(_graph(llm, sink, sleeps, _risk_timeout(times=3)), case)

    assert done.decision is None
    assert done.risk is None
    assert done.escalation_reason is not None
    assert RISK in done.escalation_reason
    assert "3 attempts" in done.escalation_reason
    assert "timed out" in done.escalation_reason
    assert len(llm.calls) == 2  # the recommendation agent never ran


async def test_earlier_agent_results_are_preserved_on_escalation(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT])
    graph = _graph(llm, sink, sleeps, _risk_timeout(times=3))
    case = _case()

    done = await run_pipeline(graph, case)

    assert done.intake is not None and done.intake.application.property.address.state == "OH"
    assert done.enrichment is not None and done.enrichment.flood_zone == "X"
    stored = CaseState.model_validate(
        (await graph.aget_state({"configurable": {"thread_id": str(case.case_id)}})).values
    )
    assert stored == done  # the checkpoint holds the escalated case, not the pre-failure state


async def test_escalation_is_a_traced_step(sink: InMemorySpanSink, sleeps: Sleeps) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT])
    case = _case()

    await run_pipeline(_graph(llm, sink, sleeps, _risk_timeout(times=3)), case)

    spans = await sink.spans_for_case(case.case_id)
    assert [(s.agent_name, s.attempt) for s in spans] == [
        ("intake_agent", 1),
        ("enrichment_agent", 1),
        (RISK, 1),
        (RISK, 2),
        (RISK, 3),
        ("escalate_to_human", 1),
    ]
    assert spans[-1].status is SpanStatus.OK


async def test_recovery_case_fails_once_then_succeeds(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT])
    case = _case()

    done = await run_pipeline(_graph(llm, sink, sleeps, _risk_timeout(times=1)), case)

    assert done.status is CaseStatus.DECIDED
    assert done.escalation_reason is None
    assert done.decision is not None and done.decision.outcome is DecisionOutcome.APPROVE
    risk_spans = [s for s in await sink.spans_for_case(case.case_id) if s.agent_name == RISK]
    assert [(s.attempt, s.status) for s in risk_spans] == [
        (1, SpanStatus.ERROR),
        (2, SpanStatus.OK),
    ]
    assert sleeps.delays == [0.5]


async def test_the_fault_only_hits_its_own_application(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    faults = FaultInjector()
    faults.fail(RISK, application_id="APP-SOMEONE-ELSE", error=LLMTimeoutError("x"), times=3)
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT])

    done = await run_pipeline(_graph(llm, sink, sleeps, faults), _case())

    assert done.status is CaseStatus.DECIDED
    assert sleeps.delays == []


async def test_malformed_model_output_is_retried_then_escalated(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    bad = {"unexpected": "shape"}
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, bad, bad, bad])
    case = _case()

    done = await run_pipeline(_graph(llm, sink, sleeps), case)

    assert done.status is CaseStatus.ESCALATED
    assert done.escalation_reason is not None and "LLMSchemaError" in done.escalation_reason
    assert done.decision is None
    risk_spans = [s for s in await sink.spans_for_case(case.case_id) if s.agent_name == RISK]
    assert len(risk_spans) == 3
    assert sleeps.delays == [0.5, 1.0]


async def test_a_non_retryable_error_escalates_without_retrying(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, LLMTruncatedError("hit max_tokens")])
    case = _case()

    done = await run_pipeline(_graph(llm, sink, sleeps), case)

    assert done.status is CaseStatus.ESCALATED
    assert sleeps.delays == []
    risk_spans = [s for s in await sink.spans_for_case(case.case_id) if s.agent_name == RISK]
    assert [s.attempt for s in risk_spans] == [1]


async def test_an_unexpected_exception_escalates_instead_of_crashing(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    llm = FakeLLM([INTAKE_OUT, RuntimeError("boom")])

    done = await run_pipeline(_graph(llm, sink, sleeps), _case())

    assert done.status is CaseStatus.ESCALATED
    assert done.escalation_reason is not None and "RuntimeError" in done.escalation_reason
    assert done.intake is not None
    assert sleeps.delays == []  # not a known-transient error: no retry


@pytest.mark.parametrize(
    "agent", ["intake_agent", "enrichment_agent", RISK, "recommendation_agent"]
)
async def test_every_node_escalates_when_it_keeps_failing(
    agent: str, sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    faults = FaultInjector()
    faults.fail(agent, application_id=RAW.application_id, error=LLMTimeoutError("t"), times=3)
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT])

    done = await run_pipeline(_graph(llm, sink, sleeps, faults), _case())

    assert done.status is CaseStatus.ESCALATED
    assert done.decision is None
    assert done.escalation_reason is not None and agent in done.escalation_reason


async def test_a_finished_escalated_case_is_not_rerun(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT])
    graph = _graph(llm, sink, sleeps, _risk_timeout(times=3))
    case = _case()
    first = await run_pipeline(graph, case)
    spans_before = len(await sink.spans_for_case(case.case_id))

    again = await run_pipeline(graph, case)

    assert again == first
    assert len(await sink.spans_for_case(case.case_id)) == spans_before


async def test_refer_human_is_a_decision_not_an_escalation(
    sink: InMemorySpanSink, sleeps: Sleeps
) -> None:
    refer = {**RECOMMENDATION_OUT, "outcome": "REFER_HUMAN"}
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, refer])

    done = await run_pipeline(_graph(llm, sink, sleeps), _case())

    assert done.status is CaseStatus.DECIDED
    assert done.decision is not None and done.decision.outcome is DecisionOutcome.REFER_HUMAN
    assert done.escalation_reason is None
