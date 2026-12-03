"""Four-node pipeline (intake -> enrichment -> risk -> recommendation): shared state, traced.

FakeLLM + the mock vendor app over ASGI + in-memory spans: no DB, no network.
"""

from copy import deepcopy
from datetime import timedelta
from uuid import uuid4

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from mock_vendors.app import create_app
from tests.pipeline_data import ENRICHMENT_OUT, INTAKE_OUT, RAW, RECOMMENDATION_OUT, RISK_OUT
from underwriting.llm import FakeLLM
from underwriting.models import CaseState, CaseStatus
from underwriting.models.decision import DecisionOutcome
from underwriting.models.risk import RiskTier
from underwriting.pipeline import build_graph, run_pipeline
from underwriting.providers import VendorClients
from underwriting.tracing import InMemorySpanSink, SpanStatus, Tracer


@pytest.fixture
def sink() -> InMemorySpanSink:
    return InMemorySpanSink()


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT])


@pytest.fixture
def graph(llm: FakeLLM, sink: InMemorySpanSink):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://v")
    providers = VendorClients(http, max_attempts=1, retry_backoff_s=0)
    return build_graph(llm=llm, providers=providers, tracer=Tracer(sink))


def _case() -> CaseState:
    return CaseState(application_id=RAW.application_id, raw_application=RAW)


async def test_runs_all_four_agents_into_the_shared_case(graph) -> None:
    case = await run_pipeline(graph, _case())

    assert case.status is CaseStatus.DECIDED
    assert case.intake is not None and case.intake.application.property.address.state == "OH"
    assert case.enrichment is not None
    assert case.enrichment.flood_zone == "X"
    assert [d.field for d in case.enrichment.discrepancies] == ["claims"]
    assert case.risk is not None
    assert case.risk.adjustment is None
    # scorecard v1.0.0: prior_claims 100 + undisclosed_claims 80, every other factor 0
    assert case.risk.score == 180
    assert case.risk.tier is RiskTier.LOW
    assert [t.code for t in case.risk.referral_triggers] == ["UNDISCLOSED_CLAIM"]
    assert case.risk.explanation == RISK_OUT["summary"]
    assert case.decision is not None
    assert case.decision.outcome is DecisionOutcome.APPROVE
    assert case.decision.conditions == RECOMMENDATION_OUT["conditions"]
    assert case.decision.guardrail_override is False


async def test_enrichment_receives_the_normalized_application_from_intake(
    graph, llm: FakeLLM
) -> None:
    await run_pipeline(graph, _case())

    intake_call, enrichment_call, *_rest = llm.calls
    assert "columbus" in intake_call.prompt  # intake saw the raw, messy input
    assert "Columbus" in enrichment_call.prompt  # enrichment saw intake's normalized output
    assert "columbus" not in enrichment_call.prompt


async def test_recommendation_receives_intake_enrichment_and_risk_results(
    graph, llm: FakeLLM
) -> None:
    await run_pipeline(graph, _case())

    recommendation_call = llm.calls[3]
    assert "risk_score: 180 (LOW)" in recommendation_call.prompt
    assert "UNDISCLOSED_CLAIM" in recommendation_call.prompt  # risk's referral trigger
    assert "intake_completeness: 1.00" in recommendation_call.prompt  # intake's result


async def test_trace_shows_the_handoff(graph, sink: InMemorySpanSink) -> None:
    case = await run_pipeline(graph, _case())

    intake_span, enrichment_span, risk_span, rec_span = await sink.spans_for_case(case.case_id)
    assert [s.agent_name for s in (intake_span, enrichment_span, risk_span, rec_span)] == [
        "intake_agent",
        "enrichment_agent",
        "risk_scoring_agent",
        "recommendation_agent",
    ]
    assert (
        intake_span.status
        is enrichment_span.status
        is risk_span.status
        is rec_span.status
        is SpanStatus.OK
    )
    # the handoff: enrichment's recorded input is exactly intake's recorded output application
    assert enrichment_span.input == intake_span.output["application"]
    assert intake_span.input["application_id"] == "APP-UNDISCLOSED-CLAIM"
    assert intake_span.input_tokens > 0 and enrichment_span.output_tokens > 0
    # the second handoff: risk's recorded input is intake's application plus enrichment's profile
    assert risk_span.input == {
        "application": intake_span.output["application"],
        "enrichment": enrichment_span.output,
    }
    assert risk_span.output["score"] == case.risk.score  # type: ignore[union-attr]
    assert risk_span.input_tokens > 0 and risk_span.output_tokens > 0
    # the third handoff: recommendation's recorded input is risk's recorded output plus the
    # intake result and enrichment profile
    assert rec_span.input["risk"] == risk_span.output
    assert rec_span.input["enrichment"] == enrichment_span.output
    assert rec_span.output["outcome"] == "APPROVE"
    assert rec_span.input_tokens > 0 and rec_span.output_tokens > 0
    assert rec_span.started_at >= risk_span.started_at + timedelta(
        milliseconds=risk_span.duration_ms - 1
    )
    assert risk_span.started_at >= enrichment_span.started_at + timedelta(
        milliseconds=enrichment_span.duration_ms - 1
    )
    # enrichment started only after intake had finished (1 ms slack for duration rounding)
    assert enrichment_span.started_at >= intake_span.started_at + timedelta(
        milliseconds=intake_span.duration_ms - 1
    )


async def test_a_failing_node_leaves_a_failed_span_and_no_later_node_runs(
    llm: FakeLLM, sink: InMemorySpanSink
) -> None:
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://v")
    broken = FakeLLM([RuntimeError("model down")])
    graph = build_graph(
        llm=broken,
        providers=VendorClients(http, max_attempts=1, retry_backoff_s=0),
        tracer=Tracer(sink),
    )
    case = _case()

    with pytest.raises(RuntimeError, match="model down"):
        await run_pipeline(graph, case)

    [span] = await sink.spans_for_case(case.case_id)
    assert (span.agent_name, span.status) == ("intake_agent", SpanStatus.ERROR)


def _resumable(llm: FakeLLM, sink: InMemorySpanSink):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://v")
    return build_graph(
        llm=llm,
        providers=VendorClients(http, max_attempts=1, retry_backoff_s=0),
        tracer=Tracer(sink),
        checkpointer=InMemorySaver(),
    )


async def test_retry_after_a_failed_node_resumes_without_rerunning_intake(
    sink: InMemorySpanSink,
) -> None:
    llm = FakeLLM([INTAKE_OUT, RuntimeError("model down")])
    graph = _resumable(llm, sink)
    case = _case()
    with pytest.raises(RuntimeError, match="model down"):
        await run_pipeline(graph, case)

    llm.push(ENRICHMENT_OUT)
    llm.push(RISK_OUT)
    llm.push(RECOMMENDATION_OUT)
    resumed = await run_pipeline(graph, case)

    assert resumed.status is CaseStatus.DECIDED
    assert len(llm.calls) == 5  # intake once, enrichment twice, risk once, recommendation once
    names = [s.agent_name for s in await sink.spans_for_case(case.case_id)]
    assert names == [
        "intake_agent",
        "enrichment_agent",
        "enrichment_agent",
        "risk_scoring_agent",
        "recommendation_agent",
    ]


async def test_rerunning_a_finished_case_returns_it_without_doing_the_work_again(
    llm: FakeLLM, sink: InMemorySpanSink
) -> None:
    graph = _resumable(llm, sink)
    case = _case()
    first = await run_pipeline(graph, case)

    again = await run_pipeline(graph, case)

    assert again == first
    assert len(llm.calls) == 4
    assert len(await sink.spans_for_case(case.case_id)) == 4


async def test_enrichment_without_intake_fails_inside_a_span(
    llm: FakeLLM, sink: InMemorySpanSink
) -> None:
    graph = _resumable(llm, sink)
    case = _case()
    config = {"configurable": {"thread_id": str(case.case_id)}}
    # a checkpoint that claims intake ran but carries no intake result
    await graph.aupdate_state(config, case, as_node="intake")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="intake"):
        await run_pipeline(graph, case)

    [span] = await sink.spans_for_case(case.case_id)
    assert (span.agent_name, span.status) == ("enrichment_agent", SpanStatus.ERROR)


async def test_a_risk_failure_keeps_earlier_results_and_resumes_at_risk(
    sink: InMemorySpanSink,
) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RuntimeError("model down")])
    graph = _resumable(llm, sink)
    case = _case()
    with pytest.raises(RuntimeError, match="model down"):
        await run_pipeline(graph, case)

    stored = CaseState.model_validate(
        (await graph.aget_state({"configurable": {"thread_id": str(case.case_id)}})).values
    )
    assert stored.status is CaseStatus.ENRICHED
    assert stored.intake is not None and stored.enrichment is not None and stored.risk is None

    llm.push(RISK_OUT)
    llm.push(RECOMMENDATION_OUT)
    resumed = await run_pipeline(graph, case)

    assert resumed.status is CaseStatus.DECIDED
    assert len(llm.calls) == 5  # the risk call was repeated, then recommendation ran once
    spans = await sink.spans_for_case(case.case_id)
    assert [(s.agent_name, s.status) for s in spans][-3:] == [
        ("risk_scoring_agent", SpanStatus.ERROR),
        ("risk_scoring_agent", SpanStatus.OK),
        ("recommendation_agent", SpanStatus.OK),
    ]


async def test_risk_without_enrichment_fails_inside_a_span(
    llm: FakeLLM, sink: InMemorySpanSink
) -> None:
    graph = _resumable(llm, sink)
    case = _case()
    config = {"configurable": {"thread_id": str(case.case_id)}}
    # a checkpoint that claims enrichment ran but carries neither intake nor enrichment
    await graph.aupdate_state(config, case, as_node="enrichment")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="enrichment"):
        await run_pipeline(graph, case)

    [span] = await sink.spans_for_case(case.case_id)
    assert (span.agent_name, span.status) == ("risk_scoring_agent", SpanStatus.ERROR)


async def test_a_recommendation_failure_keeps_earlier_results_and_resumes_at_recommendation(
    sink: InMemorySpanSink,
) -> None:
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RuntimeError("model down")])
    graph = _resumable(llm, sink)
    case = _case()
    with pytest.raises(RuntimeError, match="model down"):
        await run_pipeline(graph, case)

    stored = CaseState.model_validate(
        (await graph.aget_state({"configurable": {"thread_id": str(case.case_id)}})).values
    )
    assert stored.status is CaseStatus.SCORED
    assert stored.risk is not None and stored.decision is None

    llm.push(RECOMMENDATION_OUT)
    resumed = await run_pipeline(graph, case)

    assert resumed.status is CaseStatus.DECIDED
    assert len(llm.calls) == 5  # only the recommendation call was repeated


async def _scored_case(sink: InMemorySpanSink) -> CaseState:
    """A real case that stopped after risk scoring, for seeding checkpoints with gaps."""
    llm = FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT])
    done = await run_pipeline(_resumable(llm, sink), _case())
    return done.model_copy(update={"decision": None, "status": CaseStatus.SCORED})


@pytest.mark.parametrize(
    ("missing", "status", "message"),
    [
        ("intake", CaseStatus.RECEIVED, "recommendation is missing the intake result"),
        ("enrichment", CaseStatus.INTAKE_DONE, "recommendation is missing the enrichment result"),
        ("risk", CaseStatus.ENRICHED, "recommendation is missing the risk result"),
    ],
)
async def test_recommendation_names_the_missing_result_and_fails_inside_a_span(
    llm: FakeLLM, sink: InMemorySpanSink, missing: str, status: CaseStatus, message: str
) -> None:
    graph = _resumable(llm, sink)
    base = await _scored_case(InMemorySpanSink())
    case = base.model_copy(update={missing: None, "status": status, "case_id": uuid4()})
    config = {"configurable": {"thread_id": str(case.case_id)}}
    # a checkpoint that claims risk ran but lacks exactly one earlier result (the status is the
    # highest one CaseState accepts without that section)
    await graph.aupdate_state(config, case, as_node="risk")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=message):
        await run_pipeline(graph, case)

    [span] = await sink.spans_for_case(case.case_id)
    assert (span.agent_name, span.status) == ("recommendation_agent", SpanStatus.ERROR)
    assert len(llm.calls) == 0  # the agent was never called with a missing input


async def test_guardrail_overrides_an_approve_through_the_graph(sink: InMemorySpanSink) -> None:
    vacant = deepcopy(INTAKE_OUT)
    vacant["application"]["property"]["occupancy"] = "VACANT"  # scorecard hard stop
    llm = FakeLLM(
        [vacant, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT]
    )  # model still says APPROVE
    graph = _resumable(llm, sink)

    case = await run_pipeline(graph, _case())

    assert case.status is CaseStatus.DECIDED
    assert case.risk is not None
    assert "VACANT_OCCUPANCY" in [t.code for t in case.risk.referral_triggers if t.hard_stop]
    assert case.decision is not None
    assert case.decision.outcome is DecisionOutcome.REFER_HUMAN
    assert case.decision.guardrail_override is True
    assert case.decision.conditions == []  # the model's approval conditions are dropped
    *_, rec_span = await sink.spans_for_case(case.case_id)
    assert rec_span.output["outcome"] == "REFER_HUMAN"  # the trace records the final decision
