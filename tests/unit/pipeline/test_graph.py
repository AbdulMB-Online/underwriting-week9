"""Two-node pipeline (intake -> enrichment): handoff through shared state, traced per node.

FakeLLM + the mock vendor app over ASGI + in-memory spans: no DB, no network.
"""

from datetime import timedelta

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from mock_vendors.app import create_app
from tests.pipeline_data import ENRICHMENT_OUT, INTAKE_OUT, RAW
from underwriting.llm import FakeLLM
from underwriting.models import CaseState, CaseStatus
from underwriting.pipeline import build_graph, run_pipeline
from underwriting.providers import VendorClients
from underwriting.tracing import InMemorySpanSink, SpanStatus, Tracer


@pytest.fixture
def sink() -> InMemorySpanSink:
    return InMemorySpanSink()


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM([INTAKE_OUT, ENRICHMENT_OUT])


@pytest.fixture
def graph(llm: FakeLLM, sink: InMemorySpanSink):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://v")
    providers = VendorClients(http, max_attempts=1, retry_backoff_s=0)
    return build_graph(llm=llm, providers=providers, tracer=Tracer(sink))


def _case() -> CaseState:
    return CaseState(application_id=RAW.application_id, raw_application=RAW)


async def test_runs_intake_then_enrichment_into_the_shared_case(graph) -> None:
    case = await run_pipeline(graph, _case())

    assert case.status is CaseStatus.ENRICHED
    assert case.intake is not None and case.intake.application.property.address.state == "OH"
    assert case.enrichment is not None
    assert case.enrichment.flood_zone == "X"
    assert [d.field for d in case.enrichment.discrepancies] == ["claims"]


async def test_enrichment_receives_the_normalized_application_from_intake(
    graph, llm: FakeLLM
) -> None:
    await run_pipeline(graph, _case())

    intake_call, enrichment_call = llm.calls
    assert "columbus" in intake_call.prompt  # intake saw the raw, messy input
    assert "Columbus" in enrichment_call.prompt  # enrichment saw intake's normalized output
    assert "columbus" not in enrichment_call.prompt


async def test_trace_shows_the_handoff(graph, sink: InMemorySpanSink) -> None:
    case = await run_pipeline(graph, _case())

    intake_span, enrichment_span = await sink.spans_for_case(case.case_id)
    assert (intake_span.agent_name, enrichment_span.agent_name) == (
        "intake_agent",
        "enrichment_agent",
    )
    assert intake_span.status is enrichment_span.status is SpanStatus.OK
    # the handoff: enrichment's recorded input is exactly intake's recorded output application
    assert enrichment_span.input == intake_span.output["application"]
    assert intake_span.input["application_id"] == "APP-UNDISCLOSED-CLAIM"
    assert intake_span.input_tokens > 0 and enrichment_span.output_tokens > 0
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
    resumed = await run_pipeline(graph, case)

    assert resumed.status is CaseStatus.ENRICHED
    assert len(llm.calls) == 3  # intake once, enrichment twice: intake was not paid for again
    names = [s.agent_name for s in await sink.spans_for_case(case.case_id)]
    assert names == ["intake_agent", "enrichment_agent", "enrichment_agent"]


async def test_rerunning_a_finished_case_returns_it_without_doing_the_work_again(
    llm: FakeLLM, sink: InMemorySpanSink
) -> None:
    graph = _resumable(llm, sink)
    case = _case()
    first = await run_pipeline(graph, case)

    again = await run_pipeline(graph, case)

    assert again == first
    assert len(llm.calls) == 2
    assert len(await sink.spans_for_case(case.case_id)) == 2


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
