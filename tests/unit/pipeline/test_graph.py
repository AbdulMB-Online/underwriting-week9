"""Two-node pipeline (intake -> enrichment): handoff through shared state, traced per node.

FakeLLM + the mock vendor app over ASGI + in-memory spans: no DB, no network.
"""

import httpx
import pytest

from mock_vendors.app import create_app
from underwriting.llm import FakeLLM
from underwriting.models import CaseState, CaseStatus, RawApplication
from underwriting.pipeline import build_graph, run_pipeline
from underwriting.providers import VendorClients
from underwriting.tracing import InMemorySpanSink, SpanStatus, Tracer

RAW = RawApplication(
    application_id="APP-UNDISCLOSED-CLAIM",
    structured={
        "applicant": {"full_name": "  jordan RIVERA "},
        "property": {
            "address": {
                "street": "412 maple ridge dr.",
                "city": "columbus",
                "state": "Ohio",
                "zip_code": "43215",
            },
            "year_built": 2005,
            "square_feet": 2100,
            "roof_age_years": 6,
        },
        "coverage": {"dwelling_limit": 380000, "deductible": 1000},
    },
)

INTAKE_OUT = {
    "application": {
        "application_id": "APP-UNDISCLOSED-CLAIM",
        "applicant": {"full_name": "Jordan Rivera"},
        "property": {
            "address": {
                "street": "412 Maple Ridge Dr",
                "city": "Columbus",
                "state": "OH",
                "zip_code": "43215",
            },
            "year_built": 2005,
            "square_feet": 2100,
            "roof_age_years": 6,
        },
        "coverage": {"dwelling_limit": 380000, "deductible": 1000},
    },
    "completeness": 1.0,
    "issues": [],
}
ENRICHMENT_OUT = {
    "discrepancies": [
        {
            "field": "claims",
            "self_reported": "none",
            "vendor_value": "2023 WATER $31,000",
            "resolution": "Undisclosed vendor claim; refer.",
        }
    ]
}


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
    assert enrichment_span.started_at >= intake_span.started_at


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
