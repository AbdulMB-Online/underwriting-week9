"""Pipeline state survives in Postgres: checkpoint per node, readable by a fresh graph."""

import httpx
import pytest
from langgraph.checkpoint.serde import jsonplus
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from mock_vendors.app import create_app
from tests.pipeline_data import ENRICHMENT_OUT, INTAKE_OUT, RAW, RECOMMENDATION_OUT, RISK_OUT
from underwriting.db.checkpointer import open_checkpointer, thread_config
from underwriting.llm import FakeLLM
from underwriting.models import CaseState, CaseStatus
from underwriting.pipeline import build_graph, run_pipeline
from underwriting.providers import VendorClients
from underwriting.tracing import PostgresSpanSink, Tracer

pytestmark = pytest.mark.integration


def _graph(saver, session_factory: async_sessionmaker[AsyncSession]):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://v")
    return build_graph(
        llm=FakeLLM([INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT]),
        providers=VendorClients(http, max_attempts=1, retry_backoff_s=0),
        tracer=Tracer(PostgresSpanSink(session_factory)),
        checkpointer=saver,
    )


async def test_checkpoint_is_written_and_readable_by_a_fresh_graph(
    test_db_url: str, session_factory: async_sessionmaker[AsyncSession], repo
) -> None:
    case = await repo.create_case(RAW.application_id, RAW)

    async with open_checkpointer(test_db_url) as saver:
        await run_pipeline(_graph(saver, session_factory), case)

    async with open_checkpointer(test_db_url) as saver:
        snapshot = await _graph(saver, session_factory).aget_state(thread_config(case.case_id))
        restored = CaseState.model_validate(snapshot.values)
        history = [
            s
            async for s in _graph(saver, session_factory).aget_state_history(
                thread_config(case.case_id)
            )
        ]

    assert restored.case_id == case.case_id
    assert restored.status is CaseStatus.DECIDED
    assert restored.intake is not None and restored.enrichment is not None
    assert restored.risk is not None and restored.decision is not None
    assert len(history) >= 5  # input, then after each of the four nodes
    spans = await PostgresSpanSink(session_factory).spans_for_case(case.case_id)
    assert [s.agent_name for s in spans] == [
        "intake_agent",
        "enrichment_agent",
        "risk_scoring_agent",
        "recommendation_agent",
    ]


async def test_checkpoint_types_are_allowlisted_for_msgpack(
    test_db_url: str,
    session_factory: async_sessionmaker[AsyncSession],
    repo,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LangGraph will block unregistered checkpoint types; ours must be allowed explicitly."""
    # LangGraph logs each unregistered type once per process; reset so test order is irrelevant
    monkeypatch.setattr(jsonplus, "_warned_unregistered_types", set())
    case = await repo.create_case(RAW.application_id, RAW)

    with caplog.at_level("WARNING", logger="langgraph.checkpoint.serde.jsonplus"):
        async with open_checkpointer(test_db_url) as saver:
            graph = _graph(saver, session_factory)
            await run_pipeline(graph, case)
            await graph.aget_state(thread_config(case.case_id))

    assert "unregistered type" not in caplog.text
