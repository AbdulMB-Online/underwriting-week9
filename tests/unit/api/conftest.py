"""API unit-test wiring: the real routes over an in-memory repo, span sink and FakeLLM pipeline."""

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
import pytest
from underwriting.api.auth import AuthConfig

from mock_vendors.app import create_app as create_vendor_app
from tests.api_helpers import login, make_auth_config
from tests.pipeline_data import ENRICHMENT_OUT, INTAKE_OUT, RAW, RECOMMENDATION_OUT, RISK_OUT
from tests.unit.api.fakes import InMemoryCaseRepository
from underwriting.api import create_app
from underwriting.llm import FakeLLM
from underwriting.models import CaseState, CaseStatus, DecisionOutcome
from underwriting.pipeline import build_graph, run_pipeline
from underwriting.providers import VendorClients
from underwriting.tracing import InMemorySpanSink, Tracer

FULL_RUN = [INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT]
APPLICATION = RAW.model_dump(mode="json")

Client = Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]]


@pytest.fixture
def auth_config() -> AuthConfig:
    return make_auth_config()


@pytest.fixture
def repo() -> InMemoryCaseRepository:
    return InMemoryCaseRepository()


@pytest.fixture
def sink() -> InMemorySpanSink:
    return InMemorySpanSink()


@pytest.fixture
def client(repo: InMemoryCaseRepository, sink: InMemorySpanSink, auth_config: AuthConfig) -> Client:
    """`async with client(user="applicant") as http:` is an HTTP client on the API.

    `user` logs in first (None leaves it anonymous); `script` is the FakeLLM script (one full
    run by default); other keyword arguments go to `create_app`.
    """

    @asynccontextmanager
    async def make(
        script: list[Any] | None = None, *, user: str | None = None, **app_kwargs: Any
    ) -> AsyncIterator[httpx.AsyncClient]:
        vendors = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_vendor_app()), base_url="http://vendors"
        )
        graph = build_graph(
            llm=FakeLLM(FULL_RUN if script is None else script),
            providers=VendorClients(vendors, max_attempts=1, retry_backoff_s=0),
            tracer=Tracer(sink),
        )
        app_kwargs.setdefault("auth", auth_config)
        app = create_app(repo=repo, graph=graph, sink=sink, **app_kwargs)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://api"
        ) as http:
            if user is not None:
                await login(http, user)
            yield http
        await vendors.aclose()

    return make


@pytest.fixture
async def decided_case(sink: InMemorySpanSink) -> CaseState:
    """A real pipeline run (APPROVE) to derive other case shapes from."""
    vendors = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_vendor_app()), base_url="http://vendors"
    )
    graph = build_graph(
        llm=FakeLLM(FULL_RUN),
        providers=VendorClients(vendors, max_attempts=1, retry_backoff_s=0),
        tracer=Tracer(sink),
    )
    case = await run_pipeline(
        graph, CaseState(application_id=RAW.application_id, raw_application=RAW)
    )
    await vendors.aclose()
    assert case.status is CaseStatus.DECIDED
    return case


def derive(
    decided: CaseState,
    *,
    outcome: DecisionOutcome | None = None,
    escalated: str | None = None,
    owner: str | None = "applicant",
    application_id: str | None = None,
    created_at: datetime | None = None,
    **changes: Any,
) -> CaseState:
    """A fresh case (new id) shaped like `decided`, with the outcome/owner/time changed."""
    update: dict[str, Any] = {
        "case_id": uuid4(),
        "submitted_by": owner,
        "created_at": created_at or datetime.now(UTC),
        **changes,
    }
    if application_id is not None:
        update["application_id"] = application_id
        update["raw_application"] = decided.raw_application.model_copy(
            update={"application_id": application_id}
        )
    if escalated is not None:
        update.update(status=CaseStatus.ESCALATED, escalation_reason=escalated, decision=None)
    elif outcome is not None:
        assert decided.decision is not None
        update["decision"] = decided.decision.model_copy(
            update={
                "outcome": outcome,
                "adverse_action_codes": ["AA-01"] if outcome is DecisionOutcome.DENY else [],
            }
        )
    return decided.model_copy(update=update)
