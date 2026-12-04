"""Production wiring: `uvicorn underwriting.api.server:create --factory`.

Needs Postgres and UW_FOUNDRY_*. Vendor lookups go to the in-process mock vendor app.
"""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from fastapi import FastAPI

from mock_vendors.app import create_app as create_vendor_app
from underwriting.api.app import Services, build_app
from underwriting.config import Settings, export_langsmith_env
from underwriting.db.checkpointer import open_checkpointer
from underwriting.db.engine import make_engine, make_session_factory
from underwriting.db.repository import CaseRepository
from underwriting.llm import FoundryLLMClient
from underwriting.pipeline import build_graph
from underwriting.providers import VendorClients
from underwriting.tracing import PostgresSpanSink, Tracer


def create() -> FastAPI:
    export_langsmith_env()
    settings = Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Open the resources for this app's lifetime and hand them to the routes."""
        async with AsyncExitStack() as stack:
            engine = make_engine(settings.database_url)
            stack.push_async_callback(engine.dispose)
            sessions = make_session_factory(engine)
            sink = PostgresSpanSink(sessions)
            saver = await stack.enter_async_context(open_checkpointer(settings.database_url))
            http = await stack.enter_async_context(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=create_vendor_app()),
                    base_url="http://vendors",
                )
            )
            graph = build_graph(
                llm=FoundryLLMClient.from_settings(settings),
                providers=VendorClients(http),
                tracer=Tracer(sink),
                checkpointer=saver,
            )
            app.state.services = Services(repo=CaseRepository(sessions), graph=graph, sink=sink)
            yield

    return build_app(lifespan=lifespan)
