"""LangGraph Postgres checkpointer. case_id is the thread_id: one history per case."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import make_url


def thread_config(case_id: UUID) -> dict[str, Any]:
    return {"configurable": {"thread_id": str(case_id)}}


@asynccontextmanager
async def open_checkpointer(database_url: str) -> AsyncGenerator[AsyncPostgresSaver]:
    """Open a saver on the same database, creating its tables on first use."""
    conninfo = (
        make_url(database_url).set(drivername="postgresql").render_as_string(hide_password=False)
    )
    async with AsyncPostgresSaver.from_conn_string(conninfo) as saver:
        await saver.setup()
        yield saver
