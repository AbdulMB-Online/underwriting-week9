"""LangGraph Postgres checkpointer. case_id is the thread_id: one history per case."""

import importlib
import inspect
import pkgutil
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from enum import Enum
from typing import Any
from uuid import UUID

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel
from sqlalchemy import make_url

import underwriting.models


def thread_config(case_id: UUID) -> dict[str, Any]:
    return {"configurable": {"thread_id": str(case_id)}}


def _checkpoint_types() -> list[type]:
    """Every model and enum in `underwriting.models`: the types a checkpoint may hold.

    Collected from the package so a newly added model is allowed without touching this file.
    """
    prefix = underwriting.models.__name__
    found: list[type] = []
    for info in pkgutil.iter_modules(underwriting.models.__path__):
        module = importlib.import_module(f"{prefix}.{info.name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and issubclass(cls, BaseModel | Enum):
                found.append(cls)
    return found


@asynccontextmanager
async def open_checkpointer(database_url: str) -> AsyncGenerator[AsyncPostgresSaver]:
    """Open a saver on the same database, creating its tables on first use."""
    conninfo = (
        make_url(database_url).set(drivername="postgresql").render_as_string(hide_password=False)
    )
    async with AsyncPostgresSaver.from_conn_string(
        conninfo, serde=JsonPlusSerializer(allowed_msgpack_modules=_checkpoint_types())
    ) as saver:
        await saver.setup()
        yield saver
