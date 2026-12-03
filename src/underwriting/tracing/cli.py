"""`python -m underwriting.tracing <case_id>`: print the trace of one case."""

import argparse
import asyncio
from uuid import UUID

from underwriting.config import Settings
from underwriting.db.engine import make_engine, make_session_factory
from underwriting.tracing.render import render_trace
from underwriting.tracing.sinks import PostgresSpanSink


async def _show(case_id: UUID) -> str:
    engine = make_engine(Settings().database_url)
    try:
        spans = await PostgresSpanSink(make_session_factory(engine)).spans_for_case(case_id)
    finally:
        await engine.dispose()
    return render_trace(case_id, spans)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m underwriting.tracing")
    parser.add_argument("case_id", type=UUID, help="case_id (not application_id)")
    print(asyncio.run(_show(parser.parse_args(argv).case_id)), end="")
