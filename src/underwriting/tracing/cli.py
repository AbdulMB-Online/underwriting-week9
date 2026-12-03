"""`python -m underwriting.tracing <case_id>`: print the trace of one case."""

import argparse
import asyncio
import sys
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from underwriting.config import Settings
from underwriting.db.engine import make_engine, make_session_factory
from underwriting.db.repository import CaseRepository
from underwriting.tracing.render import render_trace
from underwriting.tracing.sinks import PostgresSpanSink


class CaseNotFoundError(LookupError):
    pass


async def _show(case_id: UUID) -> str:
    engine = make_engine(Settings().database_url)
    try:
        sessions = make_session_factory(engine)
        if await CaseRepository(sessions).get_case(case_id) is None:
            raise CaseNotFoundError(
                f"case {case_id} not found. Pass a case_id, not an application_id."
            )
        spans = await PostgresSpanSink(sessions).spans_for_case(case_id)
    finally:
        await engine.dispose()
    return render_trace(case_id, spans)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m underwriting.tracing")
    parser.add_argument("case_id", type=UUID, help="case_id (not application_id)")
    case_id = parser.parse_args(argv).case_id
    try:
        print(asyncio.run(_show(case_id)), end="")
    except CaseNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    except (SQLAlchemyError, OSError, ValidationError) as exc:
        reason = " ".join(str(exc).split())[:200]
        print(f"error: database unavailable or not set up ({reason})", file=sys.stderr)
        raise SystemExit(1) from None
