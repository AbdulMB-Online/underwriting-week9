"""Real-Postgres fixtures: a throwaway database migrated with Alembic, truncated per test."""

from collections.abc import AsyncIterator, Iterator

import psycopg
import pytest
import pytest_asyncio
from psycopg import sql
from sqlalchemy import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from underwriting.config import Settings
from underwriting.db.engine import make_engine, make_session_factory
from underwriting.db.migrations import upgrade
from underwriting.db.repository import CaseRepository

TEST_DB = "underwriting_test"


@pytest.fixture(scope="session")
def test_db_url() -> Iterator[str]:
    """Create `underwriting_test` next to the dev database and migrate it to head."""
    base = make_url(Settings(_env_file=None).database_url)
    admin_dsn = base.set(drivername="postgresql", database="postgres").render_as_string(
        hide_password=False
    )
    with psycopg.connect(admin_dsn, autocommit=True) as admin:
        admin.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(TEST_DB))
        )
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(TEST_DB)))
    url = base.set(database=TEST_DB).render_as_string(hide_password=False)
    upgrade(url)
    yield url


@pytest_asyncio.fixture
async def engine(test_db_url: str) -> AsyncIterator[AsyncEngine]:
    eng = make_engine(test_db_url)
    yield eng
    async with eng.begin() as conn:
        await conn.exec_driver_sql(
            "TRUNCATE trace_spans, decisions, provider_responses, cases RESTART IDENTITY CASCADE"
        )
    await eng.dispose()


@pytest.fixture
def session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return make_session_factory(engine)


@pytest.fixture
def repo(session_factory: async_sessionmaker[AsyncSession]) -> CaseRepository:
    return CaseRepository(session_factory)
