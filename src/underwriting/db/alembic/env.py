"""Alembic environment. URL: `cfg.attributes["url"]` (programmatic) or UW_DATABASE_URL (CLI)."""

from alembic import context
from sqlalchemy import create_engine

from underwriting.config import Settings
from underwriting.db.tables import Base

target_metadata = Base.metadata


def _url() -> str:
    return context.config.attributes.get("url") or Settings().database_url


def run_migrations_offline() -> None:
    context.configure(
        url=_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_url())
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
