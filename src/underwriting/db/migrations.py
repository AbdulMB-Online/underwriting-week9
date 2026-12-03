"""Run Alembic migrations programmatically (tests, app start-up).

`upgrade` is synchronous and blocks while it runs. From async code (e.g. a FastAPI
lifespan) call it as `await asyncio.to_thread(upgrade, url)`.
"""

from pathlib import Path

from alembic import command
from alembic.config import Config

SCRIPT_LOCATION = Path(__file__).parent / "alembic"


def _config(url: str) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(SCRIPT_LOCATION))
    cfg.attributes["url"] = url
    return cfg


def upgrade(url: str, revision: str = "head") -> None:
    command.upgrade(_config(url), revision)
