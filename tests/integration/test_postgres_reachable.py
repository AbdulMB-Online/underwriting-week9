import socket
from urllib.parse import urlparse

import pytest

from underwriting.config import Settings

pytestmark = pytest.mark.integration


def test_postgres_accepts_tcp_connections() -> None:
    """The compose Postgres service is up and reachable at UW_DATABASE_URL."""
    url = urlparse(Settings(_env_file=None).database_url)
    assert url.hostname is not None
    with socket.create_connection((url.hostname, url.port or 5432), timeout=5):
        pass
