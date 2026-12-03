"""CLI: clear one-line errors and exit codes, and bad id vs. untraced case."""

from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest

from underwriting.tracing.cli import main

pytestmark = pytest.mark.integration


@pytest.fixture
def cli_db(test_db_url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("UW_DATABASE_URL", test_db_url)
    yield test_db_url


def _psycopg_dsn(url: str) -> str:
    return url.replace("postgresql+psycopg://", "postgresql://")


def test_unknown_case_is_reported_as_not_found(cli_db: str, capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as exit_info:
        main([str(uuid4())])

    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert "not found" in err.lower()
    assert "case_id" in err  # hint: pass a case_id, not an application_id


def test_existing_case_without_spans_is_not_an_error(
    cli_db: str, capsys: pytest.CaptureFixture[str]
):
    case_id = uuid4()
    with psycopg.connect(_psycopg_dsn(cli_db), autocommit=True) as conn:
        conn.execute(
            "INSERT INTO cases (case_id, application_id, version, status, is_current,"
            " raw_application) VALUES (%s, 'APP-CLI', 1, 'RECEIVED', true, %s::jsonb)",
            (case_id, '{"application_id": "APP-CLI", "structured": {}, "notes": ""}'),
        )
        try:
            main([str(case_id)])
        finally:
            conn.execute("DELETE FROM cases WHERE case_id = %s", (case_id,))

    assert "no spans" in capsys.readouterr().out.lower()


def test_unreachable_database_prints_one_line_not_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setenv(
        "UW_DATABASE_URL", "postgresql+psycopg://u:p@127.0.0.1:1/none?connect_timeout=1"
    )
    with pytest.raises(SystemExit) as exit_info:
        main([str(uuid4())])

    assert exit_info.value.code == 1
    err = capsys.readouterr().err.strip()
    assert "database" in err.lower()
    assert "\n" not in err and "Traceback" not in err
