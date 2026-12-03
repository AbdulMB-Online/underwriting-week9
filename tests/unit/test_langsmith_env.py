"""LangSmith reads real environment variables, so LANGSMITH_* lines in .env must be exported."""

import os
from pathlib import Path

import pytest

from underwriting.config import export_langsmith_env
from underwriting.run_cases import main

NAMES = ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "OTHER_SECRET")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in NAMES:  # setenv then delenv so teardown restores the original state
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)


def _env_file(tmp_path: Path) -> Path:
    path = tmp_path / ".env"
    path.write_text(
        "UW_FOUNDRY_API_KEY=foundry-secret\n"
        "OTHER_SECRET=nope\n"
        "LANGSMITH_TRACING=true\n"
        "LANGSMITH_API_KEY=ls-key\n"
        "LANGSMITH_PROJECT=demo\n"
    )
    return path


def test_langsmith_lines_are_exported_to_the_environment(tmp_path: Path) -> None:
    export_langsmith_env(_env_file(tmp_path))

    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "ls-key"
    assert os.environ["LANGSMITH_PROJECT"] == "demo"


def test_nothing_else_in_the_file_is_exported(tmp_path: Path) -> None:
    export_langsmith_env(_env_file(tmp_path))

    assert "OTHER_SECRET" not in os.environ
    assert "UW_FOUNDRY_API_KEY" not in os.environ


def test_a_value_already_in_the_environment_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGSMITH_PROJECT", "from-the-shell")

    export_langsmith_env(_env_file(tmp_path))

    assert os.environ["LANGSMITH_PROJECT"] == "from-the-shell"


def test_a_missing_env_file_is_not_an_error(tmp_path: Path) -> None:
    export_langsmith_env(tmp_path / "absent.env")

    assert "LANGSMITH_API_KEY" not in os.environ


def test_the_runner_exports_langsmith_settings_before_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _env_file(tmp_path)
    monkeypatch.chdir(tmp_path)
    seen: dict[str, str | None] = {}

    async def fake_run(*_: object, **__: object) -> bool:
        seen["key"] = os.environ.get("LANGSMITH_API_KEY")
        return True

    monkeypatch.setattr("underwriting.run_cases.run_scenarios", fake_run)

    main(["approve", "--out", str(tmp_path / "out")])

    assert seen["key"] == "ls-key"
