"""The requirements matrix must cover every W8 brief item and point at real files (SAN-60)."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "docs" / "requirements_matrix.md"
README = ROOT / "README.md"

DELIVERABLES = 8
RUBRIC_POINTS = [8, 15, 15, 15, 8, 12, 17, 10]
PARTS = 6


def _section(title: str) -> list[list[str]]:
    """Rows (cells) of the first table under the '## <title>' heading."""
    text = MATRIX.read_text(encoding="utf-8")
    match = re.search(rf"^## {re.escape(title)}\s*$(.*?)(?=^## |\Z)", text, re.S | re.M)
    assert match, f"section '{title}' missing from requirements_matrix.md"
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in match.group(1).splitlines()
        if line.startswith("|")
    ]
    return [r for r in rows[2:] if any(r)]  # drop header and separator


def test_matrix_exists() -> None:
    assert MATRIX.is_file()


@pytest.mark.parametrize(
    ("title", "expected_rows"),
    [
        ("Parts 1-6", PARTS),
        ("Deliverables", DELIVERABLES),
        ("Rubric", len(RUBRIC_POINTS)),
    ],
)
def test_section_has_one_row_per_brief_item(title: str, expected_rows: int) -> None:
    assert len(_section(title)) == expected_rows


@pytest.mark.parametrize("title", ["Parts 1-6", "Deliverables", "Rubric"])
def test_every_row_names_a_ticket_a_test_or_check_and_an_artifact(title: str) -> None:
    for row in _section(title):
        assert len(row) >= 5, row
        assert re.search(r"SAN-\d+", row[2]), f"no ticket in {row}"
        assert row[3], f"no test/check in {row}"
        assert row[4], f"no artifact in {row}"


def test_rubric_points_match_the_brief_and_total_100() -> None:
    points = [int(row[1]) for row in _section("Rubric")]
    assert points == RUBRIC_POINTS
    assert sum(points) == 100


def test_extra_tickets_are_marked_as_beyond_the_brief() -> None:
    rows = _section("Beyond the brief")
    text = " ".join(" ".join(r) for r in rows)
    assert "SAN-61" in text
    assert "SAN-62" in text
    assert "SAN-59" in text


def test_every_referenced_path_exists() -> None:
    text = MATRIX.read_text(encoding="utf-8")
    paths = set(re.findall(r"`([\w./-]+\.(?:py|md|yaml|yml|txt|pdf|json|toml))(?:::\w+)?`", text))
    assert paths, "matrix references no files"
    missing = sorted(p for p in paths if not (ROOT / p).exists())
    assert not missing, f"matrix points at missing files: {missing}"


def test_matrix_lists_the_pdf_screenshot_order() -> None:
    text = MATRIX.read_text(encoding="utf-8")
    for label in ["2a", "2b", "2c", "2d", "2e", "5a", "5b", "5c", "7a", "7b"]:
        assert re.search(rf"\b{label}\b", text), f"screenshot {label} not listed"


def test_readme_status_is_final_and_links_the_matrix() -> None:
    readme = README.read_text(encoding="utf-8")
    assert "docs/requirements_matrix.md" in readme
    assert "Status: scaffold" not in readme
    assert "Planned (added in later tickets)" not in readme
