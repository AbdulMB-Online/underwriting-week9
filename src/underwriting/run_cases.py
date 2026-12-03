"""Run mock scenarios through the live pipeline and save one trace file per application.

python -m underwriting.run_cases approve refer deny --out docs/traces
"""

import argparse
import asyncio
import sys
from pathlib import Path

import httpx

from mock_vendors.app import create_app
from mock_vendors.scenarios import Scenario, load_scenarios
from underwriting.config import Settings, export_langsmith_env
from underwriting.db.checkpointer import open_checkpointer
from underwriting.db.engine import make_engine, make_session_factory
from underwriting.db.repository import CaseRepository
from underwriting.llm import FoundryLLMClient, LLMClient
from underwriting.models import CaseState, RawApplication
from underwriting.pipeline import build_graph, run_pipeline
from underwriting.providers import VendorClients
from underwriting.tracing import PostgresSpanSink, SpanRecord, Tracer, render_trace

_MAX_ERROR_CHARS = 500
SCENARIO_ALIASES = {"approve": "clean_approve", "refer": "old_roof", "deny": "severe_multi_hazard"}


class UnknownScenarioError(ValueError):
    pass


def resolve_scenarios(names: list[str], scenarios: dict[str, Scenario]) -> list[Scenario]:
    picked: list[Scenario] = []
    for name in names:
        key = SCENARIO_ALIASES.get(name, name)
        if key not in scenarios:
            valid = ", ".join([*SCENARIO_ALIASES, *sorted(scenarios)])
            raise UnknownScenarioError(f"unknown scenario {name!r}; choose from: {valid}")
        picked.append(scenarios[key])
    return picked


def outcome_of(case: CaseState) -> str:
    if case.decision is not None:
        return case.decision.outcome.value
    return case.status.value


def write_trace_file(
    out_dir: Path,
    scenario: Scenario,
    case: CaseState,
    spans: list[SpanRecord],
    *,
    outcome: str,
    error: str | None = None,
) -> Path:
    """One file per application. `outcome="ERROR"` (with `error`) marks a run that crashed;
    its file still holds the spans recorded before the crash."""
    result = "MATCH" if outcome == scenario.expected_outcome else "MISMATCH"
    header = [
        f"Application: {scenario.application_id}  ({scenario.key})",
        f"Scenario:    {scenario.description}",
        f"case_id:  {case.case_id}",
        f"expected: {scenario.expected_outcome}",
        f"actual:   {outcome}",
        f"result:   {result}",
    ]
    if error:
        header.append(f"error:    {error}")
    header.append("")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{scenario.application_id}.txt"
    path.write_text(
        "\n".join(header) + render_trace(case.case_id, spans, full=True), encoding="utf-8"
    )
    return path


def _error_text(exc: Exception) -> str:
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    return text if len(text) <= _MAX_ERROR_CHARS else text[: _MAX_ERROR_CHARS - 1] + "…"


async def run_scenarios(
    scenarios: list[Scenario],
    out_dir: Path,
    settings: Settings,
    *,
    llm: LLMClient | None = None,
) -> bool:
    """Run each scenario (live Foundry unless `llm` is given) and write its trace file.

    A scenario that crashes is recorded as ERROR with the spans it got to; the rest still run.
    True only when every actual outcome matched the expected one.
    """
    llm = llm or FoundryLLMClient.from_settings(settings)
    engine = make_engine(settings.database_url)
    sessions = make_session_factory(engine)
    sink = PostgresSpanSink(sessions)
    repo = CaseRepository(sessions)
    all_match = True
    try:
        async with (
            open_checkpointer(settings.database_url) as saver,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app()), base_url="http://vendors"
            ) as http,
        ):
            graph = build_graph(
                llm=llm, providers=VendorClients(http), tracer=Tracer(sink), checkpointer=saver
            )
            for scenario in scenarios:
                case: CaseState | None = None
                done: CaseState | None = None
                error: str | None = None
                try:
                    raw = RawApplication.model_validate(scenario.application)
                    case = await repo.create_case(scenario.application_id, raw)
                    done = await run_pipeline(graph, case)
                    outcome = outcome_of(done)
                except Exception as exc:
                    done, outcome, error = case, "ERROR", _error_text(exc)
                ok = outcome == scenario.expected_outcome
                all_match &= ok
                if done is None:  # failed before a case existed: nothing to trace
                    print(f"ERR  {scenario.key}: {error}")
                    continue
                spans = await sink.spans_for_case(done.case_id)
                path = write_trace_file(
                    out_dir, scenario, done, spans, outcome=outcome, error=error
                )
                print(f"{'ok  ' if ok else 'DIFF'} {scenario.key}: {outcome} -> {path}")
    finally:
        await engine.dispose()
    return all_match


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m underwriting.run_cases")
    parser.add_argument("scenarios", nargs="*", default=list(SCENARIO_ALIASES))
    parser.add_argument("--out", type=Path, default=Path("docs/traces"))
    args = parser.parse_args(argv)
    export_langsmith_env()
    try:
        picked = resolve_scenarios(args.scenarios, load_scenarios())
    except UnknownScenarioError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    if not asyncio.run(run_scenarios(picked, args.out, Settings())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
