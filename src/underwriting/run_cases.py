"""Run mock scenarios through the live pipeline and save one trace file per application.

python -m underwriting.run_cases approve refer deny --out docs/traces
"""

import argparse
import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

from mock_vendors.app import create_app
from mock_vendors.scenarios import Scenario, load_scenarios
from underwriting.config import Settings, export_langsmith_env
from underwriting.db.checkpointer import open_checkpointer
from underwriting.db.engine import make_engine, make_session_factory
from underwriting.db.repository import CaseRepository
from underwriting.llm import (
    FallbackLLMClient,
    LLMClient,
    LLMError,
    LLMTimeoutError,
    OpenAILLMClient,
    OutageLLM,
    build_llm,
)
from underwriting.models import CaseState, CaseStatus, RawApplication
from underwriting.pipeline import FaultInjector, RetryPolicy, build_graph, run_pipeline
from underwriting.providers import VendorClients
from underwriting.tracing import PostgresSpanSink, SpanRecord, Tracer, render_trace

_MAX_ERROR_CHARS = 500
SCENARIO_ALIASES = {"approve": "clean_approve", "refer": "old_roof", "deny": "severe_multi_hazard"}


AGENT_NAMES = ("intake_agent", "enrichment_agent", "risk_scoring_agent", "recommendation_agent")
DEFAULT_FAULT_TIMES = 3
_FINISHED = (CaseStatus.DECIDED, CaseStatus.ESCALATED)


class UnknownScenarioError(ValueError):
    pass


@dataclass(frozen=True)
class InjectedFault:
    """Make `agent` raise a timeout `times` times on every scenario of the run (Part 5 demo)."""

    agent: str
    times: int = DEFAULT_FAULT_TIMES


def parse_inject_fault(spec: str) -> InjectedFault:
    """Parse `AGENT[:TIMES]`, e.g. `risk_scoring_agent:3`."""
    agent, _, count = spec.partition(":")
    hint = f"--inject-fault expects AGENT[:TIMES] with AGENT one of {', '.join(AGENT_NAMES)}"
    if agent not in AGENT_NAMES:
        raise ValueError(f"{hint}; got {spec!r}")
    if not count:
        return InjectedFault(agent)
    if not count.isdecimal() or int(count) < 1:
        raise ValueError(f"{hint}; TIMES must be a positive whole number, got {count!r}")
    return InjectedFault(agent, int(count))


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
    expected: str | None = None,
    fault_note: str | None = None,
) -> Path:
    """One file per application. `outcome="ERROR"` (with `error`) marks a run that crashed;
    its file still holds the spans recorded before the crash."""
    expected = expected or scenario.expected_outcome
    result = "MATCH" if outcome == expected else "MISMATCH"
    header = [
        f"Application: {scenario.application_id}  ({scenario.key})",
        f"Scenario:    {scenario.description}",
        f"case_id:  {case.case_id}",
        f"expected: {expected}",
        f"actual:   {outcome}",
        f"result:   {result}",
    ]
    if case.fallback_models:
        header.append(f"fallback: {', '.join(case.fallback_models)}")
    if fault_note:
        header.append(f"fault:    {fault_note}")
    if error:
        header.append(f"error:    {error}")
    header.append("")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{scenario.application_id}.txt"
    path.write_text(
        "\n".join(header) + render_trace(case.case_id, spans, full=True), encoding="utf-8"
    )
    return path


def _fallback_from(settings: Settings) -> LLMClient:
    if not settings.fallback_active:
        raise LLMError(
            "--primary-down needs a fallback: set UW_OPENAI_API_KEY and UW_FALLBACK_MODEL "
            "(and leave UW_FALLBACK_ENABLED on)"
        )
    return OpenAILLMClient.from_settings(settings)


def _error_text(exc: Exception) -> str:
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    return text if len(text) <= _MAX_ERROR_CHARS else text[: _MAX_ERROR_CHARS - 1] + "…"


async def run_scenarios(
    scenarios: list[Scenario],
    out_dir: Path,
    settings: Settings,
    *,
    llm: LLMClient | None = None,
    fault: InjectedFault | None = None,
    retry: RetryPolicy | None = None,
    rerun: bool = False,
    primary_down: bool = False,
    secondary: LLMClient | None = None,
) -> bool:
    """Run each scenario (live Foundry unless `llm` is given) and write its trace file.

    A scenario that crashes is recorded as ERROR with the spans it got to; the rest still run.
    True only when every actual outcome matched the expected one.

    With `fault`, the named agent times out that many times on every scenario. Once that reaches
    the retry limit the expected outcome becomes ESCALATED: a handled failure is the success case.

    An application whose current case is finished (DECIDED or ESCALATED) is skipped unless `rerun`
    is set, and the stored outcome is still checked against the expected one. A case that never
    finished is run again. A rerun is a new case that supersedes the old one (design.md 3a).

    With `primary_down`, Foundry is simulated as down (every call times out) and the fallback
    answers instead; this replaces `llm`. The fallback is `secondary` (tests) or the OpenAI
    client built from settings, which must be configured.
    """
    policy = retry or RetryPolicy()
    injector = FaultInjector()
    for scenario in scenarios:
        if fault is not None:
            injector.fail(
                fault.agent,
                application_id=scenario.application_id,
                error=LLMTimeoutError(f"{fault.agent} timed out (injected fault)"),
                times=fault.times,
            )
    escalates = fault is not None and fault.times >= policy.max_attempts
    notes = []
    if fault is not None:
        notes.append(
            f"{fault.agent} times out {fault.times}x (injected), "
            f"{policy.max_attempts} attempts allowed"
        )
    if primary_down:
        notes.append("primary LLM down (simulated outage); the fallback model answers")
        llm = FallbackLLMClient(
            OutageLLM(),
            secondary or _fallback_from(settings),
            failure_threshold=settings.fallback_failure_threshold,
            cooldown_seconds=settings.fallback_cooldown_seconds,
        )
    fault_note = "; ".join(notes) or None
    llm = llm or build_llm(settings)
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
                llm=llm,
                providers=VendorClients(http),
                tracer=Tracer(sink),
                checkpointer=saver,
                retry=policy,
                faults=injector,
            )
            for scenario in scenarios:
                case: CaseState | None = None
                done: CaseState | None = None
                error: str | None = None
                expected = "ESCALATED" if escalates else scenario.expected_outcome
                try:
                    existing = await repo.get_current_case(scenario.application_id)
                    if existing is not None and existing.status in _FINISHED and not rerun:
                        # Skipped, but not silently: a stored outcome that differs from the
                        # expected one still fails the run.
                        stored = outcome_of(existing)
                        all_match &= stored == expected
                        print(
                            f"SKIP {scenario.key}: case {existing.case_id} is {stored}, "
                            f"expected {expected} (use --rerun for a new case)"
                        )
                        continue
                    raw = RawApplication.model_validate(scenario.application)
                    case = await repo.create_case(scenario.application_id, raw)
                    done = await run_pipeline(graph, case)
                    outcome = outcome_of(done)
                except Exception as exc:
                    done, outcome, error = case, "ERROR", _error_text(exc)
                else:
                    try:
                        await repo.save_case(done)  # the cases row gets the final status
                    except Exception as exc:
                        # keep what the pipeline produced; the failed save is reported beside it
                        error = f"save failed: {_error_text(exc)}"
                ok = outcome == expected and error is None
                all_match &= ok
                if done is None:  # failed before a case existed: nothing to trace
                    print(f"ERR  {scenario.key}: {error}")
                    continue
                spans = await sink.spans_for_case(done.case_id)
                path = write_trace_file(
                    out_dir,
                    scenario,
                    done,
                    spans,
                    outcome=outcome,
                    error=error,
                    expected=expected,
                    fault_note=fault_note,
                )
                print(f"{'ok  ' if ok else 'DIFF'} {scenario.key}: {outcome} -> {path}")
    finally:
        await engine.dispose()
    return all_match


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m underwriting.run_cases")
    parser.add_argument("scenarios", nargs="*", default=list(SCENARIO_ALIASES))
    parser.add_argument("--out", type=Path, default=Path("docs/traces"))
    parser.add_argument(
        "--inject-fault",
        metavar="AGENT[:TIMES]",
        help="make AGENT time out TIMES times (default 3) to demo retry-then-escalate",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="run applications that already have a case again, as a new case superseding it",
    )
    parser.add_argument(
        "--primary-down",
        action="store_true",
        help="simulate a Foundry outage so the fallback model answers (needs the fallback set up)",
    )
    args = parser.parse_args(argv)
    export_langsmith_env()
    try:
        fault = parse_inject_fault(args.inject_fault) if args.inject_fault else None
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    try:
        picked = resolve_scenarios(args.scenarios, load_scenarios())
    except UnknownScenarioError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    try:
        matched = asyncio.run(
            run_scenarios(
                picked,
                args.out,
                Settings(),
                fault=fault,
                rerun=args.rerun,
                primary_down=args.primary_down,
            )
        )
    except LLMError as exc:  # configuration problems, before any scenario ran
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    if not matched:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
