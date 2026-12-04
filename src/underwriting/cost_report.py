"""Cost and latency per case, computed from the captured trace files in docs/traces/.

python scripts/report_cost.py [traces_dir]

Latency is the sum of span durations. That equals end-to-end time because the graph is strictly
sequential (intake -> enrichment -> risk -> recommendation, see pipeline/graph.py).
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import ValidationError

from underwriting.llm.client import TokenUsage
from underwriting.llm.pricing import PricingNotConfiguredError, PricingTable, load_pricing

# repo root = src/underwriting/cost_report.py -> parents[2]
DEFAULT_TRACES_DIR = Path(__file__).resolve().parents[2] / "docs" / "traces"
_APPLICATION = re.compile(r"^Application:\s+(\S+)", re.MULTILINE)
# "4 spans, 6684 ms, 7238 tokens in / 1724 out"
_SUMMARY = re.compile(r"^(\d+) spans, (\d+) ms, (\d+) tokens in / (\d+) out$", re.MULTILINE)
# "1. intake_agent  [ok   ]  attempt 1  1461 ms  tokens 3056 in / 376 out"
_SPAN = re.compile(
    r"^\d+\. \S+\s+\[\w+\s*\]\s+attempt \d+\s+(\d+) ms\s+tokens (\d+) in / (\d+) out"
    r"(?:  model (\S+)(  FALLBACK)?)?",
    re.MULTILINE,
)
_NO_SPANS = "(no spans recorded)"
_NO_SPANS_NOTE = "no spans"


class TraceFormatError(ValueError):
    pass


@dataclass(frozen=True)
class CaseCost:
    application_id: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cost: float
    note: str = ""  # set when the case has no spans to price (it crashed before its first step)
    fallback_models: tuple[str, ...] = ()  # fallback models that answered a span of this case
    models: tuple[str, ...] = ()  # every model that answered, for the report header


def cost_of_trace_file(path: Path, pricing: PricingTable) -> CaseCost:
    """Sum every span (failed attempts included: they were billed and took time).

    Each span is priced by the model that answered it; a span naming no model (an older trace)
    is priced at the table's default model."""
    text = path.read_text(encoding="utf-8")
    app = _APPLICATION.search(text)
    if app is None:
        raise TraceFormatError(f"{path} is not a trace file written by run_cases")
    spans = _SPAN.findall(text)
    if not spans:
        if _NO_SPANS not in text:
            raise TraceFormatError(f"{path} has no span lines and is not an empty trace")
        return CaseCost(app.group(1), 0, 0, 0, 0.0, note=_NO_SPANS_NOTE)

    latency = sum(int(ms) for ms, *_ in spans)
    tokens_in = sum(int(i) for _, i, *_ in spans)
    tokens_out = sum(int(o) for _, _, o, *_ in spans)
    summary = _SUMMARY.search(text)
    if summary is None or tuple(map(int, summary.groups())) != (
        len(spans),
        latency,
        tokens_in,
        tokens_out,
    ):
        raise TraceFormatError(f"{path}: span lines do not match the trace's summary line")
    cost = sum(
        pricing.for_model(model or None).cost(
            TokenUsage(input_tokens=int(tok_in), output_tokens=int(tok_out))
        )
        for _, tok_in, tok_out, model, _ in spans
    )
    fallback_models = tuple(sorted({model for *_, model, flag in spans if flag}))
    models = tuple(sorted({model or pricing.default_model for *_, model, _ in spans}))
    return CaseCost(
        app.group(1),
        tokens_in,
        tokens_out,
        latency,
        cost,
        fallback_models=fallback_models,
        models=models,
    )


def load_case_costs(traces_dir: Path, pricing: PricingTable) -> list[CaseCost]:
    return [cost_of_trace_file(p, pricing) for p in sorted(traces_dir.glob("APP-*.txt"))]


def _line(name: str, tokens_in: int, tokens_out: int, ms: int, cost: float) -> tuple[str, ...]:
    return (name, f"{tokens_in:,}", f"{tokens_out:,}", f"{ms / 1000:.1f}", f"{cost:.4f}")


def _label(row: CaseCost) -> str:
    label = f"{row.application_id} ({row.note})" if row.note else row.application_id
    if row.fallback_models:
        label += f" [fallback: {', '.join(row.fallback_models)}]"
    return label


def render_cost_table(rows: list[CaseCost], currency: str) -> str:
    header = ("Application", "Input tok", "Output tok", "Latency (s)", f"Cost ({currency})")
    case_lines = [
        _line(
            _label(r),
            r.input_tokens,
            r.output_tokens,
            r.latency_ms,
            r.cost,
        )
        for r in rows
    ]
    priced = [r for r in rows if not r.note]
    n = len(priced)
    sums = (
        sum(r.input_tokens for r in rows),
        sum(r.output_tokens for r in rows),
        sum(r.latency_ms for r in rows),
        sum(r.cost for r in rows),
    )
    summary = [_line("TOTAL", *sums)]
    if n:
        summary.append(_line("MEAN", sums[0] // n, sums[1] // n, sums[2] // n, sums[3] / n))

    table = [header, *case_lines, *summary]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]

    def fmt(row: tuple[str, ...]) -> str:
        return "  ".join(
            cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i]) for i, cell in enumerate(row)
        )

    rule = "  ".join("-" * w for w in widths)
    lines = [fmt(header), rule, *map(fmt, case_lines), rule, *map(fmt, summary)]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="report_cost.py")
    parser.add_argument("traces_dir", nargs="?", type=Path, default=DEFAULT_TRACES_DIR)
    args = parser.parse_args(argv)
    try:
        pricing = load_pricing()
        rows = load_case_costs(args.traces_dir, pricing)
    except (
        PricingNotConfiguredError,
        TraceFormatError,
        OSError,
        yaml.YAMLError,
        ValidationError,
    ) as exc:
        print(f"error: {' '.join(str(exc).split())[:300]}", file=sys.stderr)
        raise SystemExit(1) from None
    if not rows:
        print(f"error: no APP-*.txt trace files in {args.traces_dir}", file=sys.stderr)
        raise SystemExit(1)
    used = {m for r in rows for m in r.models} or {pricing.default_model}
    ordered = sorted(used, key=lambda m: (m != pricing.default_model, m))
    prices = [pricing.for_model(m) for m in ordered]  # every used model was priced above
    listing = "; ".join(
        f"{p.model}: {p.input_per_million_tokens} / {p.output_per_million_tokens}" for p in prices
    )
    print(f"Prices ({pricing.currency} per 1M input / output tokens): {listing}\n")
    print(render_cost_table(rows, pricing.currency), end="")
