"""Cost and latency per case, computed from the captured trace files in docs/traces/.

python scripts/report_cost.py [traces_dir]
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from underwriting.llm.client import TokenUsage
from underwriting.llm.pricing import Pricing, PricingNotConfiguredError, load_pricing

DEFAULT_TRACES_DIR = Path("docs/traces")
_APPLICATION = re.compile(r"^Application:\s+(\S+)", re.MULTILINE)
# "1. intake_agent  [ok   ]  attempt 1  1461 ms  tokens 3056 in / 376 out"
_SPAN = re.compile(
    r"^\d+\. \S+\s+\[\w+\s*\]\s+attempt \d+\s+(\d+) ms\s+tokens (\d+) in / (\d+) out$",
    re.MULTILINE,
)


class TraceFormatError(ValueError):
    pass


@dataclass(frozen=True)
class CaseCost:
    application_id: str
    input_tokens: int
    output_tokens: int
    latency_ms: int  # sum of span durations; steps run one after another
    cost: float


def cost_of_trace_file(path: Path, pricing: Pricing) -> CaseCost:
    """Sum every span (failed attempts included: they were billed and took time)."""
    text = path.read_text()
    app = _APPLICATION.search(text)
    spans = _SPAN.findall(text)
    if app is None or not spans:
        raise TraceFormatError(f"{path} is not a trace file written by run_cases")
    latency = sum(int(ms) for ms, _, _ in spans)
    tokens_in = sum(int(i) for _, i, _ in spans)
    tokens_out = sum(int(o) for _, _, o in spans)
    cost = pricing.cost(TokenUsage(input_tokens=tokens_in, output_tokens=tokens_out))
    return CaseCost(app.group(1), tokens_in, tokens_out, latency, cost)


def load_case_costs(traces_dir: Path, pricing: Pricing) -> list[CaseCost]:
    return [cost_of_trace_file(p, pricing) for p in sorted(traces_dir.glob("APP-*.txt"))]


def render_cost_table(rows: list[CaseCost], currency: str) -> str:
    header = ("Application", "Input tok", "Output tok", "Latency (s)", f"Cost ({currency})")

    def line(name: str, tin: int, tout: int, ms: int, cost: float) -> tuple[str, ...]:
        return (name, f"{tin:,}", f"{tout:,}", f"{ms / 1000:.1f}", f"{cost:.4f}")

    body = [
        line(r.application_id, r.input_tokens, r.output_tokens, r.latency_ms, r.cost) for r in rows
    ]
    total = line(
        "TOTAL",
        sum(r.input_tokens for r in rows),
        sum(r.output_tokens for r in rows),
        sum(r.latency_ms for r in rows),
        sum(r.cost for r in rows),
    )
    if rows:
        n = len(rows)
        mean = line(
            "MEAN",
            sum(r.input_tokens for r in rows) // n,
            sum(r.output_tokens for r in rows) // n,
            sum(r.latency_ms for r in rows) // n,
            sum(r.cost for r in rows) / n,
        )
        body += [total, mean]
    else:
        body.append(total)
    table = [header, *body]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]

    def fmt(row: tuple[str, ...]) -> str:
        return "  ".join(
            cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i]) for i, cell in enumerate(row)
        )

    rule = "  ".join("-" * w for w in widths)
    out = [fmt(header), rule, *(fmt(r) for r in body[:-2] if rows)]
    if rows:
        out += [rule, fmt(total), fmt(mean)]
    else:
        out += [rule, fmt(total)]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="report_cost.py")
    parser.add_argument("traces_dir", nargs="?", type=Path, default=DEFAULT_TRACES_DIR)
    args = parser.parse_args(argv)
    pricing = load_pricing()
    try:
        rows = load_case_costs(args.traces_dir, pricing)
    except (PricingNotConfiguredError, TraceFormatError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    if not rows:
        print(f"error: no APP-*.txt trace files in {args.traces_dir}", file=sys.stderr)
        raise SystemExit(1)
    print(
        f"Model {pricing.model}: {pricing.input_per_million_tokens} / "
        f"{pricing.output_per_million_tokens} {pricing.currency} per 1M input / output tokens\n"
    )
    print(render_cost_table(rows, pricing.currency), end="")
