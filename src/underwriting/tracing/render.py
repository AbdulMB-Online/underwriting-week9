"""Plain-text per-case trace for the terminal."""

import json
from typing import Any
from uuid import UUID

from underwriting.tracing.spans import SpanRecord, SpanStatus

_PREVIEW = 100


def _preview(value: Any) -> str:
    if value is None:
        return "-"
    text = json.dumps(value, default=str)
    return text if len(text) <= _PREVIEW else text[: _PREVIEW - 1] + "…"


def render_trace(case_id: UUID, spans: list[SpanRecord]) -> str:
    own = sorted((s for s in spans if s.case_id == case_id), key=lambda s: s.started_at)
    lines = [f"Trace for case {case_id}"]
    if not own:
        return "\n".join([*lines, "  (no spans recorded)"]) + "\n"

    total_ms = sum(s.duration_ms for s in own)
    total_in = sum(s.input_tokens for s in own)
    total_out = sum(s.output_tokens for s in own)
    lines.append(f"{len(own)} spans, {total_ms} ms, {total_in} tokens in / {total_out} out")
    for i, s in enumerate(own, 1):
        mark = "ok   " if s.status is SpanStatus.OK else "ERROR"
        lines.append("")
        lines.append(
            f"{i}. {s.agent_name}  [{mark}]  attempt {s.attempt}  {s.duration_ms} ms  "
            f"tokens {s.input_tokens} in / {s.output_tokens} out"
        )
        lines.append(f"     started: {s.started_at.isoformat()}")
        lines.append(f"     input:   {_preview(s.input)}")
        lines.append(f"     output:  {_preview(s.output)}")
        if s.error:
            lines.append(f"     error:   {s.error}")
    return "\n".join(lines) + "\n"
