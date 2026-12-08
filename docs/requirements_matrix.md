# Requirements matrix (W8 lab)

Maps every item of the W8 project requirement brief (the lab PDF, not kept in this repo) to the Linear ticket that delivered it, the test or check that proves it, and the artifact a reviewer can open. The file is itself checked by `tests/unit/test_requirements_matrix.py`: row counts, rubric points, and that every path in backticks exists.

## Parts 1-6

| Part | Requirement | Ticket | Test / check | Artifact |
|---|---|---|---|---|
| 1. State and memory | Document shared state store vs message passing, why, and what each agent reads and produces, before orchestration code | SAN-44 | Doc review; written before the graph (SAN-53) in git history | `docs/design.md` |
| 2. Standalone agents | `intake_agent`, `enrichment_agent`, `risk_scoring_agent`, `recommendation_agent`, each with an LLM reasoning step and a unit test on a hardcoded input | SAN-48, SAN-49, SAN-50, SAN-51 | `tests/unit/agents/test_intake_agent.py`, `tests/unit/agents/test_enrichment_agent.py`, `tests/unit/agents/test_risk_scoring_agent.py`, `tests/unit/agents/test_recommendation_agent.py` | `src/underwriting/agents/intake.py`, `src/underwriting/agents/enrichment.py`, `src/underwriting/agents/risk.py`, `src/underwriting/agents/recommendation.py` |
| 3. Pipeline with tracing | Four agents wired on the chosen state pattern (two first, then one at a time); per agent: input, output, duration, tokens; at least 3 applications with full traces | SAN-52, SAN-53, SAN-54, SAN-55, SAN-56 | `tests/unit/pipeline/test_graph.py`, `tests/unit/tracing/test_tracer.py`, `tests/unit/tracing/test_render.py`, `tests/integration/test_pipeline_checkpoint.py`, `tests/integration/test_trace_spans.py` | `src/underwriting/pipeline/graph.py`, `src/underwriting/tracing/tracer.py`, `docs/traces/APP-CLEAN-APPROVE.txt`, `docs/traces/APP-OLD-ROOF.txt`, `docs/traces/APP-SEVERE-MULTI-HAZARD.txt` |
| 4. Cost and latency | Cost and total latency per case from captured traces; real-time vs overnight batch conclusion | SAN-57 | `tests/unit/test_cost_report.py` | `scripts/report_cost.py`, `src/underwriting/cost_report.py`, `docs/cost_latency.md`, `config/pricing.yaml` |
| 5. Failure handling | Injected failure (risk scoring timeout) handled by retry then escalate; no crash, no silent wrong answer, case flagged for a human | SAN-58 | `tests/unit/pipeline/test_failure_handling.py`, `tests/unit/runner/test_run_cases.py`, `tests/integration/test_run_cases.py` | `src/underwriting/pipeline/resilience.py`, `src/underwriting/run_cases.py` |
| 6. CI pipeline | Agents, tests and tracing pushed through CI | SAN-43 | GitHub Actions run on the final commit (lint, typecheck, unit with coverage gate, integration, docker build) | `.github/workflows/ci.yml` |

## Deliverables

The single PDF holds these screenshots in this order. Screenshots are taken in one pass from the final live run and final commit (see `PLAN.md`).

| Item | Screenshot | Ticket | Test / check | Artifact |
|---|---|---|---|---|
| 1 | State/memory design decision and rationale | SAN-44 | Sections 1 and 2 of the doc are visible | `docs/design.md` |
| 2 | Each agent's unit test plus terminal output passing: 2a intake, 2b enrichment, 2c risk scoring, 2d recommendation, 2e all four together | SAN-48, SAN-49, SAN-50, SAN-51 | `uv run pytest tests/unit/agents -v` shows all passing | `tests/unit/agents/test_intake_agent.py`, `tests/unit/agents/test_enrichment_agent.py`, `tests/unit/agents/test_risk_scoring_agent.py`, `tests/unit/agents/test_recommendation_agent.py` |
| 3 | Full pipeline code including the state-sharing mechanism | SAN-55 | Taken after all four agents are wired | `src/underwriting/pipeline/graph.py`, `src/underwriting/models/case.py`, `src/underwriting/db/repository.py`, `src/underwriting/db/checkpointer.py` |
| 4 | Tracing implementation | SAN-52 | `uv run pytest tests/unit/tracing -v` | `src/underwriting/tracing/tracer.py`, `src/underwriting/tracing/spans.py`, `src/underwriting/tracing/sinks.py`, `src/underwriting/tracing/render.py` |
| 5 | Full traces for 3 applications: 5a approve, 5b refer, 5c deny | SAN-56 | `make live-traces` output; trace headers record outcome | `docs/traces/APP-CLEAN-APPROVE.txt`, `docs/traces/APP-OLD-ROOF.txt`, `docs/traces/APP-SEVERE-MULTI-HAZARD.txt` |
| 6 | Cost/latency calculation and written analysis (real-time vs batch) | SAN-57 | `python scripts/report_cost.py` | `docs/cost_latency.md`, `scripts/report_cost.py` |
| 7 | Failure: 7a handling code, 7b terminal output showing retry then escalate, no crash | SAN-58 | `python -m underwriting.run_cases approve --inject-fault risk_scoring_agent`; `tests/unit/pipeline/test_failure_handling.py` | `src/underwriting/pipeline/resilience.py`, `src/underwriting/run_cases.py` |
| 8 | A passing pipeline run | SAN-43, SAN-60 | Green GitHub Actions run, retaken on the final commit | `.github/workflows/ci.yml` |

## Rubric

| Criterion | Points | Ticket | Test / check | Artifact |
|---|---|---|---|---|
| State/memory approach designed and justified before implementation | 8 | SAN-44 | Design doc committed before the pipeline code | `docs/design.md` |
| All four agents implemented and individually unit tested | 15 | SAN-48, SAN-49, SAN-50, SAN-51 | `tests/unit/agents/test_intake_agent.py`, `tests/unit/agents/test_enrichment_agent.py`, `tests/unit/agents/test_risk_scoring_agent.py`, `tests/unit/agents/test_recommendation_agent.py` | `src/underwriting/agents/risk.py`, `src/underwriting/agents/intake.py`, `src/underwriting/agents/enrichment.py`, `src/underwriting/agents/recommendation.py` |
| Pipeline connects all four agents using the chosen state pattern | 15 | SAN-53, SAN-54, SAN-55 | `tests/unit/pipeline/test_graph.py`, `tests/integration/test_pipeline_checkpoint.py` | `src/underwriting/pipeline/graph.py` |
| Tracing captures agent, input/output, duration and token usage per step | 15 | SAN-52 | `tests/unit/tracing/test_tracer.py`, `tests/unit/tracing/test_sinks.py`, `tests/integration/test_trace_spans.py` | `src/underwriting/tracing/tracer.py`, `src/underwriting/tracing/spans.py` |
| Traces captured and legible for all 3 test applications | 8 | SAN-56 | `tests/unit/tracing/test_render.py`, `tests/unit/runner/test_run_cases.py` | `docs/traces/APP-CLEAN-APPROVE.txt`, `docs/traces/APP-OLD-ROOF.txt`, `docs/traces/APP-SEVERE-MULTI-HAZARD.txt` |
| Cost/latency analysis accurate, specific justified conclusion | 12 | SAN-57 | `tests/unit/test_cost_report.py` (totals validated against the trace header) | `docs/cost_latency.md`, `src/underwriting/cost_report.py` |
| Simulated failure handled correctly (retry then escalate, no crash, no silent wrong answer) | 17 | SAN-58 | `tests/unit/pipeline/test_failure_handling.py`, `tests/integration/test_run_cases.py` | `src/underwriting/pipeline/resilience.py` |
| Submitted and passing through the pipeline | 10 | SAN-43, SAN-60 | Green Actions run on the final commit | `.github/workflows/ci.yml` |

## Beyond the brief

Not asked for by the PDF; none of these change a requirement above.

| Ticket | Addition | Test / check | Artifact |
|---|---|---|---|
| SAN-59 | FastAPI app and run-cases CLI | `tests/unit/api/test_server.py`, `tests/integration/test_api.py` | `src/underwriting/api/app.py`, `src/underwriting/run_cases.py` |
| SAN-61 | OpenAI fallback LLM behind a circuit breaker; three scenarios re-run on `gpt-5.5` | `tests/unit/llm/test_fallback.py`, `tests/unit/llm/test_openai_client.py`, `tests/unit/pipeline/test_fallback_pipeline.py` | `src/underwriting/llm/fallback.py`, `src/underwriting/llm/openai_client.py`, `docs/traces/fallback/APP-CLEAN-APPROVE.txt` |
| SAN-62 | Web UI with applicant and underwriter logins (demo-grade auth) | `tests/unit/api/test_access_control.py`, `tests/unit/api/test_login.py`, `tests/integration/test_case_owner.py` | `src/underwriting/api/auth.py`, `src/underwriting/api/views.py` |
