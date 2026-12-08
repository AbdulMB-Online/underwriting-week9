# Plan: Multi-Agent Homeowner's Underwriting Pipeline

Linear project: https://linear.app/sanket13/project/multi-agent-underwriting-pipeline-93f44a6a990c (tickets numbered [01]-[19], SAN-42..SAN-60, plus the extra tickets [20], SAN-61 and [21], SAN-62)

## Context
Lab W8 (the project requirement brief, not kept in this repo) asks for a four-agent underwriting pipeline (intake -> enrichment -> risk scoring -> recommendation) with state management, tracing (agent, input, output, duration, tokens), cost/latency analysis, a simulated failure handled by retry-then-escalate, and a passing CI run. Domain: **homeowner's insurance (HO-3)**. Scope: 2 days, synthetic data that mirrors real vendor shapes. Build via TDD, Dockerized from commit 1, CI on GitHub Actions, LLM = `claude-opus-5-5-fast` on Azure AI Foundry.

**Grader has confirmed frameworks such as LangGraph and LangSmith are allowed**, so the plan uses both.

Rubric weights drive priorities: failure handling 17, agents+tests 15, pipeline 15, tracing 15, cost/latency 12, CI 10, state design 8, traces 8.

## Non-negotiable: requirements compliance
Every item in the PDF is a hard requirement. `docs/requirements_matrix.md` maps requirement -> ticket -> test -> artifact and is checked before each ticket closes. Must-haves:
- Four **standalone functions** named exactly `intake_agent`, `enrichment_agent`, `risk_scoring_agent`, `recommendation_agent`, **each using an LLM call for its reasoning step**, each with a unit test on a hardcoded known input, passing before any wiring (so the functions are plain Python; LangGraph nodes are thin wrappers around them).
- State-sharing decision **written down before orchestration code** (Part 1), incl. what each agent reads/produces.
- Connect **two agents first**, add tracing at that point, then add the remaining two **one at a time** (git history shows this order), failure handling **last**.
- Trace per agent: input received, output produced, duration, **token usage**. **>=3 different mock applications** through the full pipeline with complete traces captured.
- Cost + total latency **per case from captured traces**, with a real-time vs overnight-batch conclusion.
- Simulated failure (e.g. risk scoring timeout on a specific case): **retry then escalate**, no crash, no silent incomplete/wrong recommendation; case flagged for human review.
- Push agents, tests, tracing through CI; **passing run**.
- Final submission: single PDF with 8 screenshots in the stated order.
- Recommendation outcomes are exactly approve / deny / refer to human underwriter.

## Key decisions

| Area | Choice | Why |
|---|---|---|
| Language | Python 3.12 (pinned in Docker; local 3.15 not used) | Best LLM/data ecosystem; 3.15 too new for wheels |
| Packaging | `uv` + `pyproject.toml` | Fast, lockfile |
| Contracts | Pydantic v2 | Typed agent I/O, JSON schema for structured LLM output |
| Orchestration | **LangGraph** `StateGraph` over a typed state (Pydantic), one node per agent, conditional edges for escalation | Allowed by grader; industry standard for agent graphs; gives checkpointing, resume, human-in-the-loop interrupt, graph visualisation (screenshot-worthy) |
| State pattern | **Shared state**: LangGraph state + **Postgres checkpointer** (`langgraph-checkpoint-postgres`) plus our own `cases` table as the system-of-record case record (JSONB section per agent, status, version, `application_id`, supersession links) | Audit trail, resume after failure, human referral needs full context. Checkpointer gives per-step snapshots; `cases` is the durable business record the API reads. Message passing rejected: loses history, hard to resume |
| Observability | **LangSmith** (tracing: inputs, outputs, latency, token usage, cost per run) **plus** a local `trace_spans` table fed by a LangChain callback handler | LangSmith is the primary trace UI/screenshots. Local table keeps tests/CI deterministic and offline (no API key needed), and lets `report_cost.py` compute cost/latency from our own data. Both capture agent, input, output, duration, tokens |
| LLM client | `anthropic` SDK `AnthropicFoundry` behind an `LLMClient` Protocol, instrumented with LangSmith (`@traceable` / `wrap_anthropic`) so token usage appears in traces | Swappable and fakeable in tests. Verify class names, env vars and Foundry compatibility against current docs before implementing; fallback is `langchain-anthropic` `ChatAnthropic` with a Foundry `base_url` |
| Retry/escalate | Explicit retry policy per node (tenacity: 3 attempts, exponential backoff + jitter; retry only on timeout/5xx/429/invalid-schema); on exhaustion the graph routes to an `escalate_to_human` node | Visible in code and graph; satisfies Part 5 |
| DB | Postgres 16, SQLAlchemy 2 (async) + psycopg3 + Alembic | JSONB, concurrency, same engine as prod, CI service container |
| API | FastAPI (`POST /applications`, `GET /cases/{id}`, `GET /cases/{id}/trace`) + CLI runner | Realistic entry point |
| Quality | ruff, mypy (strict on src), pytest, pytest-asyncio, pytest-cov (gate ~85%) | |
| Docker | Multi-stage non-root `Dockerfile`, `docker-compose.yml` (app, postgres, mock-vendors), Makefile; tests run in the container | Docker from commit 1 |
| CI | GitHub Actions: lint -> typecheck -> unit -> integration (Postgres service) -> docker build -> coverage artifact; separate `workflow_dispatch` live Foundry+LangSmith smoke job using repo secrets | Unit/integration use `FakeLLM`, LangSmith tracing disabled (`LANGSMITH_TRACING=false`), so CI is deterministic and free |

### Using LangGraph without breaking the lab's staged approach
1. Agents first as standalone async functions + unit tests (no LangGraph imports in agent modules).
2. Graph with **two nodes** (intake -> enrichment), tracing on from this point.
3. Add `risk_scoring` node, then `recommendation` node, one at a time, verifying trace at each handoff.
4. Failure handling last: retry policy + conditional edge to `escalate_to_human`.

Note: LangGraph/LangSmith add abstraction (state reducers, runtime-executed control flow, framework stack traces, version churn). Mitigation: agents stay pure functions, graph definition lives in one file (`pipeline/graph.py`), pin versions in the lockfile, and keep the local trace table as an independent record.

## Agent design
Each agent = `async def X_agent(...) -> Output`, reads its slice of the case state, one LLM call (forced tool-use / JSON schema), returns a Pydantic output.

1. **intake_agent** - raw application (structured JSON + free-text notes). LLM normalizes address, extracts/validates fields (applicant, property, coverage requested, prior insurance, self-disclosed claims), flags missing/inconsistent fields. Output: `NormalizedApplication` + `completeness` + `issues[]`.
2. **enrichment_agent** - normalized app. Calls provider adapters concurrently; LLM reconciles discrepancies (self-reported vs vendor, e.g. roof age, undisclosed claims). Output: `EnrichedProfile` with per-source provenance, `data_gaps[]`.
3. **risk_scoring_agent** - **deterministic scorecard** (`config/scorecard.yaml`, versioned, auditable) computes the score; LLM explains factors and may propose a bounded (+/-50), flagged adjustment that is applied to the score but can never lower the tier below the scorecard's own. Unknown inputs are penalised in the scorecard itself. Output: `RiskAssessment` (score 0-1000, tier, factor contributions, referral triggers).
4. **recommendation_agent** - LLM drafts decision + rationale + conditions (e.g. roof inspection, higher wind/hail deductible); a **deterministic guardrail** can override (no approval above score cutoff or with unresolved hard-stop triggers). Output: `Decision` in {APPROVE, DENY, REFER_HUMAN} + reasons + adverse-action codes.

Case status: `RECEIVED -> INTAKE_DONE -> ENRICHED -> SCORED -> DECIDED` or `ESCALATED` (human review) with `escalation_reason`, partial results preserved. `REFER_HUMAN` is a decision (pipeline finished, status `DECIDED`); `ESCALATED` is a failure outcome (no decision issued). See `docs/design.md`.

Cases vs applications: `application_id` is stable; every underwriting run is a new `case_id`. A re-request creates a new case with `supersedes_case_id`, and the old case gets `superseded_by_case_id` and `is_current = false` (content never edited). One current case per application (partial unique index). Crash resume reuses the same case via the checkpointer.

## Hosting the vendor data
Real carriers do **not** receive vendor data as DB tables. Vendors (LexisNexis C.L.U.E./Attract, Verisk ISO ProtectPlus/FireLine, Cotality/CoreLogic, FEMA flood zones via vendor or geocoded lookup) are called at quote/underwriting time over request/response APIs keyed by address/applicant (REST+JSON; XML/SOAP for older products such as C.L.U.E.), with credentials and per-call fees; bulk batch files exist for portfolio re-scoring. Carriers persist the **raw response as received** (audit/FCRA reproducibility) plus normalized fields. Real schemas are licensed/proprietary, so our payloads are modeled on publicly described shapes and field concepts, not copied (stated in docs).

Our hosting mirrors that:
- **`mock-vendors` container** (FastAPI): one route per vendor (`/clue/property-claims` (XML), `/property/attributes`, `/flood/zone`, `/wildfire/score`, `/ppc/lookup`, `/wind-hail/exposure`, `/insurance-score`, plus `/scenarios` and `/health`), fixture-backed, with injectable latency/5xx/malformed bodies (per request via `X-Mock-Latency-Ms` / `X-Mock-Fault` headers, per scenario via a `faults` entry). Fixtures are validated at startup (missing/empty dir, duplicate ids and incomplete vendor sections fail fast). Not DB tables.
- **Provider client layer**: httpx clients (timeouts, retry) + adapters mapping vendor payload -> `EnrichedProfile`. Real vendor = change base URL/credentials + adapter.
- **Postgres (our data)**: `cases`, `provider_responses` (raw payload JSONB, vendor, request, latency, fetched_at), `trace_spans`, `decisions`, plus LangGraph checkpoint tables.
- Compose services: `app`, `mock-vendors`, `postgres`. CI uses the same stack.

## Synthetic data
Vendor-shaped payloads: claims history (C.L.U.E. style), property attributes (Cotality/ISO style: year built, roof material/age, construction, sq ft, replacement cost, wiring/plumbing/HVAC updates), FEMA flood zone, wildfire score, ISO PPC 1-10, wind/hail exposure, insurance score band. Prior insurance/lapse is part of the application itself; crime data is not modelled.
Fixtures in `data/synthetic/scenarios/*.json` (one file per scenario, keyed by application id; each carries the raw application, `expected_outcome`, vendor payloads and optional faults). A seeded volume generator is not built; add it only if a later ticket needs it. 15 scenarios: clean approve; high-wind coastal; wildfire zone; flood zone AE; old roof; multiple prior claims; undisclosed claim (fraud signal); address mismatch; missing required fields; coverage > replacement cost; vacant/secondary home; PPC 10; provider timeout; malformed provider response; borderline score. Three (approve / refer / deny) are the "3 mock applications".

## Repo layout
```
src/underwriting/{agents,providers,pipeline,state,tracing,llm,api,models,guardrails}/
  pipeline/graph.py   (LangGraph definition)   tracing/ (LangSmith setup + callback -> trace_spans)
src/mock_vendors/ (separate FastAPI service; fixtures in data/synthetic/scenarios/)
tests/{unit,integration,e2e}/  data/synthetic/  config/{scorecard.yaml,pricing.yaml}
alembic/  docs/{design.md,cost_latency.md,requirements_matrix.md,traces/}  scripts/{run_cases.py,report_cost.py}
Dockerfile  docker-compose.yml  Makefile  pyproject.toml  .github/workflows/ci.yml  PLAN.md
```

## TDD workflow
Red (failing test, commit `test:`) -> Green -> Refactor. Bug fixes start with a reproducing test. Unit tests use `FakeLLM`; a `live` pytest marker runs against Foundry only on demand. Commits and branches reference ticket ids (`SAN-NN: ...`).

## Definition of done (every ticket)
A ticket is complete only when all of these hold:
1. Tests written first and passing: `docker compose run --rm app make check`.
2. **README updated for what the ticket added** (e.g. move its technology from "Planned" to "In place now", add new commands/targets, env vars, endpoints or services). Ticket [19] only polishes and adds the requirements matrix; it does not replace per-ticket updates.
3. `.env.example`, Makefile and docs touched by the ticket are kept in sync.
4. Requirements matrix row updated if the ticket maps to a PDF requirement.
5. Commit message references the ticket id (`SAN-NN: ...`); Linear status moved to Done.

## Linear tickets (team "Sanket Personal", project sequence numbers in titles)
| # | Ticket | Linear |
|---|---|---|
| 01 | Scaffold repo, Docker, compose, Makefile, tooling | SAN-42 |
| 02 | CI pipeline (lint, types, unit, integration, docker build) | SAN-43 |
| 03 | State/memory design doc (Part 1) | SAN-44 |
| 04 | Pydantic contracts + LLMClient + FakeLLM + Foundry client | SAN-45 |
| 05 | Mock vendor service + synthetic scenario data | SAN-46 |
| 06 | Postgres schema + Alembic + case-record repository | SAN-47 |
| 07 | intake_agent + unit test | SAN-48 |
| 08 | enrichment_agent + provider clients + unit test | SAN-49 |
| 09 | risk_scoring_agent + scorecard + unit test | SAN-50 |
| 10 | recommendation_agent + guardrail + unit test | SAN-51 |
| 11 | Tracing: LangSmith + local trace_spans + CLI renderer | SAN-52 |
| 12 | LangGraph pipeline: intake -> enrichment (with tracing) | SAN-53 |
| 13 | Add risk_scoring node | SAN-54 |
| 14 | Add recommendation node | SAN-55 |
| 15 | Run 3 mock applications live and capture traces | SAN-56 |
| 16 | Cost/latency report + analysis (Part 4) | SAN-57 |
| 17 | Failure handling: retry-then-escalate (Part 5) | SAN-58 |
| 18 | API + CLI | SAN-59 |
| 19 | Requirements matrix, README final polish, deliverable PDF checklist | SAN-60 |
| 20 | Fallback LLM: OpenAI adapter + FallbackLLMClient with circuit breaker (extra, beyond the W8 brief) | SAN-61 |
| 21 | Simple web UI with applicant and underwriter logins (extra, beyond the W8 brief; demo-grade auth) | SAN-62 |

Blocking relations enforce the staged order: 12 blocked by 03, 06, 07, 08; 13 by 09; 14 by 10; 17 by 14 and 15.

## Build order (2 days)
**Day 1**: 01 scaffold + 02 CI (green from the start) -> 03 design doc (before orchestration code) -> 04 contracts/LLM client -> 05 mock vendors + data -> 07-10 agents standalone with unit tests -> 06 state store.
**Day 2**: 11 tracing + 12 graph (two nodes) -> 13 -> 14 -> 18 API/CLI -> 15 live runs + LangSmith traces -> 16 cost/latency -> 17 failure handling -> 19 matrix, README, PDF checklist.

## Open items
- Foundry endpoint, API key, deployment name for `claude-opus-5-5-fast`.
- LangSmith API key/project name (stored in `.env` and GitHub secrets; never committed).
- Fallback (extra ticket [20]): `UW_OPENAI_API_KEY`, `UW_FALLBACK_MODEL` (`gpt-5.5` is the one tested) and its prices in `config/pricing.yaml`.
- Web UI (extra ticket [21]): `UW_SESSION_SECRET`, `UW_APPLICANT_PASSWORD`, `UW_UNDERWRITER_PASSWORD` in `.env`. When `docs/requirements_matrix.md` is created (ticket [19]), add rows for [20] and [21] marked as beyond the brief.
- Per-token pricing for the deployment (needed for Part 4; goes in `config/pricing.yaml`, not guessed). LangSmith cost display needs the same pricing configured.

## Verification
- `docker compose run --rm app make test` (lint, mypy, unit, integration) passes locally and in CI.
- `docker compose up` then `python scripts/run_cases.py --scenarios approve,refer,deny` prints legible traces; same runs visible in LangSmith.
- `scripts/report_cost.py` prints per-case cost + latency from traces.
- Failure demo: `run_cases.py --scenario provider_timeout_risk` shows 3 attempts, then ESCALATED with reason and no recommendation issued; its test passes.
- GitHub Actions run green on `main`.

## Deliverable mapping (PDF) and screenshots
The lab asks for a single PDF containing screenshots in this order. It does not require any particular file names or a screenshots folder; the screenshots only need to be in the final report PDF. Keeping the image files is optional (handy for rebuilding the PDF when a screenshot is retaken). Each ticket's acceptance criteria in Linear says which screenshot to capture.

**Capture all screenshots at the end, in one pass.** Do the final `make live-traces` on the final code and the confirmed `config/pricing.yaml` first, then take screenshots 3, 5 (and the LangSmith supplements), 7 and 8 from that one run and final commit. Every live run creates new case ids, so earlier runs and the draft files in `docs/traces/` must not be mixed with the screenshots.

| # | Screenshot | Content | Ticket |
|---|---|---|---|
| 1 | State design | State/memory decision and rationale (`docs/design.md`) | [03] |
| 2 | Agent tests (2a-2d, plus 2e all together) | Each agent's standalone unit test + terminal output passing | [07]-[10] |
| 3 | Pipeline code | Full pipeline code incl. state-sharing mechanism (`pipeline/graph.py`, `state/`); take after all four agents are wired | [14] |
| 4 | Tracing implementation | Tracing code (agent, input, output, duration, tokens) | [11] |
| 5 | Traces (5a-5c) | Full traces for 3 different applications | [15] |
| 6 | Cost/latency | Cost/latency calculation + written analysis (real-time vs batch) | [16] |
| 7 | Failure (7a code, 7b terminal) | Simulated failure, handling code, terminal: retry then escalate, no crash | [17] |
| 8 | CI passing | Passing GitHub Actions run (retake on final commit) | [02], [19] |
