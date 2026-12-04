# Multi-Agent Underwriting Pipeline

A four-agent homeowner's (HO-3) insurance underwriting pipeline: **intake -> enrichment -> risk scoring -> recommendation** (approve / deny / refer to a human underwriter), built for the W8 lab. See [PLAN.md](PLAN.md) for the design and build plan.

> Status: complete. All four agents, the LangGraph pipeline, tracing, cost/latency report, retry-then-escalate failure handling, CI, an API and CLI, and two extras beyond the brief (OpenAI fallback, demo web UI) are built. [docs/requirements_matrix.md](docs/requirements_matrix.md) maps every item of the lab brief to its ticket, test and artifact.

## Technologies

| Area | Technology | Why |
|---|---|---|
| Language | Python 3.12 | LLM/data ecosystem; pinned (`>=3.12,<3.13`) |
| Dependencies | uv + `uv.lock` | Fast, reproducible installs |
| Models/config | Pydantic v2, pydantic-settings, PyYAML | Typed contracts (`CaseState`, agent I/O) and env-based settings |
| LLM | Anthropic SDK (`AsyncAnthropicFoundry`) behind an `LLMClient` Protocol, scripted `FakeLLM` for tests | Swappable, offline-testable; primary `claude-opus-5-5-fast` on Azure AI Foundry; optional fallback `gpt-5.5` via the OpenAI SDK (`AsyncOpenAI`), see [Fallback LLM](#fallback-llm-openai) |
| Database | PostgreSQL 16 (Docker) | JSONB, concurrency, same engine as production |
| Containers | Docker, Docker Compose | Same environment locally and in CI |
| Testing | pytest, pytest-asyncio, pytest-cov | TDD, async agents, coverage |
| Quality | ruff (lint + format), mypy (strict) | Consistent style, typed code |
| Build/Make | hatchling, GNU Make | Packaging and one-command workflows |
| Mock vendors | FastAPI + uvicorn, httpx | Separate container serving vendor-shaped, fixture-backed APIs |
| Provider clients | httpx (`underwriting.providers.VendorClients`) | Concurrent vendor fetch with retry on 5xx/transport errors; failures become FAILED results, raw bodies kept; used by `enrichment_agent` |
| Orchestration | LangGraph (`StateGraph`, Postgres checkpointer) | Explicit graph over the shared case record; resumable after a failure |
| Tracing | LangSmith + local `trace_spans` table | Per agent: input, output, duration, tokens; readable trace files in `docs/traces/` |
| Data access | SQLAlchemy 2 (async), psycopg 3, Alembic | Case-record repository and versioned migrations |
| API | FastAPI app, run-cases CLI | Submit and inspect cases; see [API and CLI](#api-and-cli) |
| Retry | Own `RetryPolicy` (`pipeline/resilience.py`), exponential backoff with injectable sleep | 3 attempts on retryable errors, then escalate to a human |
| CI | GitHub Actions | Lint, types, unit with coverage gate, integration, docker build |

## Requirements and deliverables

- [docs/requirements_matrix.md](docs/requirements_matrix.md): every Part, deliverable and rubric row of the W8 brief mapped to ticket, test and artifact.
- [docs/design.md](docs/design.md): state design (Part 1). [docs/cost_latency.md](docs/cost_latency.md): cost and latency analysis (Part 4). [docs/traces/](docs/traces/): captured traces for three applications.

## Design

- [docs/design.md](docs/design.md): state/memory decision (shared state store, not message passing), rationale, the case record, and what each agent reads and produces. Written before any orchestration code.

## Contracts and LLM layer

- `underwriting.models`: strict Pydantic contracts (unknown fields rejected). `CaseState` is the case record; `Decision.outcome` is exactly `APPROVE`, `DENY` or `REFER_HUMAN`. `ESCALATED` is a case status only, and requires `escalation_reason` (and carries no decision).
- `underwriting.llm`: `LLMClient` Protocol (`complete`, `structured`) returning text/parsed output plus token usage; `FakeLLM` (scripted, records calls); `OpenAILLMClient` and `FallbackLLMClient` (see [Fallback LLM](#fallback-llm-openai)); `FoundryLLMClient` (structured output via tool use; errors mapped to retryable `LLMTimeoutError` / `LLMTransientError` (incl. 408/409/429/5xx and transport errors) / `LLMSchemaError`; output cut at `max_tokens` raises non-retryable `LLMTruncatedError`; if the model answers in text instead of calling the tool, a JSON object is parsed from it).
- `config/pricing.yaml`: per-model token prices in USD per million tokens, supplied by the project owner (never guessed). Each span is priced by the model that answered it; a model with no entry or blank prices raises `PricingNotConfiguredError`. `default_model` prices older traces that name no model. The file is found relative to the repo, not the cwd; override with `UW_PRICING_PATH`.
- Live calls need `UW_FOUNDRY_ENDPOINT` and `UW_FOUNDRY_API_KEY` (see `.env.example`); unit tests never call the network.

## Fallback LLM (OpenAI)

An extra ticket beyond the W8 brief (SAN-61). If Azure AI Foundry is unavailable, a second adapter behind the same `LLMClient` port (`OpenAILLMClient`, a different vendor and model family) answers instead, so cases keep flowing. No agent code changes.

**Configuration** (all optional; see [.env.example](.env.example)). The fallback is off unless a key is set.

| Variable | Meaning |
|---|---|
| `UW_OPENAI_API_KEY` | OpenAI key. Without it there is no fallback. |
| `UW_FALLBACK_MODEL` | Model to use; it must support function tools on chat completions. No default; `gpt-5.5` is the one tested. A key without a model fails at startup. |
| `UW_FALLBACK_ENABLED` | `false` switches the fallback off even when a key is set (default `true`). |
| `UW_FALLBACK_FAILURE_THRESHOLD` / `UW_FALLBACK_COOLDOWN_SECONDS` | Circuit breaker: 3 consecutive primary outages, then skip the primary for 60s. |

Also add the model's prices to `config/pricing.yaml`; a case that used the fallback cannot be costed without them.

**Behaviour.**

- Failover happens only on a provider outage (timeout, connection error, 429, 5xx). Schema, truncation, auth and bad-request errors are about our prompt or schema, so they are not retried on the other vendor.
- After the threshold of consecutive primary outages the primary is skipped for the cooldown, so a long outage does not add a full Foundry timeout to every call. After the cooldown one probe call decides whether to switch back.
- If the fallback also fails, the existing retry-then-escalate applies: 3 attempts, then `ESCALATED` with a reason and no decision.
- A decision made on the fallback is not changed into a referral. It is made visible: each trace span records `model` and `fallback`, trace files show `model X  FALLBACK`, and `CaseState.fallback_models` lists the models. Details in [docs/design.md](docs/design.md) section 6.

**Demo.** `python -m underwriting.run_cases approve --primary-down` simulates a Foundry outage (every primary call times out) and runs the case on the fallback; its trace file header says so. It needs the fallback configured.

**Data protection.** Whenever the fallback answers, the applicant data in the prompt is sent to a second vendor (OpenAI). This is on top of the redaction and agreement requirements for real data in design.md section 5; the data in this project is synthetic.

**Model choice and a first run.** `gpt-5.5` works with this adapter on chat completions. `gpt-6.2-sol` does not: with its default reasoning OpenAI rejects function tools on `/v1/chat/completions` (400), and it also rejects `reasoning_effort=none`, so it would need the Responses API, which the adapter does not use.

The three scenarios were run with `--primary-down` on `gpt-5.5` (traces in [docs/traces/fallback/](docs/traces/fallback/), Foundry traces in [docs/traces/](docs/traces/)):

| Scenario | Foundry | Fallback (`gpt-5.5`) | Latency (s) F / fallback | Cost (USD) fallback |
|---|---|---|---|---|
| clean_approve | APPROVE, score 0 LOW | APPROVE, score 0 LOW | 6.7 / 13.7 | 0.0389 |
| old_roof | REFER_HUMAN, score 190 LOW | REFER_HUMAN, score 190 LOW | 9.4 / 18.0 | 0.0506 |
| severe_multi_hazard | DENY, score 920 SEVERE | DENY, score 920 SEVERE | 9.6 / 24.8 | 0.0692 |

All three outcomes matched, and every span is flagged `FALLBACK`. This is one run of three cases, not a quality comparison: the score and tier come from the deterministic scorecard, so they agree by construction. What the model can change is the intake extraction, the factor explanations, an adjustment of at most 50 points, and the recommendation text, and those were not compared line by line. The fallback was about 2 to 2.6 times slower end to end here. Its token counts are lower than Foundry's for the same cases (about 3.2k against 7.2k input per case); we did not investigate why, so do not read the lower cost as a like-for-like saving.

**Known limits.** OpenAI may score other cases differently from Foundry. A span that mixes models would be priced at its last model's rate (the four agents make one call each, so this does not happen today). The circuit breaker is per process.

## API and CLI

```bash
uv run python -m underwriting.run_cases                 # approve, refer, deny; traces to docs/traces/
uv run python -m underwriting.run_cases approve --inject-fault risk_scoring_agent   # retry 3 times, then ESCALATED
uv run python scripts/report_cost.py                    # cost and latency per case from the traces
uv run uvicorn underwriting.api.server:create --factory --port 8000   # API and web UI
```

`--rerun` runs an application that already has a case again as a new case; `--primary-down` demos the fallback model. The API serves `/health`, `/scenarios`, `/me`, `/auth/login`, `/auth/logout`, `POST /applications`, `GET /cases`, `GET /cases/{id}`, `GET /cases/{id}/trace` and `GET /applications/{id}/cases`.

## Risk scoring

`risk_scoring_agent` (`src/underwriting/agents/risk.py`) scores with the deterministic, versioned `config/scorecard.yaml` (higher = riskier, 0-1000; tiers LOW/MODERATE/HIGH/SEVERE). One LLM call explains each factor and may propose an adjustment of at most +/-50 points; it is applied, always flagged `LLM_ADJUSTMENT`, and can raise but never lower the tier. Hard-stop triggers (vacant home, flood zone V/VE) and referral flags (undisclosed claim, coverage above replacement cost) are returned for the recommendation guardrail. Run its unit test with `uv run pytest tests/unit/agents/test_risk_scoring_agent.py -v`.

## Mock vendors and synthetic scenarios

`src/mock_vendors` is a separate FastAPI service (compose service `mock-vendors`, port 8001) that stands in for third-party data vendors. Payload shapes are modelled on publicly described vendor concepts, not copied from licensed schemas.

| Endpoint | Vendor concept | Format |
|---|---|---|
| `GET /clue/property-claims` | C.L.U.E.-style claims history | XML |
| `GET /property/attributes` | property attributes + replacement cost | JSON |
| `GET /flood/zone` | FEMA flood zone | JSON |
| `GET /wildfire/score` | wildfire risk score | JSON |
| `GET /ppc/lookup` | ISO PPC class 1-10 | JSON |
| `GET /wind-hail/exposure` | wind/hail exposure | JSON |
| `GET /insurance-score` | insurance score band | JSON |
| `GET /scenarios`, `GET /health` | scenario index, liveness | JSON |

All vendor routes take `?application_id=`. Fixtures live in `data/synthetic/scenarios/*.json` (15 scenarios: approve / deny / refer edge cases plus two failure scenarios, each with `expected_outcome`; override the folder with `MOCK_VENDORS_DATA_DIR`). Fault injection:

- per request: header `X-Mock-Latency-Ms: <0-600000>` (`0` overrides a fixture delay) and/or `X-Mock-Fault: 5xx|malformed` (other values return 422);
- per scenario: a `faults` entry per vendor (`provider_timeout` hangs the PPC vendor 30s; `malformed_provider_response` truncates the property body).

Fixtures are validated at startup: a missing or empty data folder, duplicate `key` / `application_id`, or a scenario without all seven vendor sections stops the service with an error instead of serving 404s.

Run it with `docker compose up mock-vendors` or `make mock-vendors`.

## Web UI (demo)

A small web UI is served by the same FastAPI app: plain HTML, CSS and JS in `src/underwriting/api/static/`, no build step.

> **Demo-grade auth, not production auth.** Two seeded users, no registration, password reset or lockout, and HTTPS is not enforced. Sessions are signed cookies; logout also revokes that cookie's token in memory, so a copied cookie stops working, but the revocation list is lost on restart. Do not expose it to the internet.

### Setup

1. **Install and start Postgres** (once): `uv sync`, then `docker compose up -d postgres`.
2. **Create `.env`**: `cp .env.example .env`, then set these (the app refuses to start without the three login settings):

   | Setting | What to put |
   |---|---|
   | `UW_FOUNDRY_ENDPOINT`, `UW_FOUNDRY_API_KEY` | Your Azure AI Foundry endpoint and key (submitting an application calls the model) |
   | `UW_SESSION_SECRET` | 32+ random characters, for example `openssl rand -hex 32` |
   | `UW_APPLICANT_PASSWORD` | Password for the `applicant` login (choose one) |
   | `UW_UNDERWRITER_PASSWORD` | Password for the `underwriter` login (choose one) |

   Optional: `LANGSMITH_*` for LangSmith traces, `UW_COOKIE_SECURE=true` behind HTTPS, `UW_SESSION_TTL_SECONDS` (default 28800, 8 hours).
3. **Migrate the database**: `uv run alembic upgrade head` (run it again after every pull; migration 0004 adds `cases.submitted_by`).
4. **Start the server**:

```bash
uv run uvicorn underwriting.api.server:create --factory --port 8000
```

5. **Sign in** at <http://localhost:8000> as `applicant` or `underwriter` with the passwords from `.env`. As the applicant, pick a synthetic sample to fill the form and submit; then sign in as the underwriter to see the case with its score, factors and trace. The mock vendors run inside the app, so no other service is needed.


| Login | Can do | Cannot do |
|---|---|---|
| `applicant` | Submit an application (or fill the form from a synthetic sample), see the status of their own cases | See a score, factors, trace, escalation reason or model names; read another user's case |
| `underwriter` | List every current case (referred and escalated first, filter by status), open a case for its decision, score, factors, enrichment, escalation reason, fallback flag and full trace | Submit applications; change a case (read-only) |

The applicant sees only: approved, denied (with a generic reason), or "under review". Referred and escalated cases both read "under review". This is enforced in the API (a separate response model), not just hidden in the page. A submit takes about 7 to 10 seconds because the pipeline runs inside the request, so the button is disabled while it runs; the endpoint is not idempotent (a second POST creates a second case).

## Running the pipeline live

Tests need no keys. A live run calls Azure AI Foundry and stores cases in Postgres.

```bash
cp .env.example .env                # set UW_FOUNDRY_ENDPOINT and UW_FOUNDRY_API_KEY; optional LANGSMITH_* for LangSmith
docker compose up -d postgres      # run_cases calls the mock vendors in-process; the mock-vendors service is optional
uv run alembic upgrade head         # run again after pulling: new migrations add columns
uv run python -m underwriting.run_cases approve refer deny --out docs/traces --rerun
uv run python scripts/report_cost.py
```

Without `--rerun`, `run_cases` skips an application that already has a finished case (and checks its stored outcome). A `ProgrammingError ... column does not exist` means the database is behind: run `alembic upgrade head`. Each run writes a trace file per application to `docs/traces/` and, when `LANGSMITH_TRACING=true`, sends the same spans to LangSmith. To read a stored case's trace: `uv run python -m underwriting.tracing <case_id>`.

## Tracing

Every agent attempt is one span: agent, input received, output produced, start time, duration, input and output tokens, status, attempt number, and the model that answered. Spans go to the `trace_spans` table (keyed by `case_id`) and, if enabled, to LangSmith; a tracing failure never fails a case. Code: `src/underwriting/tracing/`. Rationale and the PII decision: [docs/design.md](docs/design.md) section 5. Captured traces for three applications: [docs/traces/](docs/traces/). Cost and latency from them: [docs/cost_latency.md](docs/cost_latency.md) (batch-suitable, not real-time).

## Failure handling

Each agent node runs up to 3 attempts with exponential backoff (0.5 s, then 1 s). Only transient errors are retried (timeouts, rate limits, 5xx, malformed model output). If attempts run out, the case is set to `ESCALATED` with a reason, completed sections are kept, no recommendation is issued, and nothing crashes. Demo: `uv run python -m underwriting.run_cases approve --inject-fault risk_scoring_agent --rerun`. Code: `src/underwriting/pipeline/resilience.py`; details in [docs/design.md](docs/design.md) section 6.

## CI

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs on every push and pull request to `main`: lint (ruff), type check (mypy), unit tests with an 85% coverage gate, integration tests against a Postgres service, and a Docker build of the dev and runtime images. CI uses `FakeLLM` only, so it needs no secrets and makes no network calls to a model. A manual `live-smoke` job (workflow dispatch) calls the real Foundry deployment.

## Future scope

Tracing meets the lab's observability need. Not built, and out of scope for the lab:

- **Metrics:** Prometheus or OpenTelemetry counters and histograms (error, escalation and fallback rates, latency percentiles). Today cost and latency come only from `scripts/report_cost.py`, run after the fact.
- **Structured logs:** JSON logs carrying `case_id`, instead of plain `logging`.
- **Health checks:** a readiness check that tests the database and the model endpoint. `/health` is liveness only.
- **Alerting and dashboards:** alerts on escalation spikes, fallback use and cost per case.
- **Before real applicant data:** PII redaction in spans, a retention period for `trace_spans`, and a data-processing agreement with LangSmith ([docs/design.md](docs/design.md) section 5).

## Quickstart (Docker)

Prerequisite: Docker with Compose.

```bash
cp .env.example .env              # optional for tests; needed for live runs (see below)
docker compose run --rm app make test      # lint + type check + unit tests
docker compose run --rm app make check     # also runs integration tests (needs Postgres)
docker compose down                        # stop services
```

## Local development (without Docker)

Prerequisite: [uv](https://docs.astral.sh/uv/).

```bash
uv sync                # creates .venv with Python 3.12 and installs locked deps
uv run make test       # lint + mypy + unit tests
uv run make format     # auto-fix lint issues and format
```

## Make targets

| Target | What it does |
|---|---|
| `make lint` | ruff lint and format check |
| `make typecheck` | mypy (strict) on `src/` |
| `make unit` | unit tests with coverage (no network, no services) |
| `make integration` | tests marked `integration` (need Postgres) |
| `make test` | lint + typecheck + unit (default in the container) |
| `make check` | `test` + integration |
| `make docker-test` | `make check` inside Docker (compose brings up Postgres) |
| `make live-traces` | run approve/refer/deny live and write traces to `docs/traces/` (needs Foundry settings) |
| `make mock-vendors` | run the mock vendor service on :8001 |

## Configuration

Settings are read from `UW_*` environment variables or a git-ignored `.env` file; see [.env.example](.env.example). Never commit real keys.

## Development workflow

TDD: write a failing test, make it pass, refactor. Branches and commits reference the Linear ticket id (`SAN-NN`).
