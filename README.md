# Multi-Agent Underwriting Pipeline

A four-agent homeowner's (HO-3) insurance underwriting pipeline: **intake -> enrichment -> risk scoring -> recommendation** (approve / deny / refer to a human underwriter), built for the W8 lab. See [PLAN.md](PLAN.md) for the design and build plan.

> Status: scaffold only. Agents, pipeline and tracing are added ticket by ticket (see the Linear project).

## Technologies

**In place now**

| Area | Technology | Why |
|---|---|---|
| Language | Python 3.12 | LLM/data ecosystem; pinned (`>=3.12,<3.13`) |
| Dependencies | uv + `uv.lock` | Fast, reproducible installs |
| Models/config | Pydantic v2, pydantic-settings | Typed contracts and env-based settings |
| Database | PostgreSQL 16 (Docker) | JSONB, concurrency, same engine as production |
| Containers | Docker, Docker Compose | Same environment locally and in CI |
| Testing | pytest, pytest-asyncio, pytest-cov | TDD, async agents, coverage |
| Quality | ruff (lint + format), mypy (strict) | Consistent style, typed code |
| Build/Make | hatchling, GNU Make | Packaging and one-command workflows |

**Planned (added in later tickets)**

| Area | Technology | Ticket |
|---|---|---|
| LLM | Azure AI Foundry, `claude-opus-5-5-fast` (Anthropic SDK) | [04] |
| Orchestration | LangGraph (`StateGraph`, Postgres checkpointer) | [12]-[14] |
| Tracing | LangSmith + local `trace_spans` table | [11] |
| Data access | SQLAlchemy 2 (async), psycopg 3, Alembic | [06] |
| API | FastAPI, httpx (vendor clients) | [05], [08], [18] |
| Retry | tenacity | [17] |
| CI | GitHub Actions | [02] |

## Design

- [docs/design.md](docs/design.md): state/memory decision (shared state store, not message passing), rationale, the case record, and what each agent reads and produces. Written before any orchestration code.

## Quickstart (Docker)

Prerequisite: Docker with Compose.

```bash
cp .env.example .env              # optional for now; no secrets are needed yet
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

## Configuration

Settings are read from `UW_*` environment variables or a git-ignored `.env` file; see [.env.example](.env.example). Never commit real keys.

## Development workflow

TDD: write a failing test, make it pass, refactor. Branches and commits reference the Linear ticket id (`SAN-NN`).
