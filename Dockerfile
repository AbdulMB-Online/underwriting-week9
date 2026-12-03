# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
WORKDIR /app

# --- dev: includes test/lint tooling; used by compose and CI ---
FROM base AS dev
RUN apt-get update && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen
RUN useradd --create-home app && chown -R app /app
USER app
CMD ["make", "test"]

# --- runtime: production deps only, non-root ---
FROM base AS runtime
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY config ./config
ENV UW_PRICING_PATH=/app/config/pricing.yaml
COPY README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev
RUN useradd --create-home app && chown -R app /app
USER app
CMD ["python", "-c", "import underwriting; print(underwriting.__version__)"]

# --- mock-vendors: fixture-backed vendor APIs (separate container) ---
FROM runtime AS mock-vendors
COPY --chown=app data ./data
ENV MOCK_VENDORS_DATA_DIR=/app/data/synthetic/scenarios
EXPOSE 8001
CMD ["uvicorn", "mock_vendors.app:app", "--host", "0.0.0.0", "--port", "8001"]
