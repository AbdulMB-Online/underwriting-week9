.PHONY: lint format typecheck test unit integration check docker-test up down mock-vendors

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

typecheck:
	mypy

unit:
	pytest tests/unit -m "not integration and not live" --cov --cov-report=term-missing

integration:
	pytest tests/integration -m integration

# default target used by the container: everything that needs no external services
test: lint typecheck unit

check: test integration

# run the full suite inside Docker (compose brings up Postgres)
docker-test:
	docker compose run --rm app make check

up:
	docker compose up -d postgres

down:
	docker compose down

# run the mock vendor service locally on :8001
mock-vendors:
	uvicorn mock_vendors.app:app --port 8001 --reload
