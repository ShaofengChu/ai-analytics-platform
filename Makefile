.PHONY: up-core up-stream up-obs up-obs-lite up-graph up-catalog up-lakehouse \
        down ps compose-check \
        dbt-debug dbt-parse dbt-compile dbt-build dbt-build-full dbt-test dbt-snapshot \
        test-m1 verify-m1 rag-sync eval ui

-include .env
export

DOCKER_COMPOSE := docker compose
DBT := uv run --env-file .env dbt --project-dir dbt --profiles-dir dbt
PYTEST := uv run --env-file .env pytest

# --- Docker Compose Profiles ---
up-core:
	$(DOCKER_COMPOSE) --profile core up -d

up-stream:
	$(DOCKER_COMPOSE) --profile streaming up -d

up-obs:
	$(DOCKER_COMPOSE) --profile observability up -d

up-obs-lite:
	$(DOCKER_COMPOSE) --profile observability-lite up -d

up-graph:
	$(DOCKER_COMPOSE) --profile graph up -d

up-catalog:
	$(DOCKER_COMPOSE) --profile catalog up -d

up-lakehouse:
	$(DOCKER_COMPOSE) --profile lakehouse up -d

down:
	$(DOCKER_COMPOSE) --profile core --profile streaming --profile observability --profile observability-lite --profile graph --profile catalog --profile lakehouse down

ps:
	$(DOCKER_COMPOSE) --profile core --profile streaming --profile observability --profile observability-lite --profile graph --profile catalog --profile lakehouse ps

compose-check:
	$(DOCKER_COMPOSE) --profile core config -q
	$(DOCKER_COMPOSE) --profile streaming config -q
	$(DOCKER_COMPOSE) --profile observability config -q
	$(DOCKER_COMPOSE) --profile observability-lite config -q
	$(DOCKER_COMPOSE) --profile graph config -q
	$(DOCKER_COMPOSE) --profile catalog config -q
	$(DOCKER_COMPOSE) --profile lakehouse config -q

# --- dbt Batch & Certified Models ---
dbt-debug:
	$(DBT) debug

dbt-parse:
	$(DBT) parse --show-all-deprecations

dbt-compile:
	$(DBT) compile

dbt-build:
	$(DBT) build

dbt-build-full:
	$(DBT) build --full-refresh

dbt-test:
	$(DBT) test

dbt-snapshot:
	$(DBT) snapshot

# --- M1 Acceptance Gates ---
test-m1:
	$(PYTEST) tests/test_m1_foundation.py

verify-m1: up-core dbt-debug dbt-build dbt-build test-m1

# --- Forward-Compatible Stubs (M2+) ---
rag-sync:
	@echo "rag-sync will be implemented in M3 (Docling + CocoIndex + Qdrant)"

eval:
	@echo "eval will be implemented in M2 (Golden Set JA/EN + Langfuse)"

ui:
	@echo "ui will be implemented in M8 (Streamlit JA/EN Dashboard)"
