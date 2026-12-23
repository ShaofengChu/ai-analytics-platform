.PHONY: up-core up-stream up-obs up-obs-lite up-mcp up-graph up-catalog up-lakehouse \
        down ps compose-check \
        dbt-debug dbt-parse dbt-compile dbt-build dbt-build-full dbt-test dbt-snapshot \
        mf-validate mf-list \
        init-topics submit-flink produce-anomaly run-bq-sink \
        test-m1 test-m1-5 test-m2 test-m3 test-m4 test-m5 test-m6 test-m7 test-m8 \
        verify-m1 verify-m1-5 verify-m2 verify-m3 verify-m4 verify-m5 verify-m6 verify-m7 verify-m8 \
        rag-sync rag-sync-live seed-verified-queries lint-context \
        build-tree-index compile-wiki sync-graph sync-metadata export-eval-parquet \
        eval eval-m3 eval-m4 eval-m5 eval-m6 eval-m7 eval-m8 ui

-include .env
export

DOCKER_COMPOSE := docker compose
DBT := uv run --env-file .env dbt --project-dir dbt --profiles-dir dbt
PYTEST := uv run --env-file .env pytest

# --- Docker Compose Profiles ---
up-core:
	$(DOCKER_COMPOSE) --profile core up -d

up-stream:
	$(DOCKER_COMPOSE) --profile streaming up -d --build

up-obs:
	$(DOCKER_COMPOSE) --profile observability up -d

up-obs-lite:
	$(DOCKER_COMPOSE) --profile observability-lite up -d

up-mcp:
	$(DOCKER_COMPOSE) --profile mcp up -d

up-graph:
	$(DOCKER_COMPOSE) --profile graph up -d

up-catalog:
	$(DOCKER_COMPOSE) --profile catalog up -d

up-lakehouse:
	$(DOCKER_COMPOSE) --profile lakehouse up -d

down:
	$(DOCKER_COMPOSE) --profile core --profile streaming --profile observability --profile observability-lite --profile mcp --profile graph --profile catalog --profile lakehouse down

ps:
	$(DOCKER_COMPOSE) --profile core --profile streaming --profile observability --profile observability-lite --profile mcp --profile graph --profile catalog --profile lakehouse ps

compose-check:
	$(DOCKER_COMPOSE) --profile core config -q
	$(DOCKER_COMPOSE) --profile streaming config -q
	$(DOCKER_COMPOSE) --profile observability config -q
	$(DOCKER_COMPOSE) --profile observability-lite config -q
	$(DOCKER_COMPOSE) --profile mcp config -q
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

# --- M1.5 Streaming Pipeline (Kafka KRaft + Flink + Storage Write API) ---
init-topics:
	docker exec ai_platform_kafka bash /opt/kafka/topics_init.sh

submit-flink:
	docker exec ai_platform_flink_jm /opt/flink/bin/sql-client.sh -f /opt/flink/jobs/realtime_metrics.sql

produce-anomaly:
	uv run --env-file .env python streaming/event_producer.py --mode anomaly --duration 15 --rate 12

run-bq-sink:
	uv run --env-file .env python streaming/flink_jobs/bq_storage_sink.py --once

# --- M2 Semantic Layer (MetricFlow) ---
mf-validate:
	cd dbt && uv run --env-file ../.env mf validate-configs

mf-list:
	cd dbt && uv run --env-file ../.env mf list metrics

# --- M1, M1.5 & M2 Acceptance Gates ---
test-m1:
	$(PYTEST) tests/test_m1_foundation.py

test-m1-5:
	$(PYTEST) tests/test_m1_5_streaming.py

test-m2:
	$(PYTEST) tests/test_m2_semantic_mcp_llm.py

test-m3:
	$(PYTEST) tests/test_m3_rag_pipeline.py

test-m4:
	$(PYTEST) tests/test_m4_langgraph_sandbox.py

test-m5:
	$(PYTEST) tests/test_m5_memory_verified_lint.py

test-m6:
	$(PYTEST) tests/test_m6_ab_retrieval.py

test-m7:
	$(PYTEST) tests/test_m7_neo4j_lineage.py

test-m8:
	$(PYTEST) tests/test_m8_multiagent_verifier_om_dashboards.py

verify-m1: up-core dbt-debug dbt-build dbt-build test-m1

verify-m1-5: up-core up-stream init-topics submit-flink produce-anomaly run-bq-sink dbt-build test-m1-5

eval:
	uv run --env-file .env python eval/run_eval.py --stage M2

eval-m3:
	uv run --env-file .env python eval/run_eval.py --stage M3

eval-m4:
	uv run --env-file .env python eval/run_eval.py --stage M4

verify-m2: up-core up-obs up-mcp dbt-build mf-validate eval eval test-m2

# --- M3 Production RAG Pipeline (Docling + CocoIndex + Qdrant) ---
rag-sync:
	uv run --env-file .env python -m rag_pipeline

rag-sync-live:
	uv run --env-file .env python -m rag_pipeline --live

verify-m3: up-core up-obs rag-sync rag-sync eval-m3 eval-m3 test-m3

verify-m4: up-core up-obs up-stream rag-sync eval-m4 eval-m4 test-m4

# --- M5 Persistent Memory, Verified Queries & Metric Definition Linter ---
seed-verified-queries:
	uv run --env-file .env python -m agent.memory --seed eval/verified_queries_seed_m5.yaml

lint-context:
	uv run --env-file .env python context_engine/lint_context.py

eval-m5:
	uv run --env-file .env python eval/benchmark_m5.py

verify-m5: up-core up-obs seed-verified-queries lint-context eval-m5 test-m5

# --- M6 3-Way Knowledge Organization A/B Experiment ---
build-tree-index:
	uv run --env-file .env python -m context_engine.retrieval.tree_index --build

compile-wiki:
	uv run --env-file .env python -m context_engine.retrieval.wiki_compiler --compile

eval-m6:
	uv run --env-file .env python eval/compare_runs.py

verify-m6: up-core up-obs build-tree-index compile-wiki eval-m6 test-m6

# --- M7 Neo4j CE Ontology & Multi-Hop Lineage Graph ---
sync-graph:
	uv run --env-file .env python -m context_engine.graph_neo4j --sync

eval-m7:
	uv run --env-file .env python eval/benchmark_m7.py

verify-m7: up-core up-obs up-graph sync-graph eval-m7 test-m7

# --- M8 Multi-Agent Isolation, Verifier, OpenMetadata & Dual Dashboards ---
sync-metadata:
	uv run --env-file .env python -m context_engine.sync_metadata --sync

export-eval-parquet:
	uv run --env-file .env python eval/export_eval_parquet.py

eval-m8:
	uv run --env-file .env python eval/benchmark_m8.py

verify-m8: up-core up-obs up-graph up-catalog sync-metadata eval-m8 export-eval-parquet lint-context test-m8

# --- Streamlit JA/EN Dual Dashboard Frontend ---
ui:
	uv run --env-file .env streamlit run app/streamlit_app.py
