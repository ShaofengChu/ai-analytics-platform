"""M1 Foundation Acceptance Tests (EDD v2.1).

Verifies:
1. All Docker Compose profiles (core, streaming, observability, observability-lite, graph, catalog, lakehouse).
2. Live Core infrastructure health (PostgreSQL 16 schemas + Qdrant readyz).
3. dbt BigQuery 500MB guardrails, Staging vs Certified Marts contracts, SCD2 snapshot, and singular tests.
4. Architecture red-line compliance (no sqlite, ollama, jieba, or legacy BigQuery insertAll).
5. Live dbt build run_results.json verification when present.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import httpx
import psycopg
import pytest
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
DBT_DIR = ROOT_DIR / "dbt"
MANIFEST_PATH = DBT_DIR / "target" / "manifest.json"
RUN_RESULTS_PATH = DBT_DIR / "target" / "run_results.json"

MAX_BYTES_BILLED_CAP = 524_288_000  # 500 MB


def _get_node_meta(node: dict) -> dict:
    """Return merged meta dict from config.meta and top-level meta."""
    config_meta = node.get("config", {}).get("meta", {}) or {}
    top_meta = node.get("meta", {}) or {}
    return {**top_meta, **config_meta}


# ==============================================================================
# 1. Docker Compose Profiles & Production OSS Topology
# ==============================================================================
def test_docker_compose_defines_all_edd_profiles() -> None:
    compose_path = ROOT_DIR / "docker-compose.yml"
    assert compose_path.exists(), "docker-compose.yml is missing"

    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = compose.get("services", {})

    found_profiles: set[str] = set()
    for svc in services.values():
        found_profiles.update(svc.get("profiles", []))

    expected_profiles = {
        "core",
        "streaming",
        "observability",
        "observability-lite",
        "graph",
        "catalog",
        "lakehouse",
    }
    missing = expected_profiles - found_profiles
    assert not missing, f"Missing Docker Compose profiles: {missing}"

    # Verify KRaft Kafka (no ZooKeeper)
    assert "zookeeper" not in services, "ZooKeeper must not be used; Kafka must run in KRaft mode"
    assert "apache/kafka" in services["kafka"]["image"]
    assert "KAFKA_PROCESS_ROLES" in services["kafka"]["environment"]

    # Verify required services across profiles
    for required_svc in [
        "postgres",
        "qdrant",
        "kafka",
        "flink-jobmanager",
        "flink-taskmanager",
        "langfuse-web",
        "langfuse-worker",
        "phoenix",
        "neo4j",
        "openmetadata-server",
        "minio",
    ]:
        assert required_svc in services, f"Required service '{required_svc}' missing from docker-compose.yml"


# ==============================================================================
# 2. Live Core Infrastructure (PostgreSQL 16 + Qdrant)
# ==============================================================================
def test_postgres_core_tables_and_langfuse_db_exist() -> None:
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = int(os.getenv("POSTGRES_PORT", "5432"))
    user = os.getenv("POSTGRES_USER", "ai_analytics")
    password = os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev")
    dbname = os.getenv("POSTGRES_DB", "ai_analytics")

    with psycopg.connect(
        host=host, port=port, user=user, password=password, dbname=dbname, connect_timeout=5
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                """
            )
            tables = {row[0] for row in cur.fetchall()}

            expected_tables = {
                "execution_cache",
                "verified_queries",
                "user_memory",
                "eval_runs",
                "rt_window_metrics",
                "rt_anomaly_alerts",
            }
            missing_tables = expected_tables - tables
            assert not missing_tables, f"Missing PostgreSQL core tables: {missing_tables}"

            cur.execute("SELECT 1 FROM pg_database WHERE datname = 'langfuse'")
            assert cur.fetchone() is not None, "Database 'langfuse' was not initialized"


def test_qdrant_health_and_collections_endpoint() -> None:
    host = os.getenv("QDRANT_HOST", "localhost")
    port = int(os.getenv("QDRANT_PORT", "6333"))
    base_url = f"http://{host}:{port}"

    resp_ready = httpx.get(f"{base_url}/readyz", timeout=5.0)
    assert resp_ready.status_code == 200, f"Qdrant /readyz returned {resp_ready.status_code}"

    resp_cols = httpx.get(f"{base_url}/collections", timeout=5.0)
    assert resp_cols.status_code == 200, f"Qdrant /collections returned {resp_cols.status_code}"
    assert resp_cols.json().get("status") == "ok"


# ==============================================================================
# 3. dbt Guardrails, Certified Contracts, Snapshot & Singular Tests
# ==============================================================================
def test_dbt_profiles_enforces_500mb_cap_and_dual_targets() -> None:
    profiles_path = DBT_DIR / "profiles.yml"
    assert profiles_path.exists(), "dbt/profiles.yml is missing"

    profiles = yaml.safe_load(profiles_path.read_text(encoding="utf-8"))
    outputs = profiles["ai_analytics_platform"]["outputs"]

    for bq_target in ("bigquery", "bigquery_sa"):
        assert bq_target in outputs, f"Missing BigQuery output '{bq_target}' in profiles.yml"
        cfg = outputs[bq_target]
        assert cfg["type"] == "bigquery"
        assert int(cfg["maximum_bytes_billed"]) <= MAX_BYTES_BILLED_CAP
        assert "US" in str(cfg["location"])

    assert "lakehouse" in outputs, "Missing DuckDB 'lakehouse' fallback output in profiles.yml"
    assert outputs["lakehouse"]["type"] == "duckdb"


def test_dbt_manifest_contracts_certified_surface_and_snapshot() -> None:
    assert MANIFEST_PATH.exists(), (
        f"Missing {MANIFEST_PATH}. Run `dbt parse` or `dbt compile` before running M1 tests."
    )
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    nodes = manifest.get("nodes", {})

    models = [n for n in nodes.values() if n.get("resource_type") == "model"]
    staging_models = [m for m in models if "staging" in m.get("fqn", [])]
    marts_models = [m for m in models if "marts" in m.get("fqn", [])]

    assert len(staging_models) >= 5, f"Expected at least 5 staging models, found {len(staging_models)}"
    assert len(marts_models) == 4, f"Expected 4 marts models, found {len(marts_models)}"

    for stg in staging_models:
        assert stg["config"]["materialized"] == "view", f"{stg['name']} must be materialized as view"
        meta = _get_node_meta(stg)
        assert meta.get("certified") is not True, f"Staging model {stg['name']} must NOT be certified"

    for mart in marts_models:
        assert mart["config"]["contract"]["enforced"] is True, (
            f"Mart model {mart['name']} must enforce dbt contract"
        )
        meta = _get_node_meta(mart)
        assert meta.get("certified") is True, f"Mart model {mart['name']} must have meta.certified=true"
        assert meta.get("allowed_roles"), f"Mart model {mart['name']} must declare allowed_roles"
        columns = mart.get("columns", {})
        assert columns, f"Mart model {mart['name']} must declare columns for contract enforcement"
        for col_name, col_def in columns.items():
            assert col_def.get("data_type"), (
                f"Mart model {mart['name']} column '{col_name}' missing data_type"
            )

    mart_order_items = next((m for m in marts_models if m["name"] == "mart_order_items"), None)
    assert mart_order_items is not None
    assert mart_order_items["config"]["materialized"] == "incremental"
    assert mart_order_items["config"]["unique_key"] == "order_item_id"
    assert mart_order_items["config"]["partition_by"]["field"] == "created_date"
    assert "product_category" in mart_order_items["config"]["cluster_by"]

    snapshots = [n for n in nodes.values() if n.get("resource_type") == "snapshot"]
    assert any(s["name"] == "snap_products" for s in snapshots), "SCD2 snapshot 'snap_products' missing"

    singular_tests = [
        n
        for n in nodes.values()
        if n.get("resource_type") == "test" and n.get("test_metadata") is None
    ]
    singular_names = {t["name"] for t in singular_tests}
    assert "assert_mart_order_items_revenue_consistency" in singular_names
    assert "assert_mart_daily_kpis_rate_bounds" in singular_names


# ==============================================================================
# 4. Architecture Red-Line Compliance
# ==============================================================================
def test_no_forbidden_components_in_m1_codebase() -> None:
    forbidden_patterns = [
        (re.compile(r"tabledata\.insertAll", re.IGNORECASE), "Legacy BigQuery Streaming Insert"),
        (re.compile(r"\binsert_rows_json\b", re.IGNORECASE), "Legacy BigQuery insert_rows_json"),
        (re.compile(r"\bjieba\b", re.IGNORECASE), "Chinese tokenizer jieba"),
        (re.compile(r"\bollama\b", re.IGNORECASE), "Local Ollama runtime"),
        (re.compile(r"\bsqlite\b", re.IGNORECASE), "SQLite toy database"),
    ]

    scan_roots = [
        ROOT_DIR / "dbt",
        ROOT_DIR / "postgres",
        ROOT_DIR / "streaming",
        ROOT_DIR / "docker-compose.yml",
        ROOT_DIR / "pyproject.toml",
        ROOT_DIR / "Makefile",
    ]
    files_to_scan: list[Path] = []
    for target in scan_roots:
        if target.is_file():
            files_to_scan.append(target)
        elif target.is_dir():
            for p in target.rglob("*"):
                if p.is_file() and not any(part in {"target", "logs", "dbt_packages"} for part in p.parts):
                    files_to_scan.append(p)

    for path in files_to_scan:
        content = path.read_text(encoding="utf-8", errors="ignore")
        for pattern, label in forbidden_patterns:
            assert not pattern.search(content), f"Forbidden '{label}' found in {path}"


# ==============================================================================
# 5. Live BigQuery `dbt build` Acceptance Gate (when run_results.json exists)
# ==============================================================================
def test_dbt_build_run_results_pass_and_under_500mb() -> None:
    if not RUN_RESULTS_PATH.exists():
        pytest.skip("Awaiting live BigQuery credentials to run `dbt build`")

    run_results = json.loads(RUN_RESULTS_PATH.read_text(encoding="utf-8"))
    if run_results.get("args", {}).get("which") != "build":
        pytest.skip("Latest dbt run_results.json is not from `dbt build`")

    results = run_results.get("results", [])
    assert results, "dbt build produced 0 results"

    for res in results:
        assert res["status"] in {"success", "pass"}, (
            f"dbt node '{res['unique_id']}' failed with status '{res['status']}': {res.get('message')}"
        )
        adapter_resp = res.get("adapter_response", {}) or {}
        bytes_billed = adapter_resp.get("bytes_billed") or adapter_resp.get("bytes_processed") or 0
        assert int(bytes_billed) < MAX_BYTES_BILLED_CAP, (
            f"dbt node '{res['unique_id']}' exceeded 500MB cap: {bytes_billed} bytes"
        )
