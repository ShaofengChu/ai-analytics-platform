"""M2 Acceptance Tests: Semantic Layer, Official MCP, Pure Gemini Gateway & Langfuse (EDD v2.1).

Verifies:
1. Local semantic layer & MetricFlow (8 core certified metrics, SemanticManifestValidator 0 errors,
   live query parity < 0.01% vs Power BI mart baseline).
2. Official MCP integration (`mcp-toolbox` HTTP MCP, `dbt-mcp` stdio MCP, `context-mcp` FastMCP).
3. `agent/guards.py` (SQLGlot read-only AST, certified allowlist, RBAC, 500MB dry_run cap).
4. `agent/llm.py` (pure Gemini gateway, token-bucket rate limiter, 429 exponential backoff,
   live generate + 1536-dim embedding + 2nd call 100% cache hit / 0 cloud quota).
5. Self-hosted Langfuse v3 health, SDK auth_check, traces & tokens via Public API.
6. 30-question JA/EN golden set + two consecutive `eval/run_eval.py` runs (pass >= 85%,
   max batch error < 0.01%, Run 2 cache hit rate = 100% and cloud quota = 0).
7. Architecture red-line compliance (no sqlite/ollama/jieba/insertAll, no hardcoded BQ tables in agent/).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import psycopg
import pytest
import yaml
from metricflow_semantics.model.dbt_manifest_parser import parse_manifest_from_dbt_generated_manifest
from metricflow_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator

from agent.cache import PostgresExecutionCache
from agent.guards import (
    MAX_BYTES_BILLED_CAP,
    CertifiedCatalog,
    QueryCostLimitExceededError,
    ReadOnlyViolationError,
    RoleAccessDeniedError,
    UnauthorizedTableError,
    dry_run_bigquery,
    validate_sql_query,
)
from agent.llm import GeminiGateway, TokenBucketRateLimiter
from agent.mcp.clients import call_toolbox_tool, list_dbt_mcp_tools, list_toolbox_tools
from agent.observability import ObservabilityManager
from agent.semantic import MetricFlowService
from eval.run_eval import run_eval

ROOT_DIR = Path(__file__).resolve().parent.parent
SEMANTIC_MANIFEST_PATH = ROOT_DIR / "dbt" / "target" / "semantic_manifest.json"
GOLDEN_SET_PATH = ROOT_DIR / "eval" / "golden_set_ja_en.yaml"


# ==============================================================================
# 1. Local Semantic Layer & MetricFlow
# ==============================================================================
def test_semantic_manifest_valid_and_has_8_core_metrics() -> None:
    assert SEMANTIC_MANIFEST_PATH.exists(), "dbt/target/semantic_manifest.json missing"
    raw = SEMANTIC_MANIFEST_PATH.read_text(encoding="utf-8")
    parsed_json = json.loads(raw)

    pydantic_manifest = parse_manifest_from_dbt_generated_manifest(raw)
    validator = SemanticManifestValidator()
    results = validator.validate_semantic_manifest(pydantic_manifest)
    assert not results.errors, f"SemanticManifestValidator errors: {results.errors}"

    core_metrics = [
        m["name"]
        for m in parsed_json.get("metrics", [])
        if (m.get("config") or {}).get("meta", {}).get("metric_tier") == "core"
        and (m.get("config") or {}).get("meta", {}).get("certified") is True
    ]
    assert len(core_metrics) == 8, f"Expected 8 core certified metrics, got {core_metrics}"


def test_metricflow_live_query_matches_powerbi_mart_baseline() -> None:
    catalog = CertifiedCatalog.from_dbt_artifacts()
    mf = MetricFlowService(catalog=catalog)

    mf_res = mf.run_metric(
        metrics=["net_revenue", "return_rate"],
        group_by=["order_item__product_category"],
        start_time="2024-10-01",
        end_time="2024-12-31",
        role="analyst",
    )
    assert mf_res.rows, "MetricFlow returned 0 rows for Q4 2024"

    mart_rel = catalog.resolve_relation("mart_daily_category_kpis")
    baseline_sql = f"""
        SELECT
            product_category AS order_item__product_category,
            SUM(net_revenue_usd) AS net_revenue,
            SAFE_DIVIDE(SUM(returned_item_count), SUM(non_cancelled_item_count)) AS return_rate
        FROM {mart_rel}
        WHERE metric_date BETWEEN DATE('2024-10-01') AND DATE('2024-12-31')
        GROUP BY product_category
    """
    base_res = mf.executor.execute_sql(sql=baseline_sql, role="analyst", cache_namespace="eval_ground_truth")
    base_map = {r["order_item__product_category"]: r for r in base_res.rows}

    for row in mf_res.rows:
        cat = row["order_item__product_category"]
        assert cat in base_map, f"Category '{cat}' missing in baseline"
        for col in ("net_revenue", "return_rate"):
            a = float(row[col] or 0.0)
            b = float(base_map[cat][col] or 0.0)
            rel_err_pct = (abs(a - b) / abs(b) * 100.0) if abs(b) > 1e-12 else 0.0
            assert rel_err_pct < 0.01, f"{cat}.{col} rel_err={rel_err_pct:.6f}% >= 0.01%"


# ==============================================================================
# 2. Official MCP Integration (`mcp-toolbox`, `dbt-mcp`, `context-mcp`)
# ==============================================================================
def test_mcp_toolbox_live_tools_and_query() -> None:
    tools = list_toolbox_tools()
    tool_names = {t["name"] for t in tools}
    for expected in (
        "bq_list_certified_tables",
        "bq_get_certified_table_schema",
        "bq_category_kpi_summary",
        "bq_monthly_kpi_trend",
        "bq_country_kpi_breakdown",
    ):
        assert expected in tool_names, f"Missing mcp-toolbox tool '{expected}'. Found: {tool_names}"

    result = call_toolbox_tool(
        "bq_category_kpi_summary",
        {"start_date": "2024-10-01", "end_date": "2024-12-31"},
    )
    assert result, "bq_category_kpi_summary returned empty result"


def test_dbt_mcp_local_stdio_handshake() -> None:
    tools = list_dbt_mcp_tools()
    assert len(tools) > 0, "dbt-mcp returned 0 tools"


def test_context_mcp_fastmcp_tools_registered() -> None:
    import asyncio
    from agent.mcp.context_server import mcp as context_mcp

    tools = asyncio.run(context_mcp.list_tools())
    tool_names = {t.name for t in tools}
    for expected in ("list_certified_assets", "run_metric", "run_safe_sql", "query_realtime_metrics"):
        assert expected in tool_names, f"Missing context-mcp tool '{expected}'. Found: {tool_names}"


# ==============================================================================
# 3. Security & Cost Guardrails (`agent/guards.py`)
# ==============================================================================
def test_guards_ast_allowlist_rbac_and_cost_cap() -> None:
    catalog = CertifiedCatalog.from_dbt_artifacts()
    mart_rel = catalog.resolve_relation("mart_daily_category_kpis")
    users_rel = catalog.resolve_relation("dim_users")

    # Allowed certified query
    refs = validate_sql_query(f"SELECT product_category FROM {mart_rel} LIMIT 5", role="analyst", catalog=catalog)
    assert refs

    # Block DML / DDL / multi-statement
    for bad_sql in (
        f"DELETE FROM {mart_rel} WHERE 1=1",
        f"DROP TABLE {mart_rel}",
        f"SELECT 1 FROM {mart_rel}; SELECT 2 FROM {mart_rel}",
        f"CREATE TABLE x AS SELECT * FROM {mart_rel}",
    ):
        with pytest.raises(ReadOnlyViolationError):
            validate_sql_query(bad_sql, role="analyst", catalog=catalog)

    # Block uncertified staging / raw stream / public tables
    for unauth_sql in (
        "SELECT * FROM `valued-visitor-372103.ai_analytics_staging.stg_orders` LIMIT 1",
        "SELECT * FROM `valued-visitor-372103.ai_analytics_raw_stream.raw_stream_orders` LIMIT 1",
        "SELECT * FROM `bigquery-public-data.thelook_ecommerce.orders` LIMIT 1",
    ):
        with pytest.raises(UnauthorizedTableError):
            validate_sql_query(unauth_sql, role="analyst", catalog=catalog)

    # Block RBAC violation (ops denied on dim_users)
    with pytest.raises(RoleAccessDeniedError):
        validate_sql_query(f"SELECT user_id FROM {users_rel} LIMIT 1", role="ops", catalog=catalog)

    # Simulated dry_run >= 500MB rejection
    mock_client = MagicMock()
    mock_job = MagicMock()
    mock_job.total_bytes_processed = MAX_BYTES_BILLED_CAP + 1
    mock_client.query.return_value = mock_job
    with pytest.raises(QueryCostLimitExceededError):
        dry_run_bigquery(mock_client, f"SELECT * FROM {mart_rel}", max_bytes=MAX_BYTES_BILLED_CAP)


# ==============================================================================
# 4. Pure Gemini API Gateway (`agent/llm.py`)
# ==============================================================================
def test_gemini_gateway_backoff_retry_and_cache_hit() -> None:
    # Simulated 429 retry
    mock_client = MagicMock()
    call_count = {"n": 0}

    def _flaky_generate(model: str, contents: str, config: object) -> object:
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED simulated")
        return SimpleNamespace(
            text="RETRY_OK",
            usage_metadata=SimpleNamespace(prompt_token_count=4, candidates_token_count=2, total_token_count=6),
        )

    mock_client.models.generate_content.side_effect = _flaky_generate
    fake_cache = MagicMock()
    fake_cache.get.return_value = None
    gw_retry = GeminiGateway(
        api_key="test",
        cache=fake_cache,
        observability=ObservabilityManager(enabled=False),
        rate_limiter=TokenBucketRateLimiter(rpm=600, tpm=1_000_000),
        client=mock_client,
        max_retries=2,
        base_backoff_s=0.01,
        max_backoff_s=0.02,
    )
    resp_retry = gw_retry.generate("test backoff prompt", tier="fast")
    assert resp_retry.text == "RETRY_OK"
    assert call_count["n"] == 2

    # Live Gemini generate + embedding + 100% cache hit on 2nd call
    cache = PostgresExecutionCache()
    gw = GeminiGateway(cache=cache)
    unique_prompt = "M2_CACHE_PROBE: Reply strictly with PONG."
    r1 = gw.generate(unique_prompt, tier="fast", trace_name="m2_cache_probe")
    assert r1.text
    gw.reset_stats()
    r2 = gw.generate(unique_prompt, tier="fast", trace_name="m2_cache_probe")
    assert r2.cache_hit is True
    assert r2.cloud_api_called is False
    assert r2.cloud_tokens_consumed == 0
    assert gw.get_stats()["gemini_api_calls"] == 0

    emb_texts = ["M2_EMBED_PROBE: 日本語テスト返品率"]
    e1 = gw.embed_texts(emb_texts, task_type="RETRIEVAL_QUERY", output_dimensionality=1536)
    assert len(e1.embeddings) == 1 and len(e1.embeddings[0]) == 1536
    e2 = gw.embed_texts(emb_texts, task_type="RETRIEVAL_QUERY", output_dimensionality=1536)
    assert e2.cache_hit_rate == 1.0
    assert e2.cloud_api_calls == 0


# ==============================================================================
# 5. Self-Hosted Langfuse v3 Observability
# ==============================================================================
def test_langfuse_health_auth_and_traces() -> None:
    obs = ObservabilityManager()
    health = httpx.get(f"{obs.host}/api/public/health", timeout=5.0)
    assert health.status_code == 200, f"Langfuse health check returned {health.status_code}"
    assert obs.auth_check() is True, "Langfuse SDK auth_check() failed"

    traces = obs.fetch_recent_traces(limit=20)
    assert len(traces) > 0, "Expected recorded traces in self-hosted Langfuse"


# ==============================================================================
# 6. Golden Set (30 JA/EN) & Double Eval Cache Guarantee
# ==============================================================================
def test_golden_set_and_double_eval_zero_quota_on_second_run() -> None:
    items = yaml.safe_load(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    m2_items = [i for i in items if i.get("stage") == "M2"]
    assert len(m2_items) == 30, f"Expected 30 M2 questions, found {len(m2_items)}"
    assert sum(1 for i in m2_items if i["lang"] == "ja") == 15
    assert sum(1 for i in m2_items if i["lang"] == "en") == 15

    # Run 1 (populates/warms cache if cold)
    s1 = run_eval(stage="M2", strategy_tag="m2_pytest_run1", sync_dataset=False)
    assert s1["pass_rate"] >= 0.85, f"Run 1 pass rate {s1['pass_rate']} < 0.85"
    assert s1["max_batch_error_pct"] < 0.01, f"Run 1 max batch error {s1['max_batch_error_pct']}% >= 0.01%"

    # Run 2 (must achieve 100% cache hit rate and 0 cloud consumption)
    s2 = run_eval(stage="M2", strategy_tag="m2_pytest_run2", sync_dataset=False)
    assert s2["pass_rate"] >= 0.85
    assert s2["max_batch_error_pct"] < 0.01
    assert s2["overall_cache_stats"]["hit_rate"] == 1.0, (
        f"Run 2 cache hit rate was {s2['overall_cache_stats']['hit_rate']} (expected 1.0)"
    )
    assert s2["llm_stats"]["gemini_api_calls"] == 0
    assert s2["llm_stats"]["gemini_cloud_tokens"] == 0
    assert s2["bq_stats"]["bq_queries_executed"] == 0
    assert s2["bq_stats"]["bq_bytes_billed"] == 0

    with psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        user=os.getenv("POSTGRES_USER", "ai_analytics"),
        password=os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
        dbname=os.getenv("POSTGRES_DB", "ai_analytics"),
        connect_timeout=5,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM eval_runs WHERE milestone = 'M2'")
            assert cur.fetchone()[0] >= 30


# ==============================================================================
# 7. Architecture Red-Line & Zero Hardcoded BQ Tables Check
# ==============================================================================
def test_m2_no_forbidden_libs_or_hardcoded_bq_tables() -> None:
    forbidden_patterns = [
        (re.compile(r"tabledata\.insertAll", re.IGNORECASE), "Legacy BigQuery Streaming Insert"),
        (re.compile(r"\binsert_rows_json\b", re.IGNORECASE), "Legacy BigQuery insert_rows_json"),
        (re.compile(r"\bjieba\b", re.IGNORECASE), "Chinese tokenizer jieba"),
        (re.compile(r"\bollama\b", re.IGNORECASE), "Local Ollama runtime"),
        (re.compile(r"\bsqlite\b", re.IGNORECASE), "SQLite toy database"),
    ]
    hardcoded_bq_pattern = re.compile(
        r"(ai_analytics_marts\.|mart_order_items|mart_daily_category_kpis|dim_products|dim_users|thelook_ecommerce)",
        re.IGNORECASE,
    )

    scan_roots = [
        ROOT_DIR / "agent",
        ROOT_DIR / "eval",
        ROOT_DIR / "mcp_config",
        ROOT_DIR / "dbt" / "semantic_models",
        ROOT_DIR / "dbt" / "models" / "semantic",
    ]
    for root in scan_roots:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in {".py", ".yml", ".yaml", ".json", ".sql"}:
                continue
            content = path.read_text(encoding="utf-8", errors="ignore")
            for pattern, label in forbidden_patterns:
                assert not pattern.search(content), f"Forbidden '{label}' found in {path}"
            if (ROOT_DIR / "agent") in path.parents:
                assert not hardcoded_bq_pattern.search(content), (
                    f"Hardcoded physical BigQuery table name found in {path}"
                )
