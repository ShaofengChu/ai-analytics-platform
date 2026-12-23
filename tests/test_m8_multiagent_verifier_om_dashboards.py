"""M8 Acceptance Tests: Multi-Agent Isolation, Verifier, OpenMetadata & Dual Dashboards (EDD v2.1).

Verifies:
1. Isolated LangGraph sub-graphs (`realtime`, `sql`, `sandbox`, `doc`, `lineage`) + `verifier`
   wired in parent StateGraph; private scratchpad keys never enter `AnalyticsAgentState`.
2. Verifier magnitude & evidence checks + real LangGraph `interrupt()` approval workflow
   persisted via `PostgresSaver` (both Approved and Rejected resume paths).
3. 10-turn continuous JA/EN follow-up token stability (`<= 32,768`, `compaction_count >= 1`).
4. Live OpenMetadata REST API integration (Kafka + Flink/BQ pipelines + BigQuery/dbt + Postgres
   + dual Power BI dashboards + cross-tool lineage + idempotent re-sync).
5. Dual Power BI PBIP/TMDL dashboards + valid Parquet exports covering M2->M8 + 0-error linter.
6. Bilingual JA/EN Streamlit UI (`AppTest`) rendering & one-click alert attribution.
7. GitHub Actions CI regression gate workflow YAML validity.
8. Architecture red-line compliance & zero hardcoded physical BigQuery table names in `agent/` & `app/`.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import duckdb
import psycopg
import yaml
from streamlit.testing.v1 import AppTest

from agent.graph.state import AnalyticsAgentState
from agent.graph.subgraphs import PRIVATE_SCRATCHPAD_KEYS
from agent.graph.verifier import verify_agent_output
from agent.graph.workflow import AnalyticsWorkflow
from context_engine.lint_context import lint_context
from context_engine.sync_metadata import OpenMetadataSyncClient
from eval.benchmark_m8 import REPORT_JSON_PATH, REPORT_MD_PATH
from eval.export_eval_parquet import DEFAULT_EXPORT_DIR

ROOT_DIR = Path(__file__).resolve().parent.parent


def _pg_connect() -> psycopg.Connection:
    host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    if host == "localhost":
        host = "127.0.0.1"
    return psycopg.connect(
        host=host,
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        user=os.getenv("POSTGRES_USER", "ai_analytics"),
        password=os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
        dbname=os.getenv("POSTGRES_DB", "ai_analytics"),
        connect_timeout=5,
    )


def test_multiagent_subgraph_topology_and_state_isolation() -> None:
    expected_nodes = {
        "realtime_subgraph",
        "sql_subgraph",
        "sandbox_subgraph",
        "doc_subgraph",
        "lineage_subgraph",
        "verifier",
    }
    state_keys = set(AnalyticsAgentState.__annotations__.keys())
    leaked = state_keys & PRIVATE_SCRATCHPAD_KEYS
    assert not leaked, f"Private scratchpad keys leaked into AnalyticsAgentState: {leaked}"

    with AnalyticsWorkflow() as wf:
        graph_nodes = set(wf.graph.nodes.keys())
        missing = expected_nodes - graph_nodes
        assert not missing, f"Missing isolated sub-graph / verifier nodes: {missing}"


def test_verifier_magnitude_and_evidence_checks() -> None:
    # 1. Invalid return_rate > 1.0 + negative GMV + net_revenue > gmv -> LOW confidence
    bad_state: AnalyticsAgentState = {
        "question": "Check metrics",
        "tool_calls_executed": ["run_metric"],
        "metric_results": [
            {
                "rows": [
                    {"return_rate": 1.45, "gmv": -100.0, "net_revenue": 250.0, "gross_margin": 300.0}
                ]
            }
        ],
        "citations": [],
        "final_answer": "The return_rate is 145%.",
    }
    bad_rep = verify_agent_output(bad_state)
    assert bad_rep.passed is False
    assert bad_rep.confidence_level == "LOW"
    assert len(bad_rep.failed_checks) >= 4

    # 2. Clean complete evidence -> HIGH confidence
    good_state: AnalyticsAgentState = {
        "question": "Why is Women returning more?",
        "tool_calls_executed": ["query_realtime_metrics", "run_metric", "search_context"],
        "realtime_results": [{"window_metrics": [{"return_rate": 0.42, "gmv_usd": 1200.0}]}],
        "metric_results": [{"rows": [{"return_rate": 0.11, "gmv": 10000.0, "net_revenue": 8900.0, "gross_margin": 4200.0}]}],
        "citations": [
            {"type": "realtime", "reference_watermark_utc": "2026-12-22T00:00:00Z"},
            {"type": "metricflow_sql", "sql": "SELECT 1"},
            {"type": "document", "doc_path": "ja/womens_sizing_change_2026.pdf", "section_path": "Size", "page_number": 1},
        ],
        "final_answer": "Women return_rate in the 15m window is 42.0% vs historical 11.0%.",
    }
    good_rep = verify_agent_output(good_state)
    assert good_rep.passed is True
    assert good_rep.confidence_level == "HIGH"
    assert good_rep.requires_approval is False

    # 3. Cost threshold >= 100MB triggers approval gate
    cost_state: AnalyticsAgentState = dict(good_state)
    cost_state["bq_bytes_billed"] = 150_000_000
    cost_rep = verify_agent_output(cost_state)
    assert cost_rep.requires_approval is True
    assert cost_rep.approval_status == "pending"


def test_verifier_interrupt_approval_approve_and_reject_paths() -> None:
    # Create a temporary test alert row so we never mutate real M1.5 alerts
    test_alert_id = str(uuid.uuid4())
    t_approve = f"test_m8_int_ok_{uuid.uuid4().hex[:8]}"
    t_reject = f"test_m8_int_no_{uuid.uuid4().hex[:8]}"

    with _pg_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rt_anomaly_alerts (alert_id, detected_at, metric_name, dimension_key, current_value, baseline_value, severity, status)
                VALUES (%s, NOW(), 'return_rate_15m', 'product_category=TestM8', 0.45, 0.12, 'WARNING', 'OPEN')
                """,
                (test_alert_id,),
            )
        conn.commit()

    class _StubLLM:
        def __init__(self, real_llm) -> None:
            self.cache = real_llm.cache
            self.observability = real_llm.observability

        def generate(self, prompt: str, tier: str = "fast", **kwargs):
            if kwargs.get("trace_name") == "langgraph_router":
                txt = '{"intent": "doc_search", "rationale": "stub", "tool_plan": []}'
            else:
                txt = "Stub verification summary."
            return SimpleNamespace(
                text=txt,
                model="stub",
                tier=tier,
                input_tokens=5,
                output_tokens=5,
                total_tokens=10,
                cache_hit=True,
                cloud_api_called=False,
                cloud_tokens_consumed=0,
                tokens_saved=10,
                latency_ms=1,
                cache_key="stub",
            )

    try:
        from agent.graph.nodes import AgentServices

        base_svc = AgentServices()
        svc = AgentServices(llm=_StubLLM(base_svc.llm))  # type: ignore[arg-type]

        with AnalyticsWorkflow(services=svc) as wf:
            # Reject path: status stays OPEN
            st_r = wf.invoke(
                question="Resolve test alert",
                role="ops",
                thread_id=t_reject,
                enable_verified_few_shot=False,
                pending_high_risk_action={
                    "action_type": "mark_alert_investigated",
                    "target_id": test_alert_id,
                    "reason": "test reject path",
                },
            )
            assert st_r["interrupted"] is True
            res_r = wf.resume_approval(t_reject, approved=False, reviewer="qa_lead", comment="not verified yet")
            assert res_r["interrupted"] is False
            assert res_r["verification_report"]["approval_status"] == "rejected"
            assert "REJECTED" in res_r["final_answer"]

            with _pg_connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT status FROM rt_anomaly_alerts WHERE alert_id::text = %s", (test_alert_id,))
                    assert cur.fetchone()[0] == "OPEN"

            # Approve path: status transitions to INVESTIGATED
            st_a = wf.invoke(
                question="Mark test alert investigated",
                role="ops",
                thread_id=t_approve,
                enable_verified_few_shot=False,
                pending_high_risk_action={
                    "action_type": "mark_alert_investigated",
                    "target_id": test_alert_id,
                    "reason": "test approve path",
                },
            )
            assert st_a["interrupted"] is True
            res_a = wf.resume_approval(t_approve, approved=True, reviewer="qa_lead", comment="confirmed")
            assert res_a["interrupted"] is False
            assert res_a["verification_report"]["approval_status"] == "approved"
            assert "APPROVED" in res_a["final_answer"]

            with _pg_connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT status FROM rt_anomaly_alerts WHERE alert_id::text = %s", (test_alert_id,))
                    assert cur.fetchone()[0] == "INVESTIGATED"
    finally:
        with _pg_connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM rt_anomaly_alerts WHERE alert_id::text = %s", (test_alert_id,))
                for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                    cur.execute(f"DELETE FROM {tbl} WHERE thread_id IN (%s, %s)", (t_approve, t_reject))
            conn.commit()


def test_openmetadata_live_catalog_lineage_and_idempotency() -> None:
    with OpenMetadataSyncClient() as om:
        ver = om.check_version()
        assert ver.get("version"), "OpenMetadata version endpoint returned empty version"
        r1 = om.sync_all(report_path=None)
        r2 = om.sync_all(report_path=None)

        assert r1["kafka_topics_synced"] == 4
        assert r1["pipelines_synced"] == 2
        assert r1["bigquery_dbt_tables_synced"] >= 10
        assert r1["postgres_tables_synced"] == 6
        assert r1["powerbi_dashboards_synced"] == 2
        assert r1["lineage_edges_synced"] >= 15
        assert r1["verified_lineage"]["business_dashboard_upstream_edges"] >= 1
        assert r1["verified_lineage"]["agent_monitor_upstream_edges"] >= 1

        # Idempotent re-sync yields identical counts
        for k in (
            "kafka_topics_synced",
            "pipelines_synced",
            "bigquery_dbt_tables_synced",
            "postgres_tables_synced",
            "powerbi_dashboards_synced",
            "lineage_edges_synced",
        ):
            assert r2[k] == r1[k], f"Non-idempotent OpenMetadata sync count for {k}: {r1[k]} vs {r2[k]}"


def test_powerbi_pbip_parquet_export_and_linter() -> None:
    for pbip in ("business_dashboard.pbip", "agent_monitor.pbip"):
        base = ROOT_DIR / "powerbi" / pbip
        assert (base / pbip).exists()
        assert (base / "SemanticModel" / "definition.pbism").exists()
        assert (base / "SemanticModel" / "definition" / "model.tmdl").exists()
        assert (base / "Report" / "definition.pbir").exists()
        rpt = json.loads((base / "Report" / "report.json").read_text(encoding="utf-8"))
        assert rpt.get("sections")

    for fname in ("eval_runs.parquet", "milestone_summary.parquet", "quota_and_cache_summary.parquet"):
        p = DEFAULT_EXPORT_DIR / fname
        assert p.exists(), f"Missing exported Parquet file: {p}"
        cnt = duckdb.execute(f"SELECT COUNT(*) FROM '{p.as_posix()}'").fetchone()[0]
        assert cnt >= 1, f"Empty Parquet file: {p}"

    ms_path = DEFAULT_EXPORT_DIR / "milestone_summary.parquet"
    milestones = {
        str(r[0])
        for r in duckdb.execute(f"SELECT milestone FROM '{ms_path.as_posix()}'").fetchall()
    }
    for expected in ("M2", "M3", "M4", "M5", "M6", "M7", "M8"):
        assert expected in milestones, f"Missing milestone '{expected}' in milestone_summary.parquet (got {milestones})"

    lint_rep = lint_context()
    assert lint_rep.error_count == 0, f"lint_context errors: {[c.to_dict() for c in lint_rep.conflicts]}"


def test_m8_benchmark_report_and_10turn_stability() -> None:
    assert REPORT_JSON_PATH.exists(), "Run `make eval-m8` first."
    assert REPORT_MD_PATH.exists(), "Missing eval/m8_report.md"

    report = json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))
    st = report["ten_turn_stability"]
    assert st["turns_completed"] == 10
    assert st["max_window_tokens"] <= 32768
    assert st["final_compaction_count"] >= 1
    assert st["stability_passed"] is True

    r2 = report["m8_golden_run2"]
    assert r2["total_questions"] == 10
    assert r2["pass_rate"] >= 0.85
    assert r2["cache_hit_rate"] >= 0.95
    assert r2["gemini_api_calls"] == 0
    assert r2["bq_queries_executed"] == 0

    aa = report["alert_attribution"]
    assert aa["passed"] is True
    assert aa["verifier_passed"] is True


def test_streamlit_apptest_ja_en_and_one_click_alert_attribution() -> None:
    app_path = str(ROOT_DIR / "app" / "streamlit_app.py")
    at = AppTest.from_file(app_path, default_timeout=60).run()
    assert not at.exception, f"Streamlit JA render raised: {at.exception}"

    # Verify real-time alert trigger button exists and produces full attribution in 1 click
    attr_btns = [b for b in at.button if b.key == "trigger_alert_attribution_btn"]
    assert attr_btns, "Expected one-click alert attribution button on top alert bar"
    attr_btns[0].click().run()
    assert not at.exception, f"Streamlit alert attribution raised: {at.exception}"

    rendered_md = "\n".join(m.value for m in at.markdown)
    assert "WM-JP-2048" in rendered_md or "Women" in rendered_md

    # Switch language to English and verify clean re-render
    at.radio(key="lang_selector").set_value("en").run()
    assert not at.exception, f"Streamlit EN render raised: {at.exception}"


def test_ci_workflow_valid() -> None:
    wf_path = ROOT_DIR / ".github" / "workflows" / "ci-regression-gate.yml"
    assert wf_path.exists(), "Missing .github/workflows/ci-regression-gate.yml"
    parsed = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    jobs = parsed.get("jobs") or {}
    assert "static-and-governance-gate" in jobs
    assert "unit-and-ui-regression" in jobs


def test_m8_red_lines_and_zero_hardcoded_bq_tables() -> None:
    forbidden = [
        (re.compile(r"tabledata\.insertAll", re.IGNORECASE), "Legacy BigQuery Streaming Insert"),
        (re.compile(r"\binsert_rows_json\b", re.IGNORECASE), "Legacy BigQuery insert_rows_json"),
        (re.compile(r"\bjieba\b", re.IGNORECASE), "Forbidden Chinese tokenizer"),
        (re.compile(r"\bollama\b", re.IGNORECASE), "Local LLM runtime"),
        (re.compile(r"\bsqlite\b", re.IGNORECASE), "Toy database"),
    ]
    hardcoded_bq = re.compile(
        r"(ai_analytics_marts\.|mart_order_items|mart_daily_category_kpis|dim_products|dim_users|thelook_ecommerce)",
        re.IGNORECASE,
    )
    for folder in ("agent", "context_engine", "eval", "app"):
        for p in (ROOT_DIR / folder).rglob("*.py"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat, label in forbidden:
                assert not pat.search(txt), f"Forbidden '{label}' found in {p}"
            if folder in ("agent", "app"):
                assert not hardcoded_bq.search(txt), f"Hardcoded BQ table found in {p}"
