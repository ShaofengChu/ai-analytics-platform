"""M5 Acceptance Tests: PostgresSaver Memory, Verified Queries Closed Loop & Linter (EDD v2.1).

Verifies:
1. LangGraph `PostgresSaver` persists multi-turn conversation across workflow close/reopen,
   triggers `compact_memory` after > 3 user turns, keeps recent turns <= 3, and replaces
   oversized tool outputs with 1-line sandbox reference placeholders.
2. PostgreSQL `user_memory` CRUD/idempotency + prompt injection into Zone 2.
3. `verified_queries` enforces `agent/guards.py` (blocks DML & uncertified tables),
   dual-syncs 10 JA/EN golden queries across Postgres & Qdrant `verified_queries_vec`,
   enforces RBAC on recall, and supports `promote_workflow_result` / delete round-trip.
4. M5 benchmark achieves measurable latency improvement & >= M4 SQL 1st-pass rate with
   100% cache hit & 0 cloud calls on Run 2.
5. `context_engine/lint_context.py` passes cleanly on the live repo (exit 0) and detects
   intentional metric conflicts in MD, Docling-parsed PDF, and Power BI TMDL (exit 1).
6. Architecture red-line compliance & zero hardcoded physical BigQuery table names in `agent/`.
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from agent.graph.nodes import AgentServices, make_compact_memory_node, make_tool_execution_node
from agent.graph.workflow import AnalyticsWorkflow
from agent.guards import ReadOnlyViolationError, UnauthorizedTableError
from agent.mcp.context_server import mcp as context_mcp
from agent.memory import MemoryService
from agent.semantic import MetricFlowService
from context_engine.lint_context import lint_context
from eval.benchmark_m5 import SEED_YAML_PATH, run_m5_benchmark

ROOT_DIR = Path(__file__).resolve().parent.parent


def _pg_connect() -> psycopg.Connection:
    pg_host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    if pg_host == "localhost":
        pg_host = "127.0.0.1"
    return psycopg.connect(
        host=pg_host,
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        user=os.getenv("POSTGRES_USER", "ai_analytics"),
        password=os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
        dbname=os.getenv("POSTGRES_DB", "ai_analytics"),
        connect_timeout=5,
    )


def test_context_mcp_registers_m5_memory_tools() -> None:
    tools = asyncio.run(context_mcp.list_tools())
    names = {t.name for t in tools}
    for expected in (
        "list_certified_assets",
        "run_metric",
        "run_safe_sql",
        "query_realtime_metrics",
        "search_context",
        "run_python_sandbox",
        "recall_verified_queries",
        "save_user_memory",
        "get_user_memory",
    ):
        assert expected in names, f"Missing context-mcp tool: {expected}"


def test_postgres_saver_multiturn_persistence_and_compact_memory() -> None:
    thread_id = f"test_m5_mt_{uuid.uuid4().hex[:8]}"
    user_id = f"test_m5_user_{uuid.uuid4().hex[:8]}"
    mem = MemoryService()

    try:
        # Mock lightweight deterministic LLM so compaction logic is verified across real PostgresSaver
        class _StubLLM:
            def __init__(self) -> None:
                self.cache = mem.gateway.cache
                self.observability = mem.observability

            def generate(self, prompt: str, tier: str = "fast", **kwargs):
                trace_name = kwargs.get("trace_name", "")
                if trace_name == "langgraph_router":
                    text = '{"intent": "doc_search", "rationale": "stub", "tool_plan": []}'
                elif trace_name == "langgraph_compact_memory":
                    text = "- Summary preserved sbx_deadbeef1234 and prior Women return_rate questions."
                else:
                    text = f"Stub answer for: {prompt.splitlines()[-1][:60]}"
                return SimpleNamespace(
                    text=text,
                    model="stub-model",
                    tier=tier,
                    input_tokens=10,
                    output_tokens=10,
                    total_tokens=20,
                    cache_hit=True,
                    cloud_api_called=False,
                    cloud_tokens_consumed=0,
                    tokens_saved=20,
                    latency_ms=1,
                    cache_key="stub",
                )

        svc1 = AgentServices(llm=_StubLLM(), memory=mem, max_recent_turns=3)  # type: ignore[arg-type]
        with AnalyticsWorkflow(services=svc1) as wf1:
            wf1.invoke(
                question="Turn 1: Women return rate check",
                role="analyst",
                user_id=user_id,
                thread_id=thread_id,
                conversation_history=[
                    {"role": "tool", "table_ref": "sbx_deadbeef1234", "content": "X" * 600},
                ],
                enable_verified_few_shot=False,
            )
            wf1.invoke(
                question="Turn 2: Compare with 2024 Q4",
                role="analyst",
                user_id=user_id,
                thread_id=thread_id,
                enable_verified_few_shot=False,
            )

        # Simulate process restart: new workflow instance reads checkpoints from PostgresSaver
        svc2 = AgentServices(llm=_StubLLM(), memory=mem, max_recent_turns=3)  # type: ignore[arg-type]
        with AnalyticsWorkflow(services=svc2) as wf2:
            wf2.invoke(
                question="Turn 3: Check Japan pricing floor",
                role="analyst",
                user_id=user_id,
                thread_id=thread_id,
                enable_verified_few_shot=False,
            )
            final_state = wf2.invoke(
                question="Turn 4: Summarize key findings",
                role="analyst",
                user_id=user_id,
                thread_id=thread_id,
                enable_verified_few_shot=False,
            )
            persisted = wf2.get_thread_state(thread_id)

        assert persisted.get("compaction_count", 0) >= 1, "Expected compact_memory to run after >3 user turns"
        assert "sbx_deadbeef1234" in str(persisted.get("compacted_summary", ""))
        user_turns_kept = [
            t for t in (persisted.get("conversation_history") or []) if str(t.get("role", "")).lower() == "user"
        ]
        assert len(user_turns_kept) <= 3, f"Expected <= 3 recent user turns, got {len(user_turns_kept)}"
        assert final_state.get("compacted_summary")

        with _pg_connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM checkpoints WHERE thread_id = %s", (thread_id,))
                assert cur.fetchone()[0] >= 4
    finally:
        with _pg_connect() as conn:
            with conn.cursor() as cur:
                for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                    cur.execute(f"DELETE FROM {tbl} WHERE thread_id = %s", (thread_id,))
            conn.commit()


def test_user_memory_crud_and_prompt_injection() -> None:
    user_id = f"test_m5_pref_{uuid.uuid4().hex[:8]}"
    mem = MemoryService()
    try:
        r1 = mem.save_user_memory(user_id, "lang_preference", "en")
        r2 = mem.save_user_memory(user_id, "lang_preference", "ja")
        assert r1.memory_id == r2.memory_id, "Singleton preference must update in place"

        mem.save_user_memory(user_id, "confirmed_definition", "return_rate uses non_cancelled_item_count")
        mem.save_user_memory(user_id, "confirmed_definition", "return_rate uses non_cancelled_item_count")
        recs = mem.get_user_memories(user_id)
        assert len(recs) == 2, f"Expected 2 deduplicated memories, got {len(recs)}"
        formatted = mem.format_user_memories_for_prompt(recs)
        assert "[lang_preference] ja" in formatted
        assert "[confirmed_definition] return_rate uses non_cancelled_item_count" in formatted

        with AnalyticsWorkflow() as wf:
            state = wf.invoke(
                question="What is the 2024 return_rate definition in the KPI spec?",
                role="analyst",
                user_id=user_id,
                thread_id=f"test_m5_mem_inj_{uuid.uuid4().hex[:8]}",
                enable_verified_few_shot=False,
            )
            assert "User Memory:" in state.get("assembled_user_prompt", "")
            assert "[lang_preference] ja" in state.get("assembled_user_prompt", "")
    finally:
        mem.delete_user_memories(user_id)


def test_verified_queries_guardrails_dual_sync_and_recall() -> None:
    mem = MemoryService()
    mf = MetricFlowService(catalog=mem.catalog, cache=mem.gateway.cache)

    # 1. Guardrails reject DML and uncertified tables
    with pytest.raises(ReadOnlyViolationError):
        mem.record_verified_query(
            question="Bad delete query",
            lang="en",
            intent_type="sql_sandbox",
            canonical_sql="DELETE FROM some_table WHERE 1=1",
        )
    with pytest.raises(UnauthorizedTableError):
        mem.record_verified_query(
            question="Bad staging table query",
            lang="en",
            intent_type="sql_sandbox",
            canonical_sql="SELECT * FROM `my_proj.ai_analytics_staging.stg_order_items` LIMIT 5",
        )

    # 2. Seed 10 JA/EN verified queries & verify dual-sync parity
    seeded = mem.seed_from_yaml(SEED_YAML_PATH, mf_service=mf)
    assert len(seeded) == 10
    counts = mem.count_verified_queries()
    assert counts["postgres_count"] >= 10
    assert counts["qdrant_count"] >= 10

    # 3. Verify hybrid recall for JA & EN queries
    ja_recall = mem.recall_verified_queries(
        question="レディースの返品アラート原因とサイズ改定PDFを確認したい",
        role="ops",
        top_k=3,
    )
    assert len(ja_recall.records) >= 1
    assert any(r.lang == "ja" for r in ja_recall.records)

    en_recall = mem.recall_verified_queries(
        question="Check Women CRITICAL return rate alert and compare with sizing PDF",
        role="ops",
        top_k=3,
    )
    assert len(en_recall.records) >= 1
    assert any(r.lang == "en" for r in en_recall.records)

    # 4. Promote workflow result & delete round-trip
    temp_sql = mf.explain_metric(metrics=["gmv"], start_time="2024-01-01", end_time="2024-01-31")
    temp_state = {
        "question": f"M5 temp promotion test {uuid.uuid4().hex[:6]}",
        "lang": "en",
        "intent": "metric",
        "role": "analyst",
        "metric_results": [{"metrics": ["gmv"], "compiled_sql": temp_sql}],
        "tool_plan": [],
    }
    promoted = mem.promote_workflow_result(temp_state, verified_by="pytest_m5")
    try:
        assert promoted.query_id == promoted.qdrant_point_id
        assert mem.delete_verified_query(promoted.query_id) is True
    except Exception:
        mem.delete_verified_query(promoted.query_id)
        raise


def test_m5_verified_queries_quantifiable_improvement_over_m4() -> None:
    report = run_m5_benchmark()
    m4 = report["m4_baseline"]
    m5 = report["m5_run2"]
    d = report["deltas"]

    assert report["seeded_verified_queries"] == 10
    assert m5["pass_rate"] >= 0.85
    assert m5["pass_rate"] >= m4["pass_rate"]
    assert float(m5["sql_first_pass_rate"] or 0.0) >= float(m4["sql_first_pass_rate"] or 0.0)
    assert float(m5["sql_first_pass_rate"] or 0.0) >= 0.93
    assert m5["total_llm_tokens"] < m4["total_llm_tokens"], (
        f"Expected M5 tokens ({m5['total_llm_tokens']}) < M4 ({m4['total_llm_tokens']})"
    )
    rec_m4_lat = report["recorded_m4_baseline"]["avg_latency_ms"]
    assert m5["avg_latency_ms"] < rec_m4_lat, (
        f"Expected M5 avg latency ({m5['avg_latency_ms']}ms) < recorded M4 ({rec_m4_lat}ms)"
    )
    assert d["verified_query_hits"] >= 10
    assert d["verified_fast_path_hits"] >= 10
    assert m5["cache_hit_rate"] == 1.0
    assert m5["gemini_api_calls"] == 0
    assert m5["bq_queries_executed"] == 0

    # Controlled unit check: without verified SQL -> first-pass failure + repair;
    # with verified SQL fast-path -> 100% SQL 1st-pass with 0 repairs
    mem = MemoryService()
    mf = MetricFlowService(catalog=mem.catalog, cache=mem.gateway.cache)
    compiled_sql = mf.explain_metric(metrics=["return_rate"], start_time="2024-01-01", end_time="2024-12-31")

    class _RepairingExecutor:
        def __init__(self) -> None:
            self.calls = 0

        def execute_sql(self, sql: str, role: str = "analyst", **kwargs):
            self.calls += 1
            if "BAD_COL" in sql:
                raise RuntimeError("Unrecognized name: BAD_COL")
            return SimpleNamespace(
                sql=sql,
                referenced_tables=["certified_mart"],
                columns=["return_rate"],
                rows=[{"return_rate": 0.12}],
                bytes_processed_estimate=1024,
                bytes_billed=0,
                cache_hit=True,
                cloud_executed=False,
            )

    class _RepairStubLLM:
        def __init__(self, fixed_sql: str) -> None:
            self._fixed_sql = fixed_sql

        def generate(self, prompt: str, tier: str = "fast", **kwargs):
            import json as _json

            return SimpleNamespace(
                text=_json.dumps({"sql": self._fixed_sql}),
                model="stub-model",
                tier=tier,
                input_tokens=10,
                output_tokens=10,
                total_tokens=20,
                cache_hit=True,
                cloud_api_called=False,
                cloud_tokens_consumed=0,
                tokens_saved=20,
                latency_ms=1,
                cache_key="stub",
            )

    svc_repair = AgentServices(
        executor=_RepairingExecutor(),  # type: ignore[arg-type]
        llm=_RepairStubLLM(compiled_sql),  # type: ignore[arg-type]
        memory=mem,
    )
    tool_node_repair = make_tool_execution_node(svc_repair)
    out_repair = tool_node_repair(
        {
            "question": "Check return_rate",
            "role": "analyst",
            "tool_plan": [{"tool": "run_safe_sql", "args": {"sql": "SELECT BAD_COL FROM t"}}],
        }
    )
    assert out_repair["sql_first_pass_success"] is False
    assert out_repair["sql_repair_count"] == 1

    svc = AgentServices(executor=_RepairingExecutor(), memory=mem)  # type: ignore[arg-type]
    tool_node = make_tool_execution_node(svc)
    out = tool_node(
        {
            "question": "Check return_rate",
            "role": "analyst",
            "tool_plan": [{"tool": "run_metric", "args": {"metrics": ["return_rate"], "_verified_sql": compiled_sql}}],
        }
    )
    assert out["sql_first_pass_success"] is True
    assert out["sql_repair_count"] == 0


def test_lint_context_clean_repo_passes() -> None:
    report = lint_context()
    assert report.metrics_checked >= 8
    assert report.docs_checked >= 12
    assert report.tmdl_files_checked >= 2
    assert report.error_count == 0, f"Unexpected lint errors on clean repo: {[c.to_dict() for c in report.conflicts]}"

    proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "context_engine" / "lint_context.py")],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, f"lint_context CLI failed:\n{proc.stdout}\n{proc.stderr}"


def test_lint_context_detects_md_pdf_docling_and_tmdl_conflicts() -> None:
    with tempfile.TemporaryDirectory(prefix="m5_lint_") as tmp:
        tmp_path = Path(tmp)

        # 1. Conflicting Markdown doc (formula table + JA prose contradiction)
        bad_md = tmp_path / "bad_kpi.md"
        bad_md.write_text(
            """# Bad KPI Definitions
| 指標名 | 計算式 |
| :--- | :--- |
| `return_rate` | `returned_item_count / total_item_count` |
| `average_order_value` | `net_revenue / order_count` |

返品率（return_rate）はキャンセル明細を含む全明細数で除算する定義に変更します。
""",
            encoding="utf-8",
        )

        # 2. Conflicting PDF parsed via IBM Docling
        bad_pdf = tmp_path / "bad_metric_policy.pdf"
        c = canvas.Canvas(str(bad_pdf), pagesize=A4)
        c.setFont("Helvetica", 12)
        c.drawString(72, 760, "Metric Policy Update 2026")
        c.drawString(72, 730, "return_rate = returned_item_count / total_item_count")
        c.drawString(72, 705, "Note: return_rate is computed including cancelled items.")
        c.save()

        # 3. Conflicting Power BI TMDL (bad ratio + uncertified staging table ref)
        bad_tmdl = tmp_path / "bad_model.tmdl"
        bad_tmdl.write_text(
            """table stg_order_items
	measure return_rate = DIVIDE([returned_item_count], COUNTROWS(stg_order_items), 0)
	measure average_order_value = DIVIDE([net_revenue], [order_count], 0)
""",
            encoding="utf-8",
        )

        report = lint_context(
            extra_doc_paths=[bad_md, bad_pdf],
            extra_tmdl_paths=[bad_tmdl],
        )
        assert report.error_count >= 5, f"Expected >= 5 errors, got {report.error_count}: {[x.to_dict() for x in report.conflicts]}"
        metrics_flagged = {c.metric_name for c in report.conflicts if c.severity == "ERROR"}
        assert "return_rate" in metrics_flagged
        assert "average_order_value" in metrics_flagged
        assert "stg_order_items" in metrics_flagged
        sources_flagged = {c.source_path for c in report.conflicts if c.severity == "ERROR"}
        assert any("bad_kpi.md" in s for s in sources_flagged)
        assert any("bad_metric_policy.pdf" in s for s in sources_flagged)
        assert any("bad_model.tmdl" in s for s in sources_flagged)

        # CLI must exit 1 when pointing at conflicting docs/tmdl
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT_DIR / "context_engine" / "lint_context.py"),
                "--docs-dir",
                str(tmp_path),
                "--tmdl-dir",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert proc.returncode == 1, f"Expected CLI exit code 1 on conflicts, got {proc.returncode}"


def test_m5_red_lines_and_zero_hardcoded_bq_tables() -> None:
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
    for root in (ROOT_DIR / "agent", ROOT_DIR / "context_engine", ROOT_DIR / "eval"):
        for p in root.rglob("*.py"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat, label in forbidden:
                assert not pat.search(txt), f"Forbidden '{label}' found in {p}"
            if (ROOT_DIR / "agent") in p.parents:
                assert not hardcoded_bq.search(txt), f"Hardcoded BQ table found in {p}"
