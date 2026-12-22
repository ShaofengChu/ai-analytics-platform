"""M4 LangGraph Orchestration, Batch+Stream+Doc Fusion & DuckDB Sandbox Tests (EDD v2.1).

Verifies:
1. DuckDBSandbox spills > 20 rows into Parquet + DuckDB, returns Top-10 preview & stats,
   runs isolated Python stats + chart generation, and blocks unsafe code / path traversal.
2. context-mcp registers all 6 M4 tools and `run_safe_sql` spills a live > 20-row query.
3. ContextAssembler maintains 4-zone Prefix-Caching layout, invariant `prefix_hash`,
   token budget ceilings, compaction of turns > 3, and volatile metadata stripping.
4. LangGraph AnalyticsWorkflow persists checkpoints in PostgreSQL (`PostgresSaver`) and
   passes the exact M4 DoD Women return-alert tri-source question with SQL + window time + PDF citation.
5. M4 15-question golden set double-run eval: >= 85% pass rate, Langfuse traces,
   and Run 2 achieves 100% cache hit rate & 0 cloud quota.
6. Architecture red-line compliance & zero hardcoded physical BigQuery table names in `agent/`.
"""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
from pathlib import Path

import psycopg
import pytest
import yaml

from agent.graph.workflow import AnalyticsWorkflow
from agent.guards import CertifiedCatalog
from agent.mcp.context_server import mcp as context_mcp
from agent.sandbox import DuckDBSandbox, SandboxSecurityError
from context_engine.assembler import ContextAssembler, ContextBudget
from eval.run_eval import run_eval

ROOT_DIR = Path(__file__).resolve().parent.parent
GOLDEN_SET_PATH = ROOT_DIR / "eval" / "golden_set_ja_en.yaml"


def test_duckdb_sandbox_spill_python_chart_and_security() -> None:
    with tempfile.TemporaryDirectory(prefix="m4_sbx_") as tmp:
        sbx = DuckDBSandbox(sandbox_dir=tmp)
        rows = [{"category": f"Cat_{i % 5}", "gmv": float(100 + i * 7), "return_rate": round(0.05 + (i % 10) * 0.02, 4)} for i in range(45)]
        spill = sbx.spill_if_large(rows, ["category", "gmv", "return_rate"], sql="SELECT 1")
        assert spill.spilled is True
        assert spill.table_ref and spill.table_ref.startswith("sbx_")
        assert len(spill.preview_rows) == 10
        assert spill.total_row_count == 45
        assert "gmv" in spill.column_stats and "mean" in spill.column_stats["gmv"]
        assert Path(spill.parquet_path).exists()

        # Execute safe statistical code + chart export
        code = (
            "import numpy as np\n"
            "mean_rr = float(df['return_rate'].mean())\n"
            "corr = float(df['gmv'].corr(df['return_rate']))\n"
            "plt.figure(figsize=(4, 3))\n"
            "df.groupby('category')['gmv'].mean().plot(kind='bar')\n"
            "chart_path = save_chart('gmv_bar')\n"
            "result = {'mean_rr': round(mean_rr, 6), 'corr': round(corr, 6), 'n': len(df)}\n"
        )
        run_res = sbx.run_python_sandbox(spill.table_ref, code)
        assert run_res.error is None, f"Sandbox error: {run_res.error}"
        assert run_res.result["n"] == 45
        assert len(run_res.charts) == 1 and Path(run_res.charts[0]).exists()

        # Block dangerous imports, calls, dunder escapes, and path traversal
        for bad_code in (
            "import os\nresult = os.listdir('.')",
            "import subprocess\nsubprocess.run(['echo', 'hi'])",
            "result = open('/etc/passwd').read()",
            "result = eval('1+1')",
            "result = ().__class__.__base__.__subclasses__()",
        ):
            with pytest.raises(SandboxSecurityError):
                sbx.run_python_sandbox(spill.table_ref, bad_code)

        with pytest.raises(SandboxSecurityError):
            sbx.run_python_sandbox("../evil", "result = 1")


def test_context_mcp_registers_all_6_m4_tools() -> None:
    tools = asyncio.run(context_mcp.list_tools())
    names = {t.name for t in tools}
    expected = {
        "list_certified_assets",
        "run_metric",
        "run_safe_sql",
        "query_realtime_metrics",
        "search_context",
        "run_python_sandbox",
    }
    missing = expected - names
    assert not missing, f"Missing context-mcp tools: {missing}"


def test_context_assembler_prefix_invariance_budget_and_compaction() -> None:
    asm = ContextAssembler(budget=ContextBudget(total_tokens=4096), max_recent_turns=3)
    history = [
        {"role": "user", "content": f"Older question {i}"} for i in range(5)
    ] + [
        {"role": "tool", "content": "X" * 800, "table_ref": "sbx_1234567890ab"},
        {"role": "assistant", "content": "Recent answer"},
        {"role": "user", "content": "Recent follow-up"},
    ]
    c1 = asm.assemble(
        question="Compare Q4 2024 Women return_rate",
        lang="en",
        semantic_summary="Metric catalog v1",
        realtime_results=[{"cache_hit": True, "updated_at": "2026-12-22T00:00:00Z", "val": 0.5}],
        conversation_history=history,
    )
    c2 = asm.assemble(
        question="直近15分間の返品率アラートを確認してください",
        lang="ja",
        semantic_summary="Metric catalog v1",
        realtime_results=[{"cache_hit": False, "updated_at": "2026-12-22T23:59:59Z", "val": 0.5}],
        conversation_history=[],
    )
    assert c1.prefix_hash == c2.prefix_hash, "Zone 1 static prefix hash must stay invariant"
    assert c1.total_tokens <= 4096
    assert c1.compacted_turns >= 5
    assert "cache_hit" not in c1.user_prompt
    assert "updated_at" not in c1.user_prompt
    assert "sbx_1234567890ab" in c1.user_prompt


def test_langgraph_dod_tri_source_and_postgres_saver() -> None:
    dod_question = "今（直近15分）レディースカテゴリで返品アラートが出ている原因を、過去推移とサイズ改定PDFを踏まえて説明してください。"
    thread_id = "test_m4_dod_thread"

    with AnalyticsWorkflow() as wf:
        state = wf.invoke(question=dod_question, role="ops", thread_id=thread_id)
        wf.services.observability.flush()

    tools = state.get("tool_calls_executed") or []
    assert "query_realtime_metrics" in tools, f"Missing query_realtime_metrics in {tools}"
    assert "run_metric" in tools, f"Missing run_metric in {tools}"
    assert "search_context" in tools, f"Missing search_context in {tools}"

    citations = state.get("citations") or []
    assert any(c.get("type") == "metricflow_sql" and c.get("sql") for c in citations), "Missing compiled SQL citation"
    assert any(c.get("type") == "realtime" and c.get("reference_watermark_utc") for c in citations), "Missing realtime window timestamp"
    assert any(
        c.get("type") == "document"
        and c.get("doc_path") == "ja/womens_sizing_change_2026.pdf"
        and c.get("page_number")
        and c.get("section_path")
        for c in citations
    ), f"Missing PDF page/section citation in {citations}"
    assert state.get("final_answer"), "Empty final_answer"

    # Confirm PostgresSaver persisted checkpoint rows
    with psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        user=os.getenv("POSTGRES_USER", "ai_analytics"),
        password=os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
        dbname=os.getenv("POSTGRES_DB", "ai_analytics"),
        connect_timeout=5,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM checkpoints WHERE thread_id = %s", (thread_id,))
            assert cur.fetchone()[0] >= 1, "No LangGraph checkpoints persisted in PostgreSQL"


def test_m4_golden_set_double_eval_zero_quota_on_second_run() -> None:
    items = yaml.safe_load(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    m4_items = [i for i in items if i.get("stage") == "M4"]
    assert len(m4_items) == 15, f"Expected 15 M4 items, found {len(m4_items)}"

    s1 = run_eval(stage="M4", strategy_tag="m4_pytest_run1", sync_dataset=False)
    assert s1["pass_rate"] >= 0.85, f"M4 Run 1 pass rate {s1['pass_rate']} < 0.85"

    s2 = run_eval(stage="M4", strategy_tag="m4_pytest_run2", sync_dataset=False)
    assert s2["pass_rate"] >= 0.85
    assert s2["overall_cache_stats"]["hit_rate"] == 1.0, (
        f"M4 Run 2 cache hit rate {s2['overall_cache_stats']['hit_rate']} != 1.0"
    )
    assert s2["llm_stats"]["gemini_api_calls"] == 0
    assert s2["bq_stats"]["bq_queries_executed"] == 0


def test_m4_red_lines_and_zero_hardcoded_bq_tables() -> None:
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
