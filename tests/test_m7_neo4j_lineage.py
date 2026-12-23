"""M7 Acceptance Tests: Neo4j CE Ontology & Multi-Hop dbt/Kafka Lineage Graph (EDD v2.1).

Verifies:
1. Live Neo4j CE Bolt connectivity, APOC availability, and idempotent graph sync.
2. Multi-hop Cypher traversal: Kafka->Storage Write API->dbt->marts, Kafka->Flink->Postgres,
   downstream impact (`stg_products` -> `snap_products` + marts), column-level lineage,
   metric decomposition (`gross_margin`), causal factors (`return_rate`), bilingual JA/EN
   entity resolution, and ACL protection of confidential `:PolicyDoc` nodes.
3. `context-mcp` registers `query_lineage_graph`.
4. M7 benchmark (`eval/benchmark_m7.py`) beats M6 baseline on the 10 multi-hop questions
   with >= 85% pass rate and 100% cache hit / 0 cloud calls on Run 2.
5. Architecture red-line compliance & zero hardcoded physical BigQuery table names in `agent/`.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from agent.mcp.context_server import mcp as context_mcp
from context_engine.graph_neo4j import Neo4jLineageGraph
from eval.benchmark_m7 import REPORT_JSON_PATH, REPORT_MD_PATH

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_neo4j_connectivity_apoc_and_idempotent_sync() -> None:
    with Neo4jLineageGraph() as graph:
        assert graph.verify_connectivity() is True
        assert graph.check_apoc() is True

        r1 = graph.sync_all(clear=True)
        assert r1.nodes_total >= 40
        assert r1.edges_total >= 60
        assert r1.column_lineage_edges >= 10
        assert r1.streaming_edges >= 6
        assert r1.ontology_edges >= 20

        # Idempotent re-sync without clearing yields identical node/edge totals
        r2 = graph.sync_all(clear=False)
        assert r2.nodes_total == r1.nodes_total
        assert r2.edges_total == r1.edges_total


def test_multihop_cypher_batch_stream_column_ontology_and_acl() -> None:
    with Neo4jLineageGraph() as graph:
        # 1. Cross-stream-batch multi-hop: ecom.returns.events -> mart_daily_category_kpis
        res_ret = graph.query_lineage_graph("ecom.returns.events", hops=6, direction="downstream", role="analyst")
        joined_down = "\n".join(res_ret.downstream_paths)
        assert "bq_storage_sink" in joined_down
        assert "raw_stream_returns" in joined_down
        assert "stg_stream_returns" in joined_down
        assert "stg_order_items" in joined_down
        assert "mart_order_items" in joined_down
        assert "mart_daily_category_kpis" in joined_down
        assert "flink_realtime_metrics" in joined_down
        assert "rt_window_metrics" in joined_down
        assert "rt_anomaly_alerts" in joined_down

        # 2. Schema-change impact analysis on stg_products includes SCD2 snap_products
        res_imp = graph.query_lineage_graph("stg_products", hops=4, direction="downstream", role="analyst")
        imp_joined = "\n".join(res_imp.downstream_paths)
        assert "snap_products" in imp_joined
        assert "dim_products" in imp_joined
        assert "mart_order_items" in imp_joined
        assert "mart_daily_category_kpis" in imp_joined

        # 3. Column-level lineage
        res_col = graph.query_lineage_graph(
            "mart_order_items.gross_margin",
            hops=4,
            direction="upstream",
            include_columns=True,
            role="analyst",
        )
        col_joined = "\n".join(res_col.column_lineage_paths + res_col.upstream_paths)
        assert "sale_price" in col_joined or "stg_order_items" in col_joined

        # 4. Bilingual ontology decomposition (Japanese synonym `粗利` -> `gross_margin`)
        res_ja = graph.query_lineage_graph("粗利", hops=4, direction="ontology", role="analyst")
        assert res_ja.resolved_node_id == "gross_margin"
        ja_joined = "\n".join(res_ja.ontology_paths)
        assert "net_revenue" in ja_joined
        assert "cogs" in ja_joined
        assert "gmv" in ja_joined
        # Confidential exec-only rebate doc must NOT leak to analyst!
        assert "exec_fy2026_margin_strategy_confidential" not in ja_joined

        # exec role CAN see the confidential rebate doc linked from vendor_rebate_rate
        res_exec = graph.query_lineage_graph("cogs", hops=3, direction="ontology", role="exec")
        assert any("exec_fy2026_margin_strategy_confidential" in p for p in res_exec.ontology_paths)

        # 5. return_rate causal factors + realtime monitoring
        res_rr = graph.query_lineage_graph("return_rate", hops=3, direction="ontology", role="ops")
        rr_joined = "\n".join(res_rr.ontology_paths)
        assert "sizing_fit_drift" in rr_joined
        assert "product_quality_defect" in rr_joined
        assert "fulfillment_delay" in rr_joined
        assert "rt_anomaly_alerts" in rr_joined


def test_context_mcp_registers_query_lineage_graph() -> None:
    tools = asyncio.run(context_mcp.list_tools())
    names = {t.name for t in tools}
    assert "query_lineage_graph" in names


def test_m7_benchmark_beats_m6_with_zero_quota_run2() -> None:
    assert REPORT_JSON_PATH.exists(), "Run `uv run --env-file .env python eval/benchmark_m7.py` first."
    assert REPORT_MD_PATH.exists(), "Missing eval/m7_lineage_report.md"

    report = json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))
    m6 = report["m6_no_graph_baseline"]
    m7 = report["m7_neo4j_run2"]

    assert m7["total_questions"] == 10
    assert m7["pass_rate"] >= 0.85, f"M7 pass_rate {m7['pass_rate']} < 0.85"
    assert m7["answer_pass_rate"] > m6["answer_pass_rate"], (
        f"Expected M7 answer_pass_rate ({m7['answer_pass_rate']}) > M6 ({m6['answer_pass_rate']})"
    )
    assert m7["avg_answer_fact_hit_rate"] > m6["avg_answer_fact_hit_rate"]
    assert m7["cache_hit_rate"] == 1.0
    assert m7["gemini_api_calls"] == 0
    assert m7["bq_queries_executed"] == 0


def test_m7_red_lines_and_zero_hardcoded_bq_tables() -> None:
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
