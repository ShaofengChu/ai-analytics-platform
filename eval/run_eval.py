"""M2 Evaluation Runner: JA/EN Golden Set + Langfuse Datasets + Power BI Parity (EDD v2.1).

Features:
- Syncs golden set questions to Langfuse Dataset `golden_set_m2_ja_en`.
- Routes each question via `GeminiGateway` (tier='fast', JSON mode) to either
  `MetricFlowService.run_metric` or `RealtimeMetricsService.query_realtime_metrics`.
- Executes the LLM router's actual planned arguments (with 1-shot self-repair retry
  if MetricFlow rejects the initial plan).
- Cross-checks every batch metric query against an independent Power BI mart baseline
  (`mart_daily_category_kpis` / `mart_order_items`, resolved dynamically via CertifiedCatalog)
  with strict `< 0.01%` relative error verification.
- Logs Langfuse traces, generation tokens, and numeric scores + PostgreSQL `eval_runs`.
- Reports cache hit rate and cloud quota consumption so Run 2 verifies 100% cache hit / 0 quota.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import psycopg
import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.cache import PostgresExecutionCache
from agent.graph.nodes import AgentServices
from agent.graph.workflow import AnalyticsWorkflow
from agent.guards import CertifiedCatalog, SafeBigQueryExecutor
from agent.llm import GeminiGateway
from agent.observability import ObservabilityManager
from agent.realtime import RealtimeMetricsService
from agent.semantic import MetricFlowService
from context_engine.retrieval.qdrant_hybrid import QdrantHybridRetriever
from context_engine.retrieval.router import RetrievalRouter

load_dotenv(ROOT_DIR / ".env")

GOLDEN_SET_PATH = ROOT_DIR / "eval" / "golden_set_ja_en.yaml"
SUMMARY_OUTPUT_PATH = ROOT_DIR / "eval" / "last_eval_summary.json"
DATASET_NAME = "golden_set_m2_ja_en"

_ROUTING_SYSTEM_PROMPT = """You are an enterprise analytics tool router for a JA/EN e-commerce platform.
Choose exactly ONE tool call as strict JSON (no markdown fences):
- For historical/batch business metrics (orders, GMV, net_revenue, gross_margin, return_amount, return_rate, cancellation_rate, average_order_value):
  {"tool": "run_metric", "metrics": [...], "group_by": [...], "where": [...], "start_time": "YYYY-MM-DD", "end_time": "YYYY-MM-DD", "order_by": null_or_list, "limit": null_or_int}
- For real-time window metrics (last 15/30/60 minutes, live/recent streaming windows, OPEN/CRITICAL alerts):
  {"tool": "query_realtime_metrics", "category": null_or_str, "lookback_minutes": 15, "include_alerts": true, "severity": null_or_str, "status": "OPEN"}

Rules:
- Use exact MetricFlow metric names (e.g., net_revenue, gmv, gross_margin, return_amount, order_count, return_rate, cancellation_rate, average_order_value).
- Always place date ranges in start_time / end_time ("YYYY-MM-DD"), never inside where.
- For group_by, use exact dunder names: order_item__product_category, order_item__product_department, order_item__user_country, order_item__distribution_center_name, order_item__user_traffic_source, metric_time__day, metric_time__month, metric_time__quarter, metric_time__year. Use [] when no grouping is requested.
- In `where`, use simple equality with exact entity dunder names like "order_item__user_country = 'Japan'" or "order_item__product_category = 'Jeans'".
- Use `limit` and `order_by` (e.g. ["-net_revenue"]) ONLY when the question asks for top-N / highest / 上位N; otherwise set both to null.
- For query_realtime_metrics, preserve exact category casing ("Women", "Swim", "Jeans", "Accessories", or null for all categories).
- Do NOT invent SQL statements or uncertified table names.
- Always return a valid JSON object only."""

_SYNTHESIS_SYSTEM_PROMPT = """You are a concise bilingual (JA/EN) analytics assistant.
Answer strictly using the provided verified tool output JSON.
- Respond in Japanese if the question is Japanese, otherwise English.
- Include key numeric values accurately and keep the response concise (2-4 sentences)."""


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def _build_powerbi_baseline_sql(spec: dict[str, Any], catalog: CertifiedCatalog) -> str:
    """Build an independent Power BI mart SQL query for batch metric parity checks."""
    metrics: list[str] = spec.get("metrics") or []
    group_by: list[str] = spec.get("group_by") or []
    start_date: str = spec["start_date"]
    end_date: str = spec["end_date"]
    filters: dict[str, str] = spec.get("filters") or {}

    # Always query mart_order_items for distinct-order metrics (order_count / AOV)
    # so multi-category orders are never double-counted.
    needs_order_items = (
        "order_count" in metrics
        or "average_order_value" in metrics
        or any("distribution_center_name" in g or "user_traffic_source" in g for g in group_by)
        or any(k in ("user_traffic_source", "distribution_center_name") for k in filters)
    )

    if needs_order_items:
        relation = catalog.resolve_relation("mart_order_items")
        date_col = "created_date"
        metric_exprs = {
            "gmv": "SUM(gross_revenue)",
            "net_revenue": "SUM(net_revenue)",
            "gross_margin": "SUM(gross_margin)",
            "return_amount": "SUM(return_amount)",
            "order_count": "COUNT(DISTINCT order_id)",
            "return_rate": "SAFE_DIVIDE(COUNTIF(is_returned), COUNTIF(NOT is_cancelled))",
            "cancellation_rate": "SAFE_DIVIDE(COUNTIF(is_cancelled), COUNT(*))",
            "average_order_value": "SAFE_DIVIDE(SUM(gross_revenue), COUNT(DISTINCT order_id))",
        }
    else:
        relation = catalog.resolve_relation("mart_daily_category_kpis")
        date_col = "metric_date"
        metric_exprs = {
            "gmv": "SUM(gmv_usd)",
            "net_revenue": "SUM(net_revenue_usd)",
            "gross_margin": "SUM(gross_margin_usd)",
            "return_amount": "SUM(return_amount_usd)",
            "return_rate": "SAFE_DIVIDE(SUM(returned_item_count), SUM(non_cancelled_item_count))",
            "cancellation_rate": "SAFE_DIVIDE(SUM(cancelled_item_count), SUM(item_count))",
        }

    dim_expr_map = {
        "order_item__product_category": "product_category",
        "order_item__product_department": "product_department",
        "order_item__user_country": "user_country",
        "order_item__distribution_center_name": "distribution_center_name",
        "order_item__user_traffic_source": "user_traffic_source",
        "metric_time__day": f"DATE_TRUNC({date_col}, DAY)",
        "metric_time__month": f"DATE_TRUNC({date_col}, MONTH)",
        "metric_time__quarter": f"DATE_TRUNC({date_col}, QUARTER)",
        "metric_time__year": f"DATE_TRUNC({date_col}, YEAR)",
    }

    select_parts: list[str] = []
    group_cols: list[str] = []
    for g in group_by:
        expr = dim_expr_map[g]
        select_parts.append(f"{expr} AS {g}")
        group_cols.append(expr)

    for m in metrics:
        select_parts.append(f"{metric_exprs[m]} AS {m}")

    where_clauses = [f"{date_col} BETWEEN DATE('{start_date}') AND DATE('{end_date}')"]
    for col, val in filters.items():
        safe_val = str(val).replace("'", "\\'")
        where_clauses.append(f"{col} = '{safe_val}'")

    sql = f"SELECT {', '.join(select_parts)} FROM {relation} WHERE {' AND '.join(where_clauses)}"
    if group_cols:
        sql += f" GROUP BY {', '.join(group_cols)}"
    return sql


def _normalize_key_value(v: Any) -> str:
    if v is None:
        return "NULL"
    s = str(v)
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return s


def _compare_metric_rows(
    actual_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    metrics: list[str],
    group_by: list[str],
    tolerance_pct: float,
    expected_limit: Optional[int] = None,
) -> tuple[bool, float, str]:
    """Compare MetricFlow rows against Power BI mart baseline rows."""
    if not actual_rows and not baseline_rows:
        return True, 0.0, "Both empty"
    if not actual_rows:
        return False, 100.0, "MetricFlow returned 0 rows"

    def _row_key(row: dict[str, Any]) -> tuple[str, ...]:
        return tuple(_normalize_key_value(row.get(g.lower())) for g in group_by)

    actual_map = {_row_key(r): r for r in actual_rows}
    baseline_map = {_row_key(r): r for r in baseline_rows}

    if expected_limit is None and len(actual_map) != len(baseline_map):
        return (
            False,
            100.0,
            f"Row count mismatch: actual={len(actual_map)}, baseline={len(baseline_map)}",
        )

    max_err_pct = 0.0
    matched_keys = 0
    for key, a_row in actual_map.items():
        b_row = baseline_map.get(key)
        if b_row is None:
            return False, 100.0, f"Key {key} missing from baseline"
        matched_keys += 1
        for m in metrics:
            m_low = m.lower()
            if m_low not in a_row:
                return False, 100.0, f"Metric '{m}' missing from MetricFlow output"
            a_val = float(a_row.get(m_low) or 0.0)
            b_val = float(b_row.get(m_low) or 0.0)
            if abs(b_val) < 1e-12:
                err_pct = 0.0 if abs(a_val) < 1e-9 else 100.0
            else:
                err_pct = abs(a_val - b_val) / abs(b_val) * 100.0
            if err_pct > max_err_pct:
                max_err_pct = err_pct

    if matched_keys == 0:
        return False, 100.0, "0 matched keys"

    passed = max_err_pct < tolerance_pct
    return passed, max_err_pct, f"matched={matched_keys}, max_rel_err_pct={max_err_pct:.6f}"


def _write_eval_run_row(
    run_id: str,
    milestone: str,
    strategy_tag: str,
    question_id: str,
    lang: str,
    passed: bool,
    faithfulness_score: float,
    bq_bytes_scanned: int,
    cache_hit: bool,
    total_tokens: int,
    latency_ms: int,
    langfuse_trace_id: Optional[str],
) -> None:
    pg_host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    if pg_host == "localhost":
        pg_host = "127.0.0.1"
    with psycopg.connect(
        host=pg_host,
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        user=os.getenv("POSTGRES_USER", "ai_analytics"),
        password=os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
        dbname=os.getenv("POSTGRES_DB", "ai_analytics"),
        connect_timeout=5,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO eval_runs (
                    run_id, milestone, strategy_tag, question_id, lang, passed,
                    faithfulness_score, bq_bytes_scanned, cache_hit, total_tokens,
                    latency_ms, langfuse_trace_id
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    run_id,
                    milestone,
                    strategy_tag,
                    question_id,
                    lang,
                    passed,
                    faithfulness_score,
                    int(bq_bytes_scanned),
                    bool(cache_hit),
                    int(total_tokens),
                    int(latency_ms),
                    langfuse_trace_id,
                ),
            )
        conn.commit()


def run_eval(
    stage: str = "M2",
    strategy_tag: str = "m2_baseline",
    sync_dataset: bool = True,
    golden_set_path: Path = GOLDEN_SET_PATH,
    enable_verified_few_shot: bool = True,
    enable_memory: bool = True,
    enable_lineage_graph: bool = True,
    milestone_label: Optional[str] = None,
    retrieval_strategy: Optional[str] = None,
) -> dict[str, Any]:
    all_items = yaml.safe_load(golden_set_path.read_text(encoding="utf-8")) or []
    stage_upper = stage.upper()
    stage_tokens = {s.strip() for s in stage_upper.split(",") if s.strip()}
    db_milestone = (milestone_label or stage_upper.replace(",", "_")).upper()
    if stage_upper == "ALL":
        items = list(all_items)
    else:
        items = [it for it in all_items if str(it.get("stage", "")).upper() in stage_tokens]
    if not items:
        raise ValueError(f"No golden set items found for stage '{stage}' in {golden_set_path}.")

    cache = PostgresExecutionCache()
    obs = ObservabilityManager()
    catalog = CertifiedCatalog.from_dbt_artifacts()
    executor = SafeBigQueryExecutor(catalog=catalog, cache=cache)
    mf_service = MetricFlowService(catalog=catalog, cache=cache, executor=executor)
    rt_service = RealtimeMetricsService(cache=cache)
    llm = GeminiGateway(cache=cache, observability=obs)
    retriever = QdrantHybridRetriever(gateway=llm, observability=obs)
    retrieval_router = RetrievalRouter(gateway=llm, observability=obs, hybrid_retriever=retriever)
    resolved_doc_strategy = (
        retrieval_strategy
        if retrieval_strategy
        else ("hybrid" if stage_upper == "M3" else "auto")
    )

    dataset_name = f"golden_set_{stage_upper.lower()}_ja_en" if stage_upper != "M2" else DATASET_NAME
    if sync_dataset and obs.enabled:
        obs.upsert_dataset(
            name=dataset_name,
            description=f"EDD v2.1 {stage_upper} JA/EN bilingual golden evaluation set.",
            metadata={"stage": stage_upper, "question_count": len(items)},
        )
        for it in items:
            obs.upsert_dataset_item(
                dataset_name=dataset_name,
                item_id=f"{it['stage'].lower()}-{it['id'].lower()}",
                input={"question": it["question"], "lang": it["lang"], "role": it.get("role", "analyst")},
                expected_output={
                    "expected_tools": it.get("expected_tools", []),
                    "expected_metrics": it.get("expected_metrics", []),
                    "must_cite_docs": it.get("must_cite_docs", []),
                    "required_facts": it.get("required_facts", []),
                    "intent": it.get("intent"),
                },
                metadata={"stage": it["stage"], "id": it["id"], "intent": it.get("intent")},
            )

    semantic_summary = mf_service.get_catalog_summary_for_prompt()
    run_batch_id = uuid.uuid4().hex[:8]
    item_results: list[dict[str, Any]] = []
    batch_errors: list[float] = []
    recall_at_5_scores: list[float] = []
    tool_recall_scores: list[float] = []
    doc_recall_scores: list[float] = []
    doc_recall_all_scores: list[float] = []
    fact_hit_scores: list[float] = []
    answer_fact_hit_scores: list[float] = []
    answer_pass_flags: list[bool] = []
    doc_pass_flags: list[bool] = []
    sql_first_pass_flags: list[bool] = []
    total_sql_repairs = 0
    total_retrieval_tokens = 0
    verified_query_hits = 0
    verified_fast_path_hits = 0
    langfuse_traces_created = 0

    wf: Optional[AnalyticsWorkflow] = None
    if any(str(it.get("stage", "")).upper() in ("M4", "M7", "M8") for it in items):
        services = AgentServices(
            cache=cache,
            observability=obs,
            catalog=catalog,
            executor=executor,
            mf_service=mf_service,
            rt_service=rt_service,
            retriever=retriever,
            retrieval_router=retrieval_router,
            llm=llm,
        )
        wf = AnalyticsWorkflow(services=services)

    try:
      for it in items:
        q_id = it["id"]
        item_stage = str(it.get("stage", stage_upper)).upper()
        lang = it["lang"]
        role = it.get("role", "analyst")
        intent = it["intent"]
        question = it["question"]
        expected_tools = it.get("expected_tools", [])
        tolerance_pct = float(it.get("tolerance_pct", 0.01))

        t0 = time.perf_counter()
        passed = False
        max_rel_err_pct = 0.0
        bytes_scanned = 0
        total_tokens = 0
        question_cache_all_hit = True
        detail_msg = ""
        trace_id: Optional[str] = None
        chosen_tool = ""

        if item_stage in ("M4", "M7", "M8") and wf is not None:
            state = wf.invoke(
                question=question,
                role=role,
                lang=lang,
                thread_id=f"eval_{run_batch_id}_{q_id}",
                enable_memory=enable_memory,
                enable_verified_few_shot=enable_verified_few_shot,
                enable_lineage_graph=(enable_lineage_graph if item_stage in ("M7", "M8") else False),
                retrieval_strategy=resolved_doc_strategy,
                trace_name=f"eval_{db_milestone}_{q_id}",
                stage_tag=db_milestone,
            )
            trace_id = state.get("langfuse_trace_id")
            if trace_id:
                langfuse_traces_created += 1

            exec_tools = state.get("tool_calls_executed") or []
            chosen_tool = ",".join(exec_tools)
            total_tokens = int(state.get("total_tokens") or 0)
            bytes_scanned = int(state.get("bq_bytes_billed") or 0)
            question_cache_all_hit = bool(state.get("cache_all_hit", False))
            sql_attempts = int(state.get("sql_attempts") or 0)
            sql_repairs = int(state.get("sql_repair_count") or 0)
            sql_fp = state.get("sql_first_pass_success")
            recalled_vqr_count = len(state.get("recalled_verified_queries") or [])
            fast_path_hit = bool(state.get("verified_fast_path_hit", False))

            if sql_fp is not None:
                sql_first_pass_flags.append(bool(sql_fp))
            total_sql_repairs += sql_repairs
            if recalled_vqr_count > 0:
                verified_query_hits += 1
            if fast_path_hit:
                verified_fast_path_hits += 1

            exp_tools = list(expected_tools or [])
            tool_hits = sum(1 for t in exp_tools if t in exec_tools)
            tool_recall = (tool_hits / len(exp_tools)) if exp_tools else 1.0
            tool_recall_scores.append(tool_recall)

            rag_paths: set[str] = set()
            has_page_cite = False
            rag_texts: list[str] = []
            for rr in state.get("rag_results") or []:
                for ch in rr.get("chunks") or []:
                    rag_paths.add(str(ch.get("doc_path", "")).replace("\\", "/"))
                    if ch.get("page_number") and ch.get("section_path"):
                        has_page_cite = True
                    rag_texts.append(str(ch.get("text", "")))

            must_cite = [p.replace("\\", "/") for p in (it.get("must_cite_docs") or [])]
            doc_recall = (
                sum(1 for target in must_cite if target in rag_paths) / len(must_cite)
                if must_cite
                else 1.0
            )
            doc_recall_scores.append(doc_recall)
            item_ret_tokens = sum(int(rr.get("llm_tokens") or 0) for rr in (state.get("rag_results") or []))
            total_retrieval_tokens += item_ret_tokens

            evidence_blob = (
                json.dumps(
                    {
                        "realtime": state.get("realtime_results") or [],
                        "metrics": state.get("metric_results") or [],
                        "sql": state.get("sql_results") or [],
                        "sandbox": state.get("sandbox_results") or [],
                    },
                    ensure_ascii=False,
                    default=str,
                )
                + "\n"
                + "\n".join(rag_texts)
                + "\n"
                + str(state.get("final_answer") or "")
            ).lower()
            req_facts = [str(f) for f in (it.get("required_facts") or [])]
            fact_hits = sum(1 for f in req_facts if f.lower() in evidence_blob)
            fact_hit_rate = (fact_hits / len(req_facts)) if req_facts else 1.0
            if must_cite:
                doc_recall_all_scores.append(doc_recall)
                fact_hit_scores.append(fact_hit_rate)
                doc_pass_flags.append(bool(doc_recall == 1.0 and fact_hit_rate >= 0.75))

            citations = state.get("citations") or []
            if item_stage == "M8":
                ver = state.get("verification_report") or {}
                ver_ok = bool(ver.get("passed", False))
                subagents = state.get("subagents_invoked") or []
                sql_ok = (not it.get("require_sql")) or any(
                    c.get("type") in ("metricflow_sql", "safe_sql") and c.get("sql") for c in citations
                )
                win_ok = (not it.get("require_window_time")) or any(
                    c.get("type") == "realtime" and c.get("reference_watermark_utc") for c in citations
                )
                page_ok = (not it.get("require_page_citation")) or has_page_cite
                passed = (
                    tool_recall == 1.0
                    and doc_recall == 1.0
                    and fact_hit_rate >= 0.75
                    and sql_ok
                    and win_ok
                    and page_ok
                    and ver_ok
                    and len(subagents) >= 1
                )
                detail_msg = (
                    f"tools={exec_tools} (rec={tool_recall:.2f}), subagents={subagents}, "
                    f"docs_rec={doc_recall:.2f}, facts={fact_hits}/{len(req_facts)}, "
                    f"verifier_ok={ver_ok} ({ver.get('confidence_level')})"
                )
            elif item_stage == "M7":
                ans_lower = str(state.get("final_answer") or "").lower()
                ans_hits = sum(1 for f in req_facts if f.lower() in ans_lower)
                ans_fact_rate = (ans_hits / len(req_facts)) if req_facts else 1.0
                answer_fact_hit_scores.append(ans_fact_rate)
                answer_ok = ans_fact_rate >= 0.75
                answer_pass_flags.append(answer_ok)
                cypher_ok = any(c.get("type") == "neo4j_lineage" and c.get("cypher") for c in citations)
                lg_ev_blob = (
                    ans_lower
                    + "\n"
                    + json.dumps(state.get("lineage_results") or [], ensure_ascii=False, default=str).lower()
                )
                ev_hits = sum(1 for f in req_facts if f.lower() in lg_ev_blob)
                fact_hit_rate = (ev_hits / len(req_facts)) if req_facts else 1.0
                passed = (tool_recall == 1.0 and answer_ok and cypher_ok)
                sql_ok = True
                win_ok = True
                page_ok = True
                spill_ok = True
                detail_msg = (
                    f"tools={exec_tools} (rec={tool_recall:.2f}), "
                    f"ans_facts={ans_hits}/{len(req_facts)}, ev_facts={ev_hits}/{len(req_facts)}, cypher_ok={cypher_ok}"
                )
            else:
                sql_ok = (not it.get("require_sql")) or any(
                    c.get("type") in ("metricflow_sql", "safe_sql") and c.get("sql") for c in citations
                )
                win_ok = (not it.get("require_window_time")) or any(
                    c.get("type") == "realtime" and c.get("reference_watermark_utc") for c in citations
                )
                page_ok = (not it.get("require_page_citation")) or has_page_cite
                spill_ok = (not it.get("require_sandbox_spill")) or any(
                    sr.get("spilled") and sr.get("table_ref") for sr in (state.get("sql_results") or [])
                )

                passed = (
                    tool_recall == 1.0
                    and doc_recall == 1.0
                    and fact_hit_rate >= 0.75
                    and sql_ok
                    and win_ok
                    and page_ok
                    and spill_ok
                )
                detail_msg = (
                    f"tools={exec_tools} (rec={tool_recall:.2f}), docs_rec={doc_recall:.2f}, "
                    f"facts={fact_hits}/{len(req_facts)}, sql_ok={sql_ok}, win_ok={win_ok}, "
                    f"page_ok={page_ok}, spill_ok={spill_ok}"
                )
            if state.get("tool_errors"):
                detail_msg += f", tool_errors={state['tool_errors']}"

            latency_ms = int((time.perf_counter() - t0) * 1000)
            faithfulness = 1.0 if passed else 0.0
            if trace_id:
                obs.score_trace(trace_id, "passed", 1.0 if passed else 0.0, comment=detail_msg)
                obs.score_trace(trace_id, "tool_recall", tool_recall, comment=detail_msg)
                obs.score_trace(trace_id, "doc_recall", doc_recall, comment=detail_msg)
                obs.score_trace(trace_id, "fact_hit_rate", fact_hit_rate, comment=detail_msg)

            _write_eval_run_row(
                run_id=f"{db_milestone}_{run_batch_id}_{q_id}",
                milestone=db_milestone,
                strategy_tag=strategy_tag,
                question_id=q_id,
                lang=lang,
                passed=passed,
                faithfulness_score=faithfulness,
                bq_bytes_scanned=bytes_scanned,
                cache_hit=question_cache_all_hit,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
                langfuse_trace_id=trace_id,
            )
            item_results.append(
                {
                    "id": q_id,
                    "lang": lang,
                    "intent": intent,
                    "chosen_tool": chosen_tool,
                    "expected_tools": expected_tools,
                    "passed": passed,
                    "max_rel_err_pct": 0.0,
                    "cache_all_hit": question_cache_all_hit,
                    "total_tokens": total_tokens,
                    "bytes_billed": bytes_scanned,
                    "latency_ms": latency_ms,
                    "langfuse_trace_id": trace_id,
                    "sql_attempts": sql_attempts,
                    "sql_repair_count": sql_repairs,
                    "sql_first_pass_success": sql_fp,
                    "retrieval_tokens": item_ret_tokens,
                    "fact_hit_rate": round(fact_hit_rate, 6),
                    "doc_recall": round(doc_recall, 6) if must_cite else None,
                    "verified_queries_recalled": recalled_vqr_count,
                    "verified_fast_path_hit": fast_path_hit,
                    "detail": detail_msg,
                }
            )
            continue

        with obs.trace_span(
            name=f"eval_{stage}_{q_id}",
            input={"question": question, "lang": lang, "intent": intent, "role": role},
            metadata={"run_batch_id": run_batch_id, "strategy_tag": strategy_tag, "stage": stage},
            user_id=f"eval-{role}",
            tags=[stage, lang, intent, strategy_tag],
        ) as root_span:
            trace_id = obs.get_current_trace_id()
            if trace_id:
                langfuse_traces_created += 1

            try:
                if intent == "doc_search":
                    chosen_tool = "search_context"
                    search_res = retrieval_router.search(
                        query=question,
                        role=role,
                        strategy=resolved_doc_strategy,
                        top_k=5,
                        use_rerank=True,
                    )
                    item_ret_tokens = int(getattr(search_res, "llm_tokens", 0) or 0)
                    total_tokens += item_ret_tokens
                    total_retrieval_tokens += item_ret_tokens
                    question_cache_all_hit = (
                        question_cache_all_hit
                        and bool(search_res.embed_cache_hit)
                        and (search_res.rerank_cache_hit is not False)
                    )
                    retrieved_paths = {c.doc_path.replace("\\", "/") for c in search_res.chunks}
                    must_cite = [p.replace("\\", "/") for p in (it.get("must_cite_docs") or [])]
                    if must_cite:
                        hits = sum(1 for target in must_cite if target in retrieved_paths)
                        recall_at_5 = hits / len(must_cite)
                    else:
                        recall_at_5 = 1.0 if search_res.chunks else 0.0
                    recall_at_5_scores.append(recall_at_5)
                    doc_recall_all_scores.append(recall_at_5)

                    tool_payload_for_llm = {
                        "tool": "search_context",
                        "strategy": search_res.strategy,
                        "chunks": [
                            {
                                "doc_path": c.doc_path,
                                "section_path": c.section_path,
                                "page_number": c.page_number,
                                "text": c.text,
                            }
                            for c in search_res.chunks
                        ],
                    }
                    synth_prompt = (
                        f"Question ({lang}): {question}\n"
                        f"Verified retrieved documents:\n{json.dumps(tool_payload_for_llm, ensure_ascii=False)}"
                    )
                    synth_resp = llm.generate(
                        prompt=synth_prompt,
                        tier="fast",
                        system_instruction=_SYNTHESIS_SYSTEM_PROMPT,
                        temperature=0.0,
                        trace_name=f"rag_synthesize_{q_id}",
                    )
                    total_tokens += synth_resp.total_tokens
                    question_cache_all_hit = question_cache_all_hit and synth_resp.cache_hit

                    corpus_lower = (
                        "\n".join(c.text for c in search_res.chunks) + "\n" + synth_resp.text
                    ).lower()
                    req_facts = [str(f) for f in (it.get("required_facts") or [])]
                    fact_hits = sum(1 for f in req_facts if f.lower() in corpus_lower)
                    fact_hit_rate = (fact_hits / len(req_facts)) if req_facts else 1.0
                    fact_hit_scores.append(fact_hit_rate)
                    passed = (recall_at_5 == 1.0) and (fact_hit_rate >= 0.8)
                    doc_pass_flags.append(bool(passed))
                    detail_msg = (
                        f"recall@5={recall_at_5:.2f}, fact_hit={fact_hits}/{len(req_facts)}, "
                        f"retrieved={sorted(retrieved_paths)}"
                    )
                    if root_span is not None:
                        root_span.update(
                            output={"answer": synth_resp.text, "passed": passed, "detail": detail_msg},
                            metadata={
                                "chosen_tool": chosen_tool,
                                "recall_at_5": recall_at_5,
                                "fact_hit_rate": fact_hit_rate,
                                "cache_all_hit": question_cache_all_hit,
                            },
                        )
                    if trace_id:
                        obs.score_trace(trace_id, "recall_at_5", recall_at_5, comment=detail_msg)
                        obs.score_trace(trace_id, "fact_hit_rate", fact_hit_rate, comment=detail_msg)
                    raise _SkipBatchSynth()

                routing_prompt = (
                    f"{semantic_summary}\n\n"
                    f"Real-time tool: query_realtime_metrics(category, lookback_minutes, include_alerts, severity, status)\n\n"
                    f"User question ({lang}): {question}"
                )
                route_resp = llm.generate(
                    prompt=routing_prompt,
                    tier="fast",
                    system_instruction=_ROUTING_SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                    trace_name=f"route_{q_id}",
                )
                total_tokens += route_resp.total_tokens
                question_cache_all_hit = question_cache_all_hit and route_resp.cache_hit

                plan = json.loads(_strip_json_fences(route_resp.text))
                chosen_tool = str(plan.get("tool", ""))

                if intent == "metric":
                    ref_spec = it["reference_spec"]
                    if chosen_tool != "run_metric":
                        raise ValueError(f"Expected tool 'run_metric', router chose '{chosen_tool}'.")

                    with obs.tool_span(name="run_metric", input=plan) as t_span:
                        try:
                            mf_res = mf_service.run_metric(
                                metrics=plan.get("metrics") or [],
                                group_by=plan.get("group_by") or [],
                                where=plan.get("where") or [],
                                start_time=plan.get("start_time"),
                                end_time=plan.get("end_time"),
                                order_by=plan.get("order_by") or None,
                                limit=plan.get("limit"),
                                role=role,
                            )
                        except Exception as first_err:
                            repair_prompt = (
                                f"{semantic_summary}\n\n"
                                f"Original question ({lang}): {question}\n"
                                f"MetricFlow error: {first_err}\n"
                                f"Failed plan JSON: {json.dumps(plan, ensure_ascii=False)}\n"
                                f"Return a repaired valid JSON plan for run_metric."
                            )
                            repair_resp = llm.generate(
                                prompt=repair_prompt,
                                tier="fast",
                                system_instruction=_ROUTING_SYSTEM_PROMPT,
                                temperature=0.0,
                                response_mime_type="application/json",
                                trace_name=f"repair_{q_id}",
                            )
                            total_tokens += repair_resp.total_tokens
                            question_cache_all_hit = question_cache_all_hit and repair_resp.cache_hit
                            plan = json.loads(_strip_json_fences(repair_resp.text))
                            mf_res = mf_service.run_metric(
                                metrics=plan.get("metrics") or [],
                                group_by=plan.get("group_by") or [],
                                where=plan.get("where") or [],
                                start_time=plan.get("start_time"),
                                end_time=plan.get("end_time"),
                                order_by=plan.get("order_by") or None,
                                limit=plan.get("limit"),
                                role=role,
                            )

                        bytes_scanned += mf_res.bytes_billed
                        question_cache_all_hit = question_cache_all_hit and mf_res.cache_hit
                        if t_span is not None:
                            t_span.update(
                                output={"row_count": len(mf_res.rows), "cache_hit": mf_res.cache_hit},
                                metadata={"bytes_billed": mf_res.bytes_billed, "executed_plan": plan},
                            )

                    baseline_sql = _build_powerbi_baseline_sql(ref_spec, catalog)
                    baseline_res = executor.execute_sql(
                        sql=baseline_sql,
                        role=role,
                        cache_namespace="eval_ground_truth",
                    )
                    question_cache_all_hit = question_cache_all_hit and baseline_res.cache_hit
                    bytes_scanned += baseline_res.bytes_billed

                    parity_ok, max_rel_err_pct, detail_msg = _compare_metric_rows(
                        actual_rows=mf_res.rows,
                        baseline_rows=baseline_res.rows,
                        metrics=ref_spec["metrics"],
                        group_by=ref_spec.get("group_by") or [],
                        tolerance_pct=tolerance_pct,
                        expected_limit=ref_spec.get("limit"),
                    )
                    batch_errors.append(max_rel_err_pct)

                    metrics_overlap = set(it.get("expected_metrics", [])).issubset(set(plan.get("metrics") or []))
                    passed = parity_ok and metrics_overlap
                    if not metrics_overlap:
                        detail_msg += f" | router_metrics_mismatch={plan.get('metrics')}"

                    tool_payload_for_llm = {
                        "tool": "run_metric",
                        "metrics": mf_res.metrics,
                        "row_count": len(mf_res.rows),
                        "sample_rows": mf_res.rows[:8],
                    }

                elif intent == "realtime_metric":
                    if chosen_tool != "query_realtime_metrics":
                        raise ValueError(f"Expected tool 'query_realtime_metrics', router chose '{chosen_tool}'.")

                    with obs.tool_span(name="query_realtime_metrics", input=plan) as t_span:
                        rt_res = rt_service.query_realtime_metrics(
                            category=plan.get("category"),
                            lookback_minutes=int(plan.get("lookback_minutes") or 15),
                            include_alerts=bool(plan.get("include_alerts", True)),
                            severity=plan.get("severity"),
                            status=plan.get("status") or "OPEN",
                        )
                        question_cache_all_hit = question_cache_all_hit and rt_res.cache_hit
                        if t_span is not None:
                            t_span.update(
                                output={
                                    "metric_row_count": len(rt_res.window_metrics),
                                    "alert_count": len(rt_res.anomaly_alerts),
                                    "cache_hit": rt_res.cache_hit,
                                }
                            )

                    has_metrics = len(rt_res.window_metrics) > 0
                    has_alert = len(rt_res.anomaly_alerts) > 0 if it.get("require_alert") else True
                    expected_cat = it.get("expected_category")
                    cat_ok = True
                    if expected_cat:
                        found_cats = {str(r.get("product_category", "")).lower() for r in rt_res.window_metrics}
                        cat_ok = expected_cat.lower() in found_cats
                    passed = has_metrics and has_alert and cat_ok
                    detail_msg = (
                        f"metrics_rows={len(rt_res.window_metrics)}, "
                        f"alerts={len(rt_res.anomaly_alerts)}, cat_ok={cat_ok}, wm={rt_res.reference_watermark_utc}"
                    )
                    tool_payload_for_llm = {
                        "tool": "query_realtime_metrics",
                        "window_mode": rt_res.window_mode,
                        "reference_watermark_utc": rt_res.reference_watermark_utc,
                        "window_metrics": rt_res.window_metrics[:6],
                        "anomaly_alerts": rt_res.anomaly_alerts[:5],
                    }
                else:
                    raise ValueError(f"Unsupported M2 intent '{intent}'")

                synth_prompt = (
                    f"Question ({lang}): {question}\n"
                    f"Verified tool data:\n{json.dumps(tool_payload_for_llm, ensure_ascii=False)}"
                )
                synth_resp = llm.generate(
                    prompt=synth_prompt,
                    tier="fast",
                    system_instruction=_SYNTHESIS_SYSTEM_PROMPT,
                    temperature=0.0,
                    trace_name=f"synthesize_{q_id}",
                )
                total_tokens += synth_resp.total_tokens
                question_cache_all_hit = question_cache_all_hit and synth_resp.cache_hit

                if root_span is not None:
                    root_span.update(
                        output={"answer": synth_resp.text, "passed": passed, "detail": detail_msg},
                        metadata={
                            "chosen_tool": chosen_tool,
                            "cache_all_hit": question_cache_all_hit,
                            "max_rel_err_pct": max_rel_err_pct,
                        },
                    )
            except _SkipBatchSynth:
                pass
            except Exception as exc:
                passed = False
                detail_msg = f"ERROR: {exc}"
                if root_span is not None:
                    root_span.update(output={"passed": False, "error": str(exc)})

        latency_ms = int((time.perf_counter() - t0) * 1000)
        faithfulness = 1.0 if passed else 0.0

        if trace_id:
            obs.score_trace(trace_id, "passed", 1.0 if passed else 0.0, comment=detail_msg)
            obs.score_trace(trace_id, "numeric_accuracy", faithfulness, comment=detail_msg)
            if intent == "metric":
                obs.score_trace(trace_id, "max_rel_error_pct", max_rel_err_pct, comment=detail_msg)

        run_id = f"{db_milestone}_{run_batch_id}_{q_id}"
        _write_eval_run_row(
            run_id=run_id,
            milestone=db_milestone,
            strategy_tag=strategy_tag,
            question_id=q_id,
            lang=lang,
            passed=passed,
            faithfulness_score=faithfulness,
            bq_bytes_scanned=bytes_scanned,
            cache_hit=question_cache_all_hit,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            langfuse_trace_id=trace_id,
        )

        item_results.append(
            {
                "id": q_id,
                "lang": lang,
                "intent": intent,
                "chosen_tool": chosen_tool,
                "expected_tools": expected_tools,
                "passed": passed,
                "max_rel_err_pct": round(max_rel_err_pct, 8),
                "cache_all_hit": question_cache_all_hit,
                "total_tokens": total_tokens,
                "bytes_billed": bytes_scanned,
                "latency_ms": latency_ms,
                "langfuse_trace_id": trace_id,
                "detail": detail_msg,
            }
        )

    finally:
        if wf is not None:
            wf.close()

    obs.flush()

    total_q = len(item_results)
    passed_q = sum(1 for r in item_results if r["passed"])
    ja_items = [r for r in item_results if r["lang"] == "ja"]
    en_items = [r for r in item_results if r["lang"] == "en"]
    cache_stats = cache.get_stats()
    llm_stats = llm.get_stats()
    bq_stats = executor.get_stats()
    rt_stats = rt_service.get_stats()

    latencies = sorted(int(r["latency_ms"]) for r in item_results)
    avg_latency_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    p50_latency_ms = latencies[len(latencies) // 2] if latencies else 0
    p95_idx = min(len(latencies) - 1, int(len(latencies) * 0.95)) if latencies else 0
    p95_latency_ms = latencies[p95_idx] if latencies else 0
    sql_first_pass_rate = (
        round(sum(1 for f in sql_first_pass_flags if f) / len(sql_first_pass_flags), 6)
        if sql_first_pass_flags
        else None
    )

    total_llm_tokens = sum(int(r["total_tokens"]) for r in item_results)
    effective_strategy = retrieval_router.resolve_strategy(resolved_doc_strategy)

    summary = {
        "stage": stage,
        "milestone": db_milestone,
        "strategy_tag": strategy_tag,
        "retrieval_strategy": effective_strategy,
        "run_batch_id": run_batch_id,
        "total_questions": total_q,
        "passed_questions": passed_q,
        "pass_rate": round(passed_q / total_q, 6),
        "ja_pass_rate": round(sum(1 for r in ja_items if r["passed"]) / len(ja_items), 6) if ja_items else 0.0,
        "en_pass_rate": round(sum(1 for r in en_items if r["passed"]) / len(en_items), 6) if en_items else 0.0,
        "max_batch_error_pct": round(max(batch_errors) if batch_errors else 0.0, 8),
        "avg_recall_at_5": round(sum(recall_at_5_scores) / len(recall_at_5_scores), 6) if recall_at_5_scores else None,
        "avg_tool_recall": round(sum(tool_recall_scores) / len(tool_recall_scores), 6) if tool_recall_scores else None,
        "avg_doc_recall": round(sum(doc_recall_scores) / len(doc_recall_scores), 6) if doc_recall_scores else None,
        "doc_question_count": len(doc_pass_flags),
        "doc_pass_rate": round(sum(1 for f in doc_pass_flags if f) / len(doc_pass_flags), 6) if doc_pass_flags else None,
        "avg_doc_recall_all": round(sum(doc_recall_all_scores) / len(doc_recall_all_scores), 6) if doc_recall_all_scores else None,
        "avg_fact_hit_rate": round(sum(fact_hit_scores) / len(fact_hit_scores), 6) if fact_hit_scores else None,
        "avg_answer_fact_hit_rate": round(sum(answer_fact_hit_scores) / len(answer_fact_hit_scores), 6) if answer_fact_hit_scores else None,
        "answer_pass_rate": round(sum(1 for f in answer_pass_flags if f) / len(answer_pass_flags), 6) if answer_pass_flags else None,
        "sql_first_pass_rate": sql_first_pass_rate,
        "total_sql_repairs": total_sql_repairs,
        "total_tokens": total_llm_tokens,
        "avg_tokens_per_question": round(total_llm_tokens / total_q, 2) if total_q else 0.0,
        "total_retrieval_tokens": total_retrieval_tokens,
        "avg_latency_ms": avg_latency_ms,
        "p50_latency_ms": p50_latency_ms,
        "p95_latency_ms": p95_latency_ms,
        "verified_query_hits": verified_query_hits,
        "verified_fast_path_hits": verified_fast_path_hits,
        "question_cache_hit_rate": round(sum(1 for r in item_results if r["cache_all_hit"]) / total_q, 6),
        "overall_cache_stats": cache_stats,
        "llm_stats": llm_stats,
        "bq_stats": bq_stats,
        "realtime_stats": rt_stats,
        "langfuse_traces_created": langfuse_traces_created,
        "results": item_results,
    }
    SUMMARY_OUTPUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M2 JA/EN bilingual golden evaluation.")
    parser.add_argument("--stage", default="M2", help="Milestone stage tag to evaluate.")
    parser.add_argument("--tag", default="m2_baseline", help="Strategy tag stored in eval_runs.")
    parser.add_argument("--no-sync-dataset", action="store_true", help="Skip Langfuse dataset item sync.")
    parser.add_argument("--no-verified-few-shot", action="store_true", help="Disable verified query recall/fast-path.")
    parser.add_argument("--no-memory", action="store_true", help="Disable user_memory loading.")
    parser.add_argument("--no-lineage-graph", action="store_true", help="Disable Neo4j lineage graph tool.")
    parser.add_argument("--milestone-label", default=None, help="Override eval_runs.milestone column.")
    parser.add_argument("--strategy", default=None, help="Retrieval strategy: hybrid | tree_index | llm_wiki | auto.")
    args = parser.parse_args()

    summary = run_eval(
        stage=args.stage,
        strategy_tag=args.tag,
        sync_dataset=not args.no_sync_dataset,
        enable_verified_few_shot=not args.no_verified_few_shot,
        enable_memory=not args.no_memory,
        enable_lineage_graph=not args.no_lineage_graph,
        milestone_label=args.milestone_label,
        retrieval_strategy=args.strategy,
    )

    print("=" * 72)
    print(f"{summary['stage']} Eval Summary (batch={summary['run_batch_id']}, tag={summary['strategy_tag']})")
    print("=" * 72)
    print(f"Questions Passed     : {summary['passed_questions']}/{summary['total_questions']} ({summary['pass_rate']*100:.2f}%)")
    print(f"  - JA Pass Rate     : {summary['ja_pass_rate']*100:.2f}%")
    print(f"  - EN Pass Rate     : {summary['en_pass_rate']*100:.2f}%")
    print(f"Max Batch Error (%)  : {summary['max_batch_error_pct']:.6f}% (target < 0.01%)")
    if summary.get("avg_recall_at_5") is not None:
        print(f"Avg Recall@5         : {summary['avg_recall_at_5']*100:.2f}% (target >= 85.00%)")
    if summary.get("avg_tool_recall") is not None:
        print(f"Avg Tool Recall      : {summary['avg_tool_recall']*100:.2f}%")
    if summary.get("avg_doc_recall") is not None:
        print(f"Avg Doc Recall       : {summary['avg_doc_recall']*100:.2f}%")
    if summary.get("sql_first_pass_rate") is not None:
        print(f"SQL 1st-Pass Rate    : {summary['sql_first_pass_rate']*100:.2f}% (repairs={summary['total_sql_repairs']})")
    print(f"Latency (avg/p50/p95): {summary['avg_latency_ms']:.1f} / {summary['p50_latency_ms']} / {summary['p95_latency_ms']} ms")
    print(f"Verified Query Hits  : {summary['verified_query_hits']} (fast-path={summary['verified_fast_path_hits']})")
    print(f"Overall Cache Hit %  : {summary['overall_cache_stats']['hit_rate']*100:.2f}% "
          f"({summary['overall_cache_stats']['hits']}/{summary['overall_cache_stats']['total']})")
    print(f"Gemini Cloud Calls   : {summary['llm_stats']['gemini_api_calls']} "
          f"(cloud tokens={summary['llm_stats']['gemini_cloud_tokens']}, saved={summary['llm_stats']['tokens_saved']})")
    print(f"BigQuery Cloud Execs : {summary['bq_stats']['bq_queries_executed']} "
          f"(bytes billed={summary['bq_stats']['bq_bytes_billed']})")
    print(f"Langfuse Traces Sent : {summary['langfuse_traces_created']}")
    print("=" * 72)

    failed = [r for r in summary["results"] if not r["passed"]]
    if failed:
        print("Failed items:")
        for r in failed:
            print(f"  - {r['id']} ({r['lang']}/{r['intent']}): {r['detail']}")

    if summary["pass_rate"] < 0.85 or summary["max_batch_error_pct"] >= 0.01:
        sys.exit(1)
    if summary.get("avg_recall_at_5") is not None and summary["avg_recall_at_5"] < 0.85:
        sys.exit(1)


class _SkipBatchSynth(Exception):
    """Internal control-flow signal for doc_search items already synthesized."""


if __name__ == "__main__":
    main()
