"""Isolated LangGraph Multi-Agent Sub-Graphs (EDD v2.1 - M8).

Each domain executes inside its own compiled `StateGraph` with a private
`TypedDict` state containing internal scratchpad fields (`raw_error`,
`repair_prompt`, `raw_candidates`, `raw_stdout`) that NEVER enter the parent
`AnalyticsAgentState`. Only distilled structured outputs, citations, and a
compact 1-line/short `summary_brief` are merged back into the main window.

Sub-graphs:
1. `realtime_subgraph`: `query_realtime_metrics`
2. `sql_subgraph`: `run_metric`, `run_safe_sql` (with private 1-shot self-repair)
3. `sandbox_subgraph`: `run_python_sandbox` (with private 1-shot self-repair)
4. `doc_subgraph`: `search_context` (ACL-enforced multi-strategy retrieval)
5. `lineage_subgraph`: `query_lineage_graph` (Neo4j CE multi-hop traversal)
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional, TypedDict

from langgraph.graph import END, StateGraph

from agent.graph.nodes import (
    AgentServices,
    _build_certified_table_prompt,
    _format_verified_few_shot_block,
    _normalize_order_by_args,
    _normalize_where_args,
    _strip_json_fences,
)
from agent.graph.state import AnalyticsAgentState
from agent.guards import QueryCostLimitExceededError, RoleAccessDeniedError
from agent.sandbox import SPILL_ROW_THRESHOLD, SandboxSecurityError

logger = logging.getLogger(__name__)

# Private scratchpad keys guaranteed never to exist on AnalyticsAgentState
PRIVATE_SCRATCHPAD_KEYS = frozenset(
    {
        "raw_error",
        "repair_prompt",
        "raw_candidates",
        "raw_stdout",
        "pending_repairs",
    }
)

SUBGRAPH_TOOL_MAP: dict[str, frozenset[str]] = {
    "realtime_subgraph": frozenset({"query_realtime_metrics"}),
    "sql_subgraph": frozenset({"run_metric", "run_safe_sql"}),
    "sandbox_subgraph": frozenset({"run_python_sandbox"}),
    "doc_subgraph": frozenset({"search_context"}),
    "lineage_subgraph": frozenset({"query_lineage_graph"}),
}


# ==============================================================================
# 1. Private Sub-Graph State Schemas
# ==============================================================================
class RealtimeSubgraphState(TypedDict, total=False):
    steps: list[dict[str, Any]]
    # Private scratchpad
    raw_error: str
    raw_candidates: list[dict[str, Any]]
    # Distilled outputs
    realtime_results: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    tool_calls_executed: list[str]
    tool_errors: list[str]
    cache_all_hit: bool
    summary_brief: str


class SQLSubgraphState(TypedDict, total=False):
    steps: list[dict[str, Any]]
    question: str
    role: str
    has_sandbox_step: bool
    recalled_verified_queries: list[dict[str, Any]]
    # Private scratchpad (never merged to parent)
    raw_error: str
    repair_prompt: str
    pending_repairs: list[dict[str, Any]]
    # Distilled outputs
    metric_results: list[dict[str, Any]]
    sql_results: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    tool_calls_executed: list[str]
    tool_errors: list[str]
    last_table_ref: Optional[str]
    sql_attempts: int
    sql_repair_count: int
    sql_any_first_pass_failed: bool
    bq_bytes_billed: int
    total_tokens: int
    cache_all_hit: bool
    summary_brief: str


class SandboxSubgraphState(TypedDict, total=False):
    steps: list[dict[str, Any]]
    last_table_ref: Optional[str]
    # Private scratchpad
    raw_error: str
    repair_prompt: str
    raw_stdout: str
    pending_repairs: list[dict[str, Any]]
    # Distilled outputs
    sandbox_results: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    tool_calls_executed: list[str]
    tool_errors: list[str]
    total_tokens: int
    cache_all_hit: bool
    summary_brief: str


class DocSubgraphState(TypedDict, total=False):
    steps: list[dict[str, Any]]
    question: str
    role: str
    retrieval_strategy: Optional[str]
    # Private scratchpad
    raw_error: str
    raw_candidates: list[dict[str, Any]]
    # Distilled outputs
    rag_results: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    tool_calls_executed: list[str]
    tool_errors: list[str]
    total_tokens: int
    cache_all_hit: bool
    summary_brief: str


class LineageSubgraphState(TypedDict, total=False):
    steps: list[dict[str, Any]]
    question: str
    role: str
    # Private scratchpad
    raw_error: str
    raw_candidates: list[dict[str, Any]]
    # Distilled outputs
    lineage_results: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    tool_calls_executed: list[str]
    tool_errors: list[str]
    cache_all_hit: bool
    summary_brief: str


# ==============================================================================
# 2. Sub-Graph Builders (Compiled Isolated StateGraphs)
# ==============================================================================
def build_realtime_subgraph(services: AgentServices):
    def fetch_realtime_windows(state: RealtimeSubgraphState) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        executed: list[str] = []
        errors: list[str] = []
        raw_candidates: list[dict[str, Any]] = []
        cache_all_hit = True
        raw_error = ""

        for step in state.get("steps") or []:
            args = dict(step.get("args") or {})
            try:
                rt_res = services.rt_service.query_realtime_metrics(  # type: ignore[union-attr]
                    category=args.get("category"),
                    lookback_minutes=int(args.get("lookback_minutes") or 15),
                    include_alerts=bool(args.get("include_alerts", True)),
                    severity=args.get("severity"),
                    status=args.get("status") or "OPEN",
                )
                rd = rt_res.to_dict()
                results.append(rd)
                raw_candidates.extend(rd.get("anomaly_alerts") or [])
                executed.append("query_realtime_metrics")
                cache_all_hit = cache_all_hit and rt_res.cache_hit
                citations.append(
                    {
                        "type": "realtime",
                        "reference_watermark_utc": rt_res.reference_watermark_utc,
                        "window_mode": rt_res.window_mode,
                        "metric_row_count": len(rt_res.window_metrics),
                        "alert_count": len(rt_res.anomaly_alerts),
                    }
                )
            except Exception as exc:
                raw_error = str(exc)
                errors.append(f"query_realtime_metrics: {exc}")

        return {
            "realtime_results": results,
            "citations": citations,
            "tool_calls_executed": executed,
            "tool_errors": errors,
            "cache_all_hit": cache_all_hit,
            "raw_candidates": raw_candidates,
            "raw_error": raw_error,
        }

    def summarize_realtime(state: RealtimeSubgraphState) -> dict[str, Any]:
        results = state.get("realtime_results") or []
        if not results:
            return {"summary_brief": "realtime_subgraph: 0 results"}
        wm = results[0].get("reference_watermark_utc") or "unknown"
        mode = results[0].get("window_mode") or "unknown"
        total_rows = sum(len(r.get("window_metrics") or []) for r in results)
        total_alerts = sum(len(r.get("anomaly_alerts") or []) for r in results)
        peak_cat = "N/A"
        peak_rr = -1.0
        for r in results:
            for row in r.get("window_metrics") or []:
                rr = float(row.get("return_rate") or 0.0)
                if rr > peak_rr:
                    peak_rr = rr
                    peak_cat = str(row.get("product_category") or "unknown")
        crit_alerts = sum(
            1
            for r in results
            for a in (r.get("anomaly_alerts") or [])
            if str(a.get("severity", "")).upper() == "CRITICAL"
        )
        brief = (
            f"watermark={wm} ({mode}), rows={total_rows}, alerts={total_alerts} "
            f"(CRITICAL={crit_alerts}), peak={peak_cat} ({peak_rr*100:.1f}%)"
            if peak_rr >= 0
            else f"watermark={wm} ({mode}), rows={total_rows}, alerts={total_alerts}"
        )
        return {"summary_brief": brief}

    g = StateGraph(RealtimeSubgraphState)
    g.add_node("fetch_realtime_windows", fetch_realtime_windows)
    g.add_node("summarize_realtime", summarize_realtime)
    g.set_entry_point("fetch_realtime_windows")
    g.add_edge("fetch_realtime_windows", "summarize_realtime")
    g.add_edge("summarize_realtime", END)
    return g.compile()


def build_sql_subgraph(services: AgentServices):
    def execute_sql_or_metric(state: SQLSubgraphState) -> dict[str, Any]:
        role = (state.get("role") or "analyst").strip().lower()
        has_sandbox_step = bool(state.get("has_sandbox_step", False))

        metric_results: list[dict[str, Any]] = []
        sql_results: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        executed: list[str] = []
        errors: list[str] = []
        pending_repairs: list[dict[str, Any]] = []
        last_table_ref: Optional[str] = None
        sql_attempts = 0
        sql_any_first_pass_failed = False
        bq_bytes = 0
        cache_all_hit = True
        raw_error = ""

        for step in state.get("steps") or []:
            tool_name = str(step.get("tool", "")).strip()
            args = dict(step.get("args") or {})
            try:
                if tool_name == "run_metric":
                    sql_attempts += 1
                    verified_sql = str(args.pop("_verified_sql", "") or "").strip()
                    args.pop("_verified_query_id", None)
                    norm_where = _normalize_where_args(args.get("where"))

                    if verified_sql:
                        exec_res = services.executor.execute_sql(  # type: ignore[union-attr]
                            sql=verified_sql,
                            role=role,
                            allow_time_spine=True,
                            cache_namespace="metricflow_query",
                        )
                        clean_cols = [c.lower() for c in exec_res.columns]
                        clean_rows = [{k.lower(): v for k, v in r.items()} for r in exec_res.rows]
                        metric_results.append(
                            {
                                "metrics": list(args.get("metrics") or []),
                                "group_by": list(args.get("group_by") or []),
                                "where": list(norm_where or []),
                                "columns": clean_cols,
                                "rows": clean_rows,
                                "row_count": len(clean_rows),
                                "compiled_sql": verified_sql,
                                "bytes_processed_estimate": exec_res.bytes_processed_estimate,
                                "bytes_billed": exec_res.bytes_billed,
                                "cache_hit": exec_res.cache_hit,
                                "cloud_executed": exec_res.cloud_executed,
                            }
                        )
                        executed.append("run_metric")
                        bq_bytes += exec_res.bytes_billed
                        cache_all_hit = cache_all_hit and exec_res.cache_hit
                        citations.append(
                            {
                                "type": "metricflow_sql",
                                "metrics": list(args.get("metrics") or []),
                                "sql": verified_sql,
                            }
                        )
                        continue

                    try:
                        mf_res = services.mf_service.run_metric(  # type: ignore[union-attr]
                            metrics=args.get("metrics") or [],
                            group_by=args.get("group_by") or None,
                            where=norm_where,
                            start_time=args.get("start_time"),
                            end_time=args.get("end_time"),
                            order_by=_normalize_order_by_args(args.get("order_by")),
                            limit=args.get("limit"),
                            role=role,
                        )
                        metric_results.append(mf_res.to_dict())
                        executed.append("run_metric")
                        bq_bytes += mf_res.bytes_billed
                        cache_all_hit = cache_all_hit and mf_res.cache_hit
                        citations.append(
                            {
                                "type": "metricflow_sql",
                                "metrics": mf_res.metrics,
                                "sql": mf_res.compiled_sql,
                            }
                        )
                    except Exception as first_err:
                        sql_any_first_pass_failed = True
                        raw_error = str(first_err)
                        pending_repairs.append({"tool": "run_metric", "args": args, "error": str(first_err)})

                elif tool_name == "run_safe_sql":
                    sql_attempts += 1
                    sql_text = str(args.pop("_verified_sql", None) or args.get("sql") or "")
                    args.pop("_verified_query_id", None)
                    try:
                        sql_res = services.executor.execute_sql(sql=sql_text, role=role)  # type: ignore[union-attr]
                    except (RoleAccessDeniedError, QueryCostLimitExceededError) as hard_err:
                        sql_any_first_pass_failed = True
                        raw_error = str(hard_err)
                        errors.append(f"run_safe_sql: {hard_err}")
                        continue
                    except Exception as first_sql_err:
                        sql_any_first_pass_failed = True
                        raw_error = str(first_sql_err)
                        pending_repairs.append(
                            {"tool": "run_safe_sql", "sql": sql_text, "error": str(first_sql_err)}
                        )
                        continue

                    spill = services.sandbox.spill_if_large(  # type: ignore[union-attr]
                        rows=sql_res.rows,
                        columns=sql_res.columns,
                        sql=sql_res.sql,
                        threshold=SPILL_ROW_THRESHOLD,
                        force_spill=has_sandbox_step,
                    )
                    if spill.table_ref:
                        last_table_ref = spill.table_ref
                    sql_results.append(
                        {
                            "sql": sql_res.sql,
                            "referenced_tables": sql_res.referenced_tables,
                            "columns": spill.columns,
                            "rows": spill.preview_rows,
                            "total_row_count": spill.total_row_count,
                            "spilled": spill.spilled,
                            "table_ref": spill.table_ref,
                            "column_stats": spill.column_stats,
                            "placeholder": spill.placeholder,
                        }
                    )
                    executed.append("run_safe_sql")
                    bq_bytes += sql_res.bytes_billed
                    cache_all_hit = cache_all_hit and sql_res.cache_hit
                    citations.append(
                        {
                            "type": "safe_sql",
                            "sql": sql_res.sql,
                            "table_ref": spill.table_ref,
                            "total_row_count": spill.total_row_count,
                        }
                    )
            except Exception as exc:
                raw_error = str(exc)
                errors.append(f"{tool_name}: {exc}")

        return {
            "metric_results": metric_results,
            "sql_results": sql_results,
            "citations": citations,
            "tool_calls_executed": executed,
            "tool_errors": errors,
            "pending_repairs": pending_repairs,
            "last_table_ref": last_table_ref,
            "sql_attempts": sql_attempts,
            "sql_any_first_pass_failed": sql_any_first_pass_failed,
            "bq_bytes_billed": bq_bytes,
            "cache_all_hit": cache_all_hit,
            "raw_error": raw_error,
        }

    def repair_sql_or_metric(state: SQLSubgraphState) -> dict[str, Any]:
        role = (state.get("role") or "analyst").strip().lower()
        question = state.get("question") or ""
        has_sandbox_step = bool(state.get("has_sandbox_step", False))
        few_shot_hint = _format_verified_few_shot_block(list(state.get("recalled_verified_queries") or []))

        metric_results = list(state.get("metric_results") or [])
        sql_results = list(state.get("sql_results") or [])
        citations = list(state.get("citations") or [])
        executed = list(state.get("tool_calls_executed") or [])
        errors = list(state.get("tool_errors") or [])
        last_table_ref = state.get("last_table_ref")
        bq_bytes = int(state.get("bq_bytes_billed") or 0)
        total_tokens = int(state.get("total_tokens") or 0)
        cache_all_hit = bool(state.get("cache_all_hit", True))
        repairs = 0
        last_prompt = ""

        for item in state.get("pending_repairs") or []:
            repairs += 1
            t_name = item["tool"]
            clean_err = re.sub(r"Job ID:\s*[A-Za-z0-9_-]+", "Job ID: <redacted>", str(item["error"]))
            try:
                if t_name == "run_metric":
                    args = item["args"]
                    repair_prompt = (
                        f"{services.mf_service.get_catalog_summary_for_prompt()}\n\n"  # type: ignore[union-attr]
                        f"{few_shot_hint}\n\n"
                        f"Question: {question}\n"
                        f"MetricFlow error: {clean_err}\n"
                        f"Failed args: {json.dumps(args, ensure_ascii=False)}\n"
                        f'Return STRICT JSON only: {{"metrics":[...],"group_by":[...],"where":[...],"start_time":"YYYY-MM-DD","end_time":"YYYY-MM-DD","order_by":null,"limit":null}}'
                    )
                    last_prompt = repair_prompt
                    rep = services.llm.generate(  # type: ignore[union-attr]
                        prompt=repair_prompt,
                        tier="fast",
                        temperature=0.0,
                        response_mime_type="application/json",
                        trace_name="langgraph_repair_metric",
                    )
                    total_tokens += rep.total_tokens
                    cache_all_hit = cache_all_hit and rep.cache_hit
                    fixed_args = json.loads(_strip_json_fences(rep.text))
                    mf_res = services.mf_service.run_metric(  # type: ignore[union-attr]
                        metrics=fixed_args.get("metrics") or [],
                        group_by=fixed_args.get("group_by") or None,
                        where=_normalize_where_args(fixed_args.get("where")),
                        start_time=fixed_args.get("start_time"),
                        end_time=fixed_args.get("end_time"),
                        order_by=_normalize_order_by_args(fixed_args.get("order_by")),
                        limit=fixed_args.get("limit"),
                        role=role,
                    )
                    metric_results.append(mf_res.to_dict())
                    executed.append("run_metric")
                    bq_bytes += mf_res.bytes_billed
                    cache_all_hit = cache_all_hit and mf_res.cache_hit
                    citations.append(
                        {
                            "type": "metricflow_sql",
                            "metrics": mf_res.metrics,
                            "sql": mf_res.compiled_sql,
                        }
                    )
                elif t_name == "run_safe_sql":
                    sql_text = item["sql"]
                    certified_tables = services.catalog.list_certified_assets(role=role)  # type: ignore[union-attr]
                    repair_prompt = (
                        f"{_build_certified_table_prompt(certified_tables)}\n\n"
                        f"{few_shot_hint}\n\n"
                        f"Question: {question}\n"
                        f"SQL error: {clean_err}\n"
                        f"Failed SQL: {sql_text}\n"
                        f'Return STRICT JSON only: {{"sql": "repaired single read-only BigQuery SELECT"}}'
                    )
                    last_prompt = repair_prompt
                    rep = services.llm.generate(  # type: ignore[union-attr]
                        prompt=repair_prompt,
                        tier="fast",
                        temperature=0.0,
                        response_mime_type="application/json",
                        trace_name="langgraph_repair_safe_sql",
                    )
                    total_tokens += rep.total_tokens
                    cache_all_hit = cache_all_hit and rep.cache_hit
                    fixed_sql = str(json.loads(_strip_json_fences(rep.text)).get("sql") or sql_text)
                    sql_res = services.executor.execute_sql(sql=fixed_sql, role=role)  # type: ignore[union-attr]
                    spill = services.sandbox.spill_if_large(  # type: ignore[union-attr]
                        rows=sql_res.rows,
                        columns=sql_res.columns,
                        sql=sql_res.sql,
                        threshold=SPILL_ROW_THRESHOLD,
                        force_spill=has_sandbox_step,
                    )
                    if spill.table_ref:
                        last_table_ref = spill.table_ref
                    sql_results.append(
                        {
                            "sql": sql_res.sql,
                            "referenced_tables": sql_res.referenced_tables,
                            "columns": spill.columns,
                            "rows": spill.preview_rows,
                            "total_row_count": spill.total_row_count,
                            "spilled": spill.spilled,
                            "table_ref": spill.table_ref,
                            "column_stats": spill.column_stats,
                            "placeholder": spill.placeholder,
                        }
                    )
                    executed.append("run_safe_sql")
                    bq_bytes += sql_res.bytes_billed
                    cache_all_hit = cache_all_hit and sql_res.cache_hit
                    citations.append(
                        {
                            "type": "safe_sql",
                            "sql": sql_res.sql,
                            "table_ref": spill.table_ref,
                            "total_row_count": spill.total_row_count,
                        }
                    )
            except Exception as exc:
                errors.append(f"{t_name}: {exc}")

        return {
            "metric_results": metric_results,
            "sql_results": sql_results,
            "citations": citations,
            "tool_calls_executed": executed,
            "tool_errors": errors,
            "last_table_ref": last_table_ref,
            "sql_repair_count": repairs,
            "bq_bytes_billed": bq_bytes,
            "total_tokens": total_tokens,
            "cache_all_hit": cache_all_hit,
            "repair_prompt": last_prompt,
            "pending_repairs": [],
        }

    def _route_repairs(state: SQLSubgraphState) -> str:
        return "repair_sql_or_metric" if state.get("pending_repairs") else "summarize_sql"

    def summarize_sql(state: SQLSubgraphState) -> dict[str, Any]:
        m_cnt = len(state.get("metric_results") or [])
        s_cnt = len(state.get("sql_results") or [])
        spilled = sum(1 for sr in (state.get("sql_results") or []) if sr.get("spilled"))
        metrics_names = sorted({m for mr in (state.get("metric_results") or []) for m in (mr.get("metrics") or [])})
        repairs = int(state.get("sql_repair_count") or 0)
        brief = (
            f"metric_queries={m_cnt} ({','.join(metrics_names) or 'none'}), "
            f"sql_queries={s_cnt} (spilled={spilled}), repairs={repairs}, "
            f"bytes_billed={int(state.get('bq_bytes_billed') or 0)}"
        )
        return {"summary_brief": brief}

    g = StateGraph(SQLSubgraphState)
    g.add_node("execute_sql_or_metric", execute_sql_or_metric)
    g.add_node("repair_sql_or_metric", repair_sql_or_metric)
    g.add_node("summarize_sql", summarize_sql)
    g.set_entry_point("execute_sql_or_metric")
    g.add_conditional_edges(
        "execute_sql_or_metric",
        _route_repairs,
        {"repair_sql_or_metric": "repair_sql_or_metric", "summarize_sql": "summarize_sql"},
    )
    g.add_edge("repair_sql_or_metric", "summarize_sql")
    g.add_edge("summarize_sql", END)
    return g.compile()


def build_sandbox_subgraph(services: AgentServices):
    def execute_sandbox(state: SandboxSubgraphState) -> dict[str, Any]:
        last_ref = state.get("last_table_ref")
        sandbox_results: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        executed: list[str] = []
        errors: list[str] = []
        pending_repairs: list[dict[str, Any]] = []
        raw_error = ""
        raw_stdout = ""

        for step in state.get("steps") or []:
            args = dict(step.get("args") or {})
            raw_ref = str(args.get("table_ref") or "$LAST_TABLE_REF")
            resolved_ref = last_ref if raw_ref == "$LAST_TABLE_REF" else raw_ref
            code = str(args.get("code") or "")
            if not resolved_ref:
                raw_error = "No spilled DuckDB table_ref available for run_python_sandbox."
                errors.append(f"run_python_sandbox: {raw_error}")
                continue
            try:
                sbx_res = services.sandbox.run_python_sandbox(table_ref=resolved_ref, code=code)  # type: ignore[union-attr]
                raw_stdout += sbx_res.stdout or ""
                if sbx_res.error and not isinstance(sbx_res.error, SandboxSecurityError):
                    raw_error = str(sbx_res.error)
                    pending_repairs.append({"table_ref": resolved_ref, "code": code, "error": str(sbx_res.error)})
                    continue
                d = sbx_res.to_dict()
                d["stdout"] = str(d.get("stdout") or "")[:500]
                sandbox_results.append(d)
                executed.append("run_python_sandbox")
                citations.append(
                    {
                        "type": "sandbox",
                        "table_ref": resolved_ref,
                        "charts": sbx_res.charts,
                    }
                )
            except Exception as exc:
                raw_error = str(exc)
                errors.append(f"run_python_sandbox: {exc}")

        return {
            "sandbox_results": sandbox_results,
            "citations": citations,
            "tool_calls_executed": executed,
            "tool_errors": errors,
            "pending_repairs": pending_repairs,
            "raw_error": raw_error,
            "raw_stdout": raw_stdout,
        }

    def repair_sandbox_code(state: SandboxSubgraphState) -> dict[str, Any]:
        sandbox_results = list(state.get("sandbox_results") or [])
        citations = list(state.get("citations") or [])
        executed = list(state.get("tool_calls_executed") or [])
        errors = list(state.get("tool_errors") or [])
        total_tokens = int(state.get("total_tokens") or 0)
        cache_all_hit = bool(state.get("cache_all_hit", True))
        last_prompt = ""

        for item in state.get("pending_repairs") or []:
            repair_prompt = (
                f"Sandbox Python error: {item['error']}\n"
                f"Previous code:\n{item['code']}\n"
                f'Return STRICT JSON only: {{"code": "fixed python code using df and result=..."}}'
            )
            last_prompt = repair_prompt
            try:
                rep = services.llm.generate(  # type: ignore[union-attr]
                    prompt=repair_prompt,
                    tier="fast",
                    temperature=0.0,
                    response_mime_type="application/json",
                    trace_name="langgraph_repair_sandbox",
                )
                total_tokens += rep.total_tokens
                cache_all_hit = cache_all_hit and rep.cache_hit
                fixed_code = json.loads(_strip_json_fences(rep.text)).get("code") or item["code"]
                sbx_res = services.sandbox.run_python_sandbox(table_ref=item["table_ref"], code=fixed_code)  # type: ignore[union-attr]
                d = sbx_res.to_dict()
                d["stdout"] = str(d.get("stdout") or "")[:500]
                sandbox_results.append(d)
                executed.append("run_python_sandbox")
                citations.append(
                    {
                        "type": "sandbox",
                        "table_ref": item["table_ref"],
                        "charts": sbx_res.charts,
                    }
                )
            except Exception as exc:
                errors.append(f"run_python_sandbox: {exc}")

        return {
            "sandbox_results": sandbox_results,
            "citations": citations,
            "tool_calls_executed": executed,
            "tool_errors": errors,
            "total_tokens": total_tokens,
            "cache_all_hit": cache_all_hit,
            "repair_prompt": last_prompt,
            "pending_repairs": [],
        }

    def _route_repairs(state: SandboxSubgraphState) -> str:
        return "repair_sandbox_code" if state.get("pending_repairs") else "summarize_sandbox"

    def summarize_sandbox(state: SandboxSubgraphState) -> dict[str, Any]:
        results = state.get("sandbox_results") or []
        charts = sum(len(r.get("charts") or []) for r in results)
        ok = sum(1 for r in results if not r.get("error"))
        brief = f"sandbox_runs={len(results)} (ok={ok}), charts={charts}, ref={state.get('last_table_ref') or 'none'}"
        return {"summary_brief": brief}

    g = StateGraph(SandboxSubgraphState)
    g.add_node("execute_sandbox", execute_sandbox)
    g.add_node("repair_sandbox_code", repair_sandbox_code)
    g.add_node("summarize_sandbox", summarize_sandbox)
    g.set_entry_point("execute_sandbox")
    g.add_conditional_edges(
        "execute_sandbox",
        _route_repairs,
        {"repair_sandbox_code": "repair_sandbox_code", "summarize_sandbox": "summarize_sandbox"},
    )
    g.add_edge("repair_sandbox_code", "summarize_sandbox")
    g.add_edge("summarize_sandbox", END)
    return g.compile()


def build_doc_subgraph(services: AgentServices):
    def retrieve_documents(state: DocSubgraphState) -> dict[str, Any]:
        question = state.get("question") or ""
        role = (state.get("role") or "analyst").strip().lower()
        rag_results: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        executed: list[str] = []
        errors: list[str] = []
        raw_candidates: list[dict[str, Any]] = []
        total_tokens = 0
        cache_all_hit = True
        raw_error = ""

        for step in state.get("steps") or []:
            args = dict(step.get("args") or {})
            try:
                chosen_strategy = state.get("retrieval_strategy") or args.get("strategy") or "auto"
                rag_res = services.retrieval_router.search(  # type: ignore[union-attr]
                    query=str(args.get("query") or question),
                    role=role,
                    strategy=str(chosen_strategy),
                    top_k=int(args.get("top_k") or 5),
                    lang_filter=args.get("lang_filter"),
                    use_rerank=bool(args.get("use_rerank", True)),
                )
                d = rag_res.to_dict()
                raw_candidates.extend(d.get("chunks") or [])
                rag_results.append(d)
                executed.append("search_context")
                total_tokens += int(getattr(rag_res, "llm_tokens", 0) or 0)
                cache_all_hit = (
                    cache_all_hit
                    and bool(rag_res.embed_cache_hit)
                    and (rag_res.rerank_cache_hit is not False)
                )
                for ch in rag_res.chunks:
                    citations.append(
                        {
                            "type": "document",
                            "doc_path": ch.doc_path,
                            "section_path": ch.section_path,
                            "page_number": ch.page_number,
                        }
                    )
            except Exception as exc:
                raw_error = str(exc)
                errors.append(f"search_context: {exc}")

        return {
            "rag_results": rag_results,
            "citations": citations,
            "tool_calls_executed": executed,
            "tool_errors": errors,
            "total_tokens": total_tokens,
            "cache_all_hit": cache_all_hit,
            "raw_candidates": raw_candidates,
            "raw_error": raw_error,
        }

    def distill_document_evidence(state: DocSubgraphState) -> dict[str, Any]:
        results = state.get("rag_results") or []
        docs = sorted(
            {
                str(ch.get("doc_path"))
                for r in results
                for ch in (r.get("chunks") or [])
                if ch.get("doc_path")
            }
        )
        chunk_cnt = sum(len(r.get("chunks") or []) for r in results)
        strategy = results[0].get("strategy") if results else "none"
        brief = f"strategy={strategy}, chunks={chunk_cnt}, docs={', '.join(docs[:4])}"
        return {"summary_brief": brief}

    g = StateGraph(DocSubgraphState)
    g.add_node("retrieve_documents", retrieve_documents)
    g.add_node("distill_document_evidence", distill_document_evidence)
    g.set_entry_point("retrieve_documents")
    g.add_edge("retrieve_documents", "distill_document_evidence")
    g.add_edge("distill_document_evidence", END)
    return g.compile()


def build_lineage_subgraph(services: AgentServices):
    def traverse_lineage(state: LineageSubgraphState) -> dict[str, Any]:
        question = state.get("question") or ""
        role = (state.get("role") or "analyst").strip().lower()
        lineage_results: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        executed: list[str] = []
        errors: list[str] = []
        raw_candidates: list[dict[str, Any]] = []
        cache_all_hit = True
        raw_error = ""

        for step in state.get("steps") or []:
            args = dict(step.get("args") or {})
            try:
                lg_res = services.get_lineage_graph().query_lineage_graph(
                    entity=str(args.get("entity") or question),
                    hops=int(args.get("hops") or 5),
                    direction=str(args.get("direction") or "both"),
                    include_columns=bool(args.get("include_columns", False)),
                    role=role,
                )
                d = lg_res.to_dict()
                raw_candidates.extend(d.get("nodes") or [])
                lineage_results.append(d)
                executed.append("query_lineage_graph")
                cache_all_hit = cache_all_hit and lg_res.cache_hit
                citations.append(
                    {
                        "type": "neo4j_lineage",
                        "entity": lg_res.resolved_node_id or lg_res.entity,
                        "hops": lg_res.hops,
                        "cypher": lg_res.cypher_queries,
                    }
                )
            except Exception as exc:
                raw_error = str(exc)
                errors.append(f"query_lineage_graph: {exc}")

        return {
            "lineage_results": lineage_results,
            "citations": citations,
            "tool_calls_executed": executed,
            "tool_errors": errors,
            "cache_all_hit": cache_all_hit,
            "raw_candidates": raw_candidates,
            "raw_error": raw_error,
        }

    def summarize_lineage(state: LineageSubgraphState) -> dict[str, Any]:
        results = state.get("lineage_results") or []
        entities = [str(r.get("resolved_node_id") or r.get("entity")) for r in results]
        up_cnt = sum(len(r.get("upstream_paths") or []) for r in results)
        dn_cnt = sum(len(r.get("downstream_paths") or []) for r in results)
        ont_cnt = sum(len(r.get("ontology_paths") or []) for r in results)
        col_cnt = sum(len(r.get("column_lineage_paths") or []) for r in results)
        brief = f"entities={','.join(entities) or 'none'}, up={up_cnt}, down={dn_cnt}, ont={ont_cnt}, col={col_cnt}"
        return {"summary_brief": brief}

    g = StateGraph(LineageSubgraphState)
    g.add_node("traverse_lineage", traverse_lineage)
    g.add_node("summarize_lineage", summarize_lineage)
    g.set_entry_point("traverse_lineage")
    g.add_edge("traverse_lineage", "summarize_lineage")
    g.add_edge("summarize_lineage", END)
    return g.compile()


# ==============================================================================
# 3. Parent-Graph Node Wrappers (Strict Isolation Merge Boundary)
# ==============================================================================
def _filter_steps(state: AnalyticsAgentState, sg_name: str) -> list[dict[str, Any]]:
    owned = SUBGRAPH_TOOL_MAP[sg_name]
    return [
        s
        for s in (state.get("tool_plan") or [])
        if isinstance(s, dict) and str(s.get("tool", "")).strip() in owned
    ]


def _merge_brief(state: AnalyticsAgentState, sg_name: str, brief: str) -> tuple[list[str], dict[str, str]]:
    invoked = list(state.get("subagents_invoked") or [])
    if sg_name not in invoked:
        invoked.append(sg_name)
    briefs = dict(state.get("subagent_briefs") or {})
    briefs[sg_name] = brief
    return invoked, briefs


def make_realtime_subgraph_node(services: AgentServices):
    compiled = build_realtime_subgraph(services)

    def realtime_subgraph_node(state: AnalyticsAgentState) -> dict[str, Any]:
        steps = _filter_steps(state, "realtime_subgraph")
        if not steps:
            return {}
        with services.observability.tool_span(
            name="langgraph_subgraph_realtime",
            input={"steps": steps},
        ) as span:
            out = compiled.invoke({"steps": steps})
            if span is not None:
                span.update(output={"summary_brief": out.get("summary_brief"), "errors": out.get("tool_errors")})
        invoked, briefs = _merge_brief(state, "realtime_subgraph", str(out.get("summary_brief") or ""))
        return {
            "subagents_invoked": invoked,
            "subagent_briefs": briefs,
            "realtime_results": list(state.get("realtime_results") or []) + list(out.get("realtime_results") or []),
            "citations": list(state.get("citations") or []) + list(out.get("citations") or []),
            "tool_calls_executed": list(state.get("tool_calls_executed") or []) + list(out.get("tool_calls_executed") or []),
            "tool_errors": list(state.get("tool_errors") or []) + list(out.get("tool_errors") or []),
            "cache_all_hit": bool(state.get("cache_all_hit", True)) and bool(out.get("cache_all_hit", True)),
        }

    return realtime_subgraph_node


def make_sql_subgraph_node(services: AgentServices):
    compiled = build_sql_subgraph(services)

    def sql_subgraph_node(state: AnalyticsAgentState) -> dict[str, Any]:
        steps = _filter_steps(state, "sql_subgraph")
        if not steps:
            return {}
        has_sandbox_step = any(
            str(s.get("tool", "")).strip() == "run_python_sandbox"
            for s in (state.get("tool_plan") or [])
        )
        with services.observability.tool_span(
            name="langgraph_subgraph_sql",
            input={"steps": len(steps), "role": state.get("role")},
        ) as span:
            out = compiled.invoke(
                {
                    "steps": steps,
                    "question": state.get("question") or "",
                    "role": state.get("role") or "analyst",
                    "has_sandbox_step": has_sandbox_step,
                    "recalled_verified_queries": list(state.get("recalled_verified_queries") or []),
                }
            )
            if span is not None:
                span.update(output={"summary_brief": out.get("summary_brief"), "errors": out.get("tool_errors")})
        invoked, briefs = _merge_brief(state, "sql_subgraph", str(out.get("summary_brief") or ""))
        attempts = int(state.get("sql_attempts") or 0) + int(out.get("sql_attempts") or 0)
        any_failed = bool(out.get("sql_any_first_pass_failed", False))
        prev_fp = state.get("sql_first_pass_success")
        if prev_fp is False:
            any_failed = True
        sql_fp: Optional[bool] = (not any_failed) if attempts > 0 else None
        return {
            "subagents_invoked": invoked,
            "subagent_briefs": briefs,
            "metric_results": list(state.get("metric_results") or []) + list(out.get("metric_results") or []),
            "sql_results": list(state.get("sql_results") or []) + list(out.get("sql_results") or []),
            "citations": list(state.get("citations") or []) + list(out.get("citations") or []),
            "tool_calls_executed": list(state.get("tool_calls_executed") or []) + list(out.get("tool_calls_executed") or []),
            "tool_errors": list(state.get("tool_errors") or []) + list(out.get("tool_errors") or []),
            "last_table_ref": out.get("last_table_ref") or state.get("last_table_ref"),
            "sql_attempts": attempts,
            "sql_repair_count": int(state.get("sql_repair_count") or 0) + int(out.get("sql_repair_count") or 0),
            "sql_first_pass_success": sql_fp,
            "bq_bytes_billed": int(state.get("bq_bytes_billed") or 0) + int(out.get("bq_bytes_billed") or 0),
            "total_tokens": int(state.get("total_tokens") or 0) + int(out.get("total_tokens") or 0),
            "cache_all_hit": bool(state.get("cache_all_hit", True)) and bool(out.get("cache_all_hit", True)),
        }

    return sql_subgraph_node


def make_sandbox_subgraph_node(services: AgentServices):
    compiled = build_sandbox_subgraph(services)

    def sandbox_subgraph_node(state: AnalyticsAgentState) -> dict[str, Any]:
        steps = _filter_steps(state, "sandbox_subgraph")
        if not steps:
            return {}
        with services.observability.tool_span(
            name="langgraph_subgraph_sandbox",
            input={"steps": len(steps), "last_table_ref": state.get("last_table_ref")},
        ) as span:
            out = compiled.invoke(
                {
                    "steps": steps,
                    "last_table_ref": state.get("last_table_ref"),
                }
            )
            if span is not None:
                span.update(output={"summary_brief": out.get("summary_brief"), "errors": out.get("tool_errors")})
        invoked, briefs = _merge_brief(state, "sandbox_subgraph", str(out.get("summary_brief") or ""))
        return {
            "subagents_invoked": invoked,
            "subagent_briefs": briefs,
            "sandbox_results": list(state.get("sandbox_results") or []) + list(out.get("sandbox_results") or []),
            "citations": list(state.get("citations") or []) + list(out.get("citations") or []),
            "tool_calls_executed": list(state.get("tool_calls_executed") or []) + list(out.get("tool_calls_executed") or []),
            "tool_errors": list(state.get("tool_errors") or []) + list(out.get("tool_errors") or []),
            "total_tokens": int(state.get("total_tokens") or 0) + int(out.get("total_tokens") or 0),
            "cache_all_hit": bool(state.get("cache_all_hit", True)) and bool(out.get("cache_all_hit", True)),
        }

    return sandbox_subgraph_node


def make_doc_subgraph_node(services: AgentServices):
    compiled = build_doc_subgraph(services)

    def doc_subgraph_node(state: AnalyticsAgentState) -> dict[str, Any]:
        steps = _filter_steps(state, "doc_subgraph")
        if not steps:
            return {}
        with services.observability.tool_span(
            name="langgraph_subgraph_doc",
            input={"steps": len(steps), "role": state.get("role")},
        ) as span:
            out = compiled.invoke(
                {
                    "steps": steps,
                    "question": state.get("question") or "",
                    "role": state.get("role") or "analyst",
                    "retrieval_strategy": state.get("retrieval_strategy"),
                }
            )
            if span is not None:
                span.update(output={"summary_brief": out.get("summary_brief"), "errors": out.get("tool_errors")})
        invoked, briefs = _merge_brief(state, "doc_subgraph", str(out.get("summary_brief") or ""))
        return {
            "subagents_invoked": invoked,
            "subagent_briefs": briefs,
            "rag_results": list(state.get("rag_results") or []) + list(out.get("rag_results") or []),
            "citations": list(state.get("citations") or []) + list(out.get("citations") or []),
            "tool_calls_executed": list(state.get("tool_calls_executed") or []) + list(out.get("tool_calls_executed") or []),
            "tool_errors": list(state.get("tool_errors") or []) + list(out.get("tool_errors") or []),
            "total_tokens": int(state.get("total_tokens") or 0) + int(out.get("total_tokens") or 0),
            "cache_all_hit": bool(state.get("cache_all_hit", True)) and bool(out.get("cache_all_hit", True)),
        }

    return doc_subgraph_node


def make_lineage_subgraph_node(services: AgentServices):
    compiled = build_lineage_subgraph(services)

    def lineage_subgraph_node(state: AnalyticsAgentState) -> dict[str, Any]:
        steps = _filter_steps(state, "lineage_subgraph")
        if not steps:
            return {}
        with services.observability.tool_span(
            name="langgraph_subgraph_lineage",
            input={"steps": len(steps), "role": state.get("role")},
        ) as span:
            out = compiled.invoke(
                {
                    "steps": steps,
                    "question": state.get("question") or "",
                    "role": state.get("role") or "analyst",
                }
            )
            if span is not None:
                span.update(output={"summary_brief": out.get("summary_brief"), "errors": out.get("tool_errors")})
        invoked, briefs = _merge_brief(state, "lineage_subgraph", str(out.get("summary_brief") or ""))
        return {
            "subagents_invoked": invoked,
            "subagent_briefs": briefs,
            "lineage_results": list(state.get("lineage_results") or []) + list(out.get("lineage_results") or []),
            "citations": list(state.get("citations") or []) + list(out.get("citations") or []),
            "tool_calls_executed": list(state.get("tool_calls_executed") or []) + list(out.get("tool_calls_executed") or []),
            "tool_errors": list(state.get("tool_errors") or []) + list(out.get("tool_errors") or []),
            "cache_all_hit": bool(state.get("cache_all_hit", True)) and bool(out.get("cache_all_hit", True)),
        }

    return lineage_subgraph_node
