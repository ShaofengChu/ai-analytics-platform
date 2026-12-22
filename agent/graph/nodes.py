"""LangGraph Nodes: Router, Tool Execution, Context Assembler, Synthesis (EDD v2.1 - M4).

All certified table names and schemas are resolved dynamically from
`CertifiedCatalog` (`dbt/target/manifest.json`) — zero hardcoded physical table names.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.cache import PostgresExecutionCache
from agent.graph.state import AnalyticsAgentState
from agent.guards import CertifiedCatalog, SafeBigQueryExecutor
from agent.llm import GeminiGateway
from agent.observability import ObservabilityManager
from agent.realtime import RealtimeMetricsService
from agent.sandbox import SPILL_ROW_THRESHOLD, DuckDBSandbox, SandboxSecurityError
from agent.semantic import MetricFlowService
from context_engine.assembler import ContextAssembler
from context_engine.retrieval.qdrant_hybrid import QdrantHybridRetriever

logger = logging.getLogger(__name__)

_JA_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")

_ROUTER_SYSTEM_PROMPT = """You are the planning router for an enterprise JA/EN AI Data Analytics Agent.
Analyze the user's question and output STRICT JSON only (no markdown fences) selecting ALL tools needed to answer thoroughly:

{
  "intent": "metric" | "realtime_metric" | "doc_search" | "sql_sandbox" | "hybrid_attribution",
  "rationale": "short 1-sentence reason",
  "tool_plan": [
    {"tool": "...", "args": {...}}
  ]
}

Available tools & exact schemas:
1. `query_realtime_metrics`
   args: {"category": null_or_str, "lookback_minutes": int(default 15), "include_alerts": true, "severity": null_or_str, "status": "OPEN"}
   Use for recent/live streaming windows (15m/30m/60m), current anomalies, or active return-rate alerts.
   Preserve exact category casing ("Women", "Swim", "Jeans", "Accessories", or null for all categories).

2. `run_metric`
   args: {"metrics": [...], "group_by": [...], "where": [...], "start_time": "YYYY-MM-DD", "end_time": "YYYY-MM-DD", "order_by": null_or_list, "limit": null_or_int}
   Use for historical/batch KPIs, trends, and category/country/channel comparisons.
   Always put date ranges in start_time/end_time ("YYYY-MM-DD"), never inside where.
   If no specific date range is mentioned for a historical comparison/trend, use start_time "2024-01-01", end_time "2026-12-31" and group_by ["metric_time__quarter"] or ["metric_time__year"].

3. `search_context`
   args: {"query": "concise search terms", "top_k": 5, "lang_filter": null, "use_rerank": true}
   Use for business policies, sizing change PDFs, logistics SLA tables, pricing handbooks, postmortems, SOPs, promo calendars, and KPI definitions.
   Always leave `lang_filter` as null for cross-lingual JA/EN retrieval unless the user explicitly asks to restrict document language.

4. `run_safe_sql`
   args: {"sql": "SELECT ... FROM <exact certified relation_name> ..."}
   Use ONLY when raw/detailed rows from a certified table are requested or needed for statistical analysis in `run_python_sandbox`.
   Results > 20 rows auto-spill to DuckDB sandbox returning a `table_ref`.

5. `run_python_sandbox`
   args: {"table_ref": "$LAST_TABLE_REF", "code": "python snippet using df, np, pd, result=..."}
   Use AFTER `run_safe_sql` when correlation, percentiles, standard deviation, regression, outlier detection, or charts (`save_chart('name')`) are requested.
   Allowed imports only: duckdb, pandas, numpy, math, statistics, json, datetime, collections, itertools, matplotlib.pyplot, scipy.stats.

Routing rules:
- If the question asks why a current/recent alert occurred in light of historical trend AND policy/PDF docs, plan ALL THREE: `query_realtime_metrics` + `run_metric` + `search_context` with `intent: "hybrid_attribution"`.
- If the question combines historical metrics with policy/PDF/DOCX/PPTX docs, plan BOTH `run_metric` + `search_context`.
- If the question asks for detailed certified rows + statistical calculation (correlation, std, percentiles, chart), plan `run_safe_sql` followed by `run_python_sandbox` with `"table_ref": "$LAST_TABLE_REF"`.
- Always use exact certified relation names provided in the dynamic table catalog below.
- Return valid JSON object only."""


def _detect_lang(question: str, explicit_lang: Optional[str] = None) -> str:
    if explicit_lang and explicit_lang.lower() in ("ja", "en"):
        return explicit_lang.lower()
    return "ja" if _JA_RE.search(question or "") else "en"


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


def _normalize_where_args(raw_where: Any) -> Optional[list[str]]:
    if not raw_where:
        return None
    out: list[str] = []

    def _dict_to_clause(d: dict[str, Any]) -> list[str]:
        keys_low = {str(k).lower(): k for k in d}
        if any(k in keys_low for k in ("field", "dimension", "column")) and "value" in keys_low:
            f_key = keys_low.get("field") or keys_low.get("dimension") or keys_low["column"]
            op_key = keys_low.get("operator") or keys_low.get("op")
            val_key = keys_low["value"]
            op = str(d[op_key]).strip() if op_key else "="
            val = d[val_key]
            if isinstance(val, (list, tuple)):
                quoted = ", ".join(f"'{v}'" for v in val)
                return [f"{d[f_key]} IN ({quoted})"]
            return [f"{d[f_key]} {op} '{val}'"]
        return [f"{k} = '{v}'" for k, v in d.items()]

    if isinstance(raw_where, dict):
        return _dict_to_clause(raw_where) or None
    if isinstance(raw_where, str):
        return [raw_where]
    for item in raw_where:
        if isinstance(item, str) and item.strip():
            out.append(item)
        elif isinstance(item, dict):
            out.extend(_dict_to_clause(item))
    return out or None


def _build_certified_table_prompt(certified_tables: list[dict[str, Any]]) -> str:
    lines = ["Certified BigQuery Tables (use exact relation_name for run_safe_sql):"]
    for t in sorted(certified_tables, key=lambda x: x.get("model_name", "")):
        cols = [f"{c['name']}({c.get('data_type', '')})" for c in (t.get("columns") or [])[:18]]
        lines.append(f"- {t['model_name']} -> {t['relation_name']} | cols: {', '.join(cols)}")
    return "\n".join(lines)


@dataclass
class AgentServices:
    """Shared dependency container for LangGraph node execution."""

    cache: PostgresExecutionCache = field(default_factory=PostgresExecutionCache)
    observability: ObservabilityManager = field(default_factory=ObservabilityManager)
    catalog: Optional[CertifiedCatalog] = None
    executor: Optional[SafeBigQueryExecutor] = None
    mf_service: Optional[MetricFlowService] = None
    rt_service: Optional[RealtimeMetricsService] = None
    retriever: Optional[QdrantHybridRetriever] = None
    llm: Optional[GeminiGateway] = None
    sandbox: Optional[DuckDBSandbox] = None
    assembler: Optional[ContextAssembler] = None

    def __post_init__(self) -> None:
        if self.catalog is None:
            self.catalog = CertifiedCatalog.from_dbt_artifacts()
        if self.executor is None:
            self.executor = SafeBigQueryExecutor(catalog=self.catalog, cache=self.cache)
        if self.mf_service is None:
            self.mf_service = MetricFlowService(
                catalog=self.catalog,
                cache=self.cache,
                executor=self.executor,
            )
        if self.rt_service is None:
            self.rt_service = RealtimeMetricsService(cache=self.cache)
        if self.llm is None:
            self.llm = GeminiGateway(cache=self.cache, observability=self.observability)
        if self.retriever is None:
            self.retriever = QdrantHybridRetriever(gateway=self.llm, observability=self.observability)
        if self.sandbox is None:
            self.sandbox = DuckDBSandbox()
        if self.assembler is None:
            self.assembler = ContextAssembler()


def make_router_node(services: AgentServices):
    def router_node(state: AnalyticsAgentState) -> dict[str, Any]:
        question = state["question"]
        role = (state.get("role") or "analyst").strip().lower()
        lang = _detect_lang(question, state.get("lang"))

        certified_tables = services.catalog.list_certified_assets(role=role)  # type: ignore[union-attr]
        semantic_summary = services.mf_service.get_catalog_summary_for_prompt()  # type: ignore[union-attr]
        tables_prompt = _build_certified_table_prompt(certified_tables)

        history_hint = ""
        hist = state.get("conversation_history") or []
        if hist:
            last = hist[-1]
            history_hint = f"\nPrevious turn context: {str(last.get('content', ''))[:200]}\n"

        prompt = (
            f"{semantic_summary}\n\n"
            f"{tables_prompt}\n"
            f"{history_hint}\n"
            f"Caller role: {role}\n"
            f"User question ({lang}): {question}"
        )

        with services.observability.tool_span(
            name="langgraph_node_router",
            input={"question": question, "role": role, "lang": lang},
        ) as span:
            resp = services.llm.generate(  # type: ignore[union-attr]
                prompt=prompt,
                tier="fast",
                system_instruction=_ROUTER_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                trace_name="langgraph_router",
            )
            try:
                parsed = json.loads(_strip_json_fences(resp.text))
            except Exception as exc:
                logger.warning("Router JSON parse failed (%s); raw=%s", exc, resp.text[:200])
                parsed = {"intent": "doc_search", "rationale": "fallback", "tool_plan": []}

            intent = str(parsed.get("intent") or "hybrid_attribution")
            rationale = str(parsed.get("rationale") or "")
            raw_plan = parsed.get("tool_plan") or []
            tool_plan = [step for step in raw_plan if isinstance(step, dict) and step.get("tool")]

            if span is not None:
                span.update(
                    output={"intent": intent, "tool_plan": tool_plan, "rationale": rationale},
                    metadata={"cache_hit": resp.cache_hit, "tokens": resp.total_tokens},
                )

        return {
            "lang": lang,
            "role": role,
            "intent": intent,
            "router_rationale": rationale,
            "tool_plan": tool_plan,
            "total_tokens": int(state.get("total_tokens") or 0) + resp.total_tokens,
            "cache_all_hit": bool(state.get("cache_all_hit", True)) and resp.cache_hit,
        }

    return router_node


def make_tool_execution_node(services: AgentServices):
    def tool_execution_node(state: AnalyticsAgentState) -> dict[str, Any]:
        role = (state.get("role") or "analyst").strip().lower()
        question = state["question"]
        tool_plan = state.get("tool_plan") or []
        has_sandbox_step = any(s.get("tool") == "run_python_sandbox" for s in tool_plan)

        executed: list[str] = []
        metric_results: list[dict[str, Any]] = []
        realtime_results: list[dict[str, Any]] = []
        rag_results: list[dict[str, Any]] = []
        sql_results: list[dict[str, Any]] = []
        sandbox_results: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        errors: list[str] = []

        total_tokens = int(state.get("total_tokens") or 0)
        cache_all_hit = bool(state.get("cache_all_hit", True))
        bq_bytes = int(state.get("bq_bytes_billed") or 0)
        last_table_ref: Optional[str] = state.get("last_table_ref")

        with services.observability.tool_span(
            name="langgraph_node_tool_execution",
            input={"tool_plan": tool_plan, "role": role},
        ) as node_span:
            for step in tool_plan:
                tool_name = str(step.get("tool", "")).strip()
                args = dict(step.get("args") or {})
                try:
                    if tool_name == "query_realtime_metrics":
                        rt_res = services.rt_service.query_realtime_metrics(  # type: ignore[union-attr]
                            category=args.get("category"),
                            lookback_minutes=int(args.get("lookback_minutes") or 15),
                            include_alerts=bool(args.get("include_alerts", True)),
                            severity=args.get("severity"),
                            status=args.get("status") or "OPEN",
                        )
                        rd = rt_res.to_dict()
                        realtime_results.append(rd)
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

                    elif tool_name == "run_metric":
                        norm_where = _normalize_where_args(args.get("where"))
                        try:
                            mf_res = services.mf_service.run_metric(  # type: ignore[union-attr]
                                metrics=args.get("metrics") or [],
                                group_by=args.get("group_by") or None,
                                where=norm_where,
                                start_time=args.get("start_time"),
                                end_time=args.get("end_time"),
                                order_by=args.get("order_by") or None,
                                limit=args.get("limit"),
                                role=role,
                            )
                        except Exception as first_err:
                            clean_err = re.sub(r"Job ID:\s*[A-Za-z0-9_-]+", "Job ID: <redacted>", str(first_err))
                            repair_prompt = (
                                f"{services.mf_service.get_catalog_summary_for_prompt()}\n\n"  # type: ignore[union-attr]
                                f"Question: {question}\n"
                                f"MetricFlow error: {clean_err}\n"
                                f"Failed args: {json.dumps(args, ensure_ascii=False)}\n"
                                f'Return STRICT JSON only: {{"metrics":[...],"group_by":[...],"where":[...],"start_time":"YYYY-MM-DD","end_time":"YYYY-MM-DD","order_by":null,"limit":null}}'
                            )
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
                                order_by=fixed_args.get("order_by") or None,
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

                    elif tool_name == "search_context":
                        rag_res = services.retriever.search(  # type: ignore[union-attr]
                            query=str(args.get("query") or question),
                            role=role,
                            top_k=int(args.get("top_k") or 5),
                            lang_filter=args.get("lang_filter"),
                            use_rerank=bool(args.get("use_rerank", True)),
                        )
                        rag_results.append(rag_res.to_dict())
                        executed.append("search_context")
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

                    elif tool_name == "run_safe_sql":
                        sql_text = str(args.get("sql") or "")
                        sql_res = services.executor.execute_sql(sql=sql_text, role=role)  # type: ignore[union-attr]
                        spill = services.sandbox.spill_if_large(  # type: ignore[union-attr]
                            rows=sql_res.rows,
                            columns=sql_res.columns,
                            sql=sql_res.sql,
                            threshold=SPILL_ROW_THRESHOLD,
                            force_spill=has_sandbox_step,
                        )
                        if spill.table_ref:
                            last_table_ref = spill.table_ref
                        sql_entry = {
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
                        sql_results.append(sql_entry)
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

                    elif tool_name == "run_python_sandbox":
                        raw_ref = str(args.get("table_ref") or "$LAST_TABLE_REF")
                        resolved_ref = last_table_ref if raw_ref == "$LAST_TABLE_REF" else raw_ref
                        if not resolved_ref:
                            raise ValueError("No spilled DuckDB table_ref available for run_python_sandbox.")
                        code = str(args.get("code") or "")
                        sbx_res = services.sandbox.run_python_sandbox(table_ref=resolved_ref, code=code)  # type: ignore[union-attr]
                        if sbx_res.error and not isinstance(sbx_res.error, SandboxSecurityError):
                            repair_prompt = (
                                f"Sandbox Python error: {sbx_res.error}\n"
                                f"Previous code:\n{code}\n"
                                f"Return STRICT JSON only: {{\"code\": \"fixed python code using df and result=...\"}}"
                            )
                            rep = services.llm.generate(  # type: ignore[union-attr]
                                prompt=repair_prompt,
                                tier="fast",
                                temperature=0.0,
                                response_mime_type="application/json",
                                trace_name="langgraph_repair_sandbox",
                            )
                            total_tokens += rep.total_tokens
                            cache_all_hit = cache_all_hit and rep.cache_hit
                            fixed_code = json.loads(_strip_json_fences(rep.text)).get("code") or code
                            sbx_res = services.sandbox.run_python_sandbox(table_ref=resolved_ref, code=fixed_code)  # type: ignore[union-attr]

                        sandbox_results.append(sbx_res.to_dict())
                        executed.append("run_python_sandbox")
                        citations.append(
                            {
                                "type": "sandbox",
                                "table_ref": resolved_ref,
                                "charts": sbx_res.charts,
                            }
                        )
                    else:
                        errors.append(f"Unknown planned tool '{tool_name}' skipped.")
                except Exception as exc:
                    logger.warning("Tool '%s' execution error: %s", tool_name, exc)
                    errors.append(f"{tool_name}: {exc}")

            if node_span is not None:
                node_span.update(
                    output={
                        "tool_calls_executed": executed,
                        "errors": errors,
                        "last_table_ref": last_table_ref,
                    }
                )

        return {
            "tool_calls_executed": executed,
            "metric_results": metric_results,
            "realtime_results": realtime_results,
            "rag_results": rag_results,
            "sql_results": sql_results,
            "sandbox_results": sandbox_results,
            "last_table_ref": last_table_ref,
            "tool_errors": errors,
            "citations": citations,
            "total_tokens": total_tokens,
            "cache_all_hit": cache_all_hit,
            "bq_bytes_billed": bq_bytes,
        }

    return tool_execution_node


def make_context_assembler_node(services: AgentServices):
    def context_assembler_node(state: AnalyticsAgentState) -> dict[str, Any]:
        role = (state.get("role") or "analyst").strip().lower()
        lang = state.get("lang") or _detect_lang(state["question"])
        certified_tables = services.catalog.list_certified_assets(role=role)  # type: ignore[union-attr]
        semantic_summary = services.mf_service.get_catalog_summary_for_prompt()  # type: ignore[union-attr]

        assembled = services.assembler.assemble(  # type: ignore[union-attr]
            question=state["question"],
            lang=lang,
            semantic_summary=semantic_summary,
            certified_tables=certified_tables,
            realtime_results=state.get("realtime_results"),
            metric_results=state.get("metric_results"),
            sql_results=state.get("sql_results"),
            sandbox_results=state.get("sandbox_results"),
            rag_results=state.get("rag_results"),
            tool_errors=state.get("tool_errors"),
            conversation_history=state.get("conversation_history"),
            user_memory=state.get("user_memory"),
            verified_queries=state.get("verified_queries"),
        )
        return {
            "assembled_system_prefix": assembled.system_prefix,
            "assembled_user_prompt": assembled.user_prompt,
            "context_budget_report": assembled.to_budget_report(),
        }

    return context_assembler_node


def make_synthesis_node(services: AgentServices):
    def synthesis_node(state: AnalyticsAgentState) -> dict[str, Any]:
        executed = state.get("tool_calls_executed") or []
        intent = state.get("intent") or ""
        tier = "reasoning" if (len(executed) >= 2 or intent == "hybrid_attribution") else "fast"

        with services.observability.tool_span(
            name="langgraph_node_synthesis",
            input={"tier": tier, "executed_tools": executed, "lang": state.get("lang")},
        ) as span:
            resp = services.llm.generate(  # type: ignore[union-attr]
                prompt=state["assembled_user_prompt"],
                system_instruction=state["assembled_system_prefix"],
                tier=tier,
                temperature=0.0,
                trace_name="langgraph_synthesis",
            )
            if span is not None:
                span.update(
                    output={"answer_chars": len(resp.text)},
                    metadata={"tier": tier, "model": resp.model, "cache_hit": resp.cache_hit},
                )

        return {
            "final_answer": resp.text,
            "total_tokens": int(state.get("total_tokens") or 0) + resp.total_tokens,
            "cache_all_hit": bool(state.get("cache_all_hit", True)) and resp.cache_hit,
        }

    return synthesis_node
