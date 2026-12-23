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
from agent.guards import (
    CertifiedCatalog,
    QueryCostLimitExceededError,
    RoleAccessDeniedError,
    SafeBigQueryExecutor,
)
from agent.llm import GeminiGateway
from agent.memory import MemoryService
from agent.observability import ObservabilityManager
from agent.realtime import RealtimeMetricsService
from agent.sandbox import SPILL_ROW_THRESHOLD, DuckDBSandbox, SandboxSecurityError
from agent.semantic import MetricFlowService
from context_engine.assembler import ContextAssembler, estimate_tokens
from context_engine.graph_neo4j import Neo4jLineageGraph
from context_engine.retrieval.qdrant_hybrid import QdrantHybridRetriever
from context_engine.retrieval.router import RetrievalRouter

logger = logging.getLogger(__name__)

_JA_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_FACT_TOKEN_RE = re.compile(r"(?:[A-Z]{2,}-[A-Z0-9-]+|\b\d{4}\b|\b\d+(?:\.\d+)?%?\b)")
_COMPACT_SYSTEM_PROMPT = """You are a concise bilingual (JA/EN) conversation memory compactor.
Merge the previous summary (if any) and older dialogue turns into a compact bullet-point summary.
Preserve ONLY verified facts: metrics, dates, categories, SKUs, confirmed definitions, user preferences, and any DuckDB sandbox handle (`sbx_...`).
Do not invent facts. Keep it under 220 words."""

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

_ROUTER_SYSTEM_PROMPT_WITH_GRAPH = _ROUTER_SYSTEM_PROMPT.replace(
    '- Return valid JSON object only."""',
    "",
).replace(
    "- Return valid JSON object only.",
    """6. `query_lineage_graph`
   args: {"entity": "node/metric/topic/column/ontology name", "hops": 5, "direction": "both" | "upstream" | "downstream" | "ontology", "include_columns": bool}
   Use for ANY question about:
   - Data lineage (upstream sources, downstream BI/mart impact, schema-change impact analysis, snapshot dependencies)
   - Streaming pipeline topology (Kafka topics like `ecom.returns.events` / `ecom.orders.events`, Flink SQL jobs, BigQuery Storage Write API sink, real-time Postgres tables)
   - Column-level lineage (set `include_columns: true` and pass `<model>.<column>` or model name)
   - Metric factor decomposition (`gross_margin`, `net_revenue`, `gmv`, `return_rate` causal factors & formulas)
   - Business ontology entity relationships (`Customer`, `Order`, `OrderItem`, `Product`, `DistributionCenter`, `ReturnEvent`, `AnomalyAlert`)
   Set `intent: "lineage_graph"` when graph traversal is the primary task (you may emit multiple `query_lineage_graph` calls if needed).
- Return valid JSON object only.""",
)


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


def _normalize_order_by_args(raw_order_by: Any) -> Optional[list[str]]:
    if not raw_order_by:
        return None
    items = raw_order_by if isinstance(raw_order_by, (list, tuple)) else [raw_order_by]
    out: list[str] = []
    for item in items:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, dict):
            keys_low = {str(k).lower(): k for k in item}
            name_key = next(
                (keys_low[k] for k in ("metric", "field", "column", "dimension", "name", "by") if k in keys_low),
                None,
            )
            dir_key = next((keys_low[k] for k in ("direction", "order", "dir", "sort") if k in keys_low), None)
            if name_key and item[name_key]:
                name = str(item[name_key]).strip()
                direction = str(item[dir_key]).strip().lower() if dir_key and item[dir_key] else "asc"
                if direction.startswith("desc") and not name.startswith("-"):
                    out.append(f"-{name}")
                else:
                    out.append(name)
    return out or None


def _build_certified_table_prompt(certified_tables: list[dict[str, Any]]) -> str:
    lines = ["Certified BigQuery Tables (use exact relation_name for run_safe_sql):"]
    for t in sorted(certified_tables, key=lambda x: x.get("model_name", "")):
        cols = [f"{c['name']}({c.get('data_type', '')})" for c in (t.get("columns") or [])[:18]]
        lines.append(f"- {t['model_name']} -> {t['relation_name']} | cols: {', '.join(cols)}")
    return "\n".join(lines)


def _normalize_question_for_match(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip().lower())
    return s.rstrip("。.!?！？")


def _is_high_confidence_verified_match(question: str, candidate: dict[str, Any]) -> bool:
    """Return True only when a recalled verified query is a high-confidence match."""
    plan = candidate.get("tool_plan") or []
    if not plan:
        return False
    cand_q = str(candidate.get("question") or "")
    if _normalize_question_for_match(question) == _normalize_question_for_match(cand_q):
        return True
    dense_sim = float(candidate.get("dense_similarity") or 0.0)
    if dense_sim >= 0.96:
        q_tokens = set(_FACT_TOKEN_RE.findall(question))
        c_tokens = set(_FACT_TOKEN_RE.findall(cand_q))
        if q_tokens == c_tokens:
            return True
    return False


def _format_verified_few_shot_block(recalled: list[dict[str, Any]]) -> str:
    if not recalled:
        return ""
    lines = ["Verified Golden Query Examples (reuse exact patterns when relevant):"]
    for idx, r in enumerate(recalled, start=1):
        metrics = ", ".join(r.get("metrics_used") or []) or "sql"
        sql_one = " ".join(str(r.get("canonical_sql") or "").split())[:260]
        lines.append(
            f"{idx}. [{r.get('lang')}/{r.get('intent_type')} | sim={float(r.get('dense_similarity', 0)):.2f}] "
            f"Q: {r.get('question')} | Metrics: {metrics} | SQL: {sql_one}"
        )
    return "\n".join(lines)


def _split_history_by_user_turns(
    history: list[dict[str, Any]],
    max_recent_user_turns: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    user_indices = [i for i, t in enumerate(history) if str(t.get("role", "")).lower() == "user"]
    if len(user_indices) <= max_recent_user_turns:
        return [], list(history)
    cutoff_idx = user_indices[-max_recent_user_turns]
    return list(history[:cutoff_idx]), list(history[cutoff_idx:])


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
    retrieval_router: Optional[RetrievalRouter] = None
    lineage_graph: Optional[Neo4jLineageGraph] = None
    llm: Optional[GeminiGateway] = None
    sandbox: Optional[DuckDBSandbox] = None
    assembler: Optional[ContextAssembler] = None
    memory: Optional[MemoryService] = None
    max_recent_turns: int = 3
    compaction_token_threshold: int = 1800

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
        if self.retrieval_router is None:
            self.retrieval_router = RetrievalRouter(
                gateway=self.llm,
                observability=self.observability,
                hybrid_retriever=self.retriever,
            )
        if self.sandbox is None:
            self.sandbox = DuckDBSandbox()
        if self.assembler is None:
            self.assembler = ContextAssembler()
        if self.memory is None:
            self.memory = MemoryService(
                catalog=self.catalog,
                gateway=self.llm,
                observability=self.observability,
            )


    def get_lineage_graph(self) -> Neo4jLineageGraph:
        if self.lineage_graph is None:
            self.lineage_graph = Neo4jLineageGraph(
                cache=self.cache,
                observability=self.observability,
            )
        return self.lineage_graph


def make_memory_loader_node(services: AgentServices):
    def memory_loader_node(state: AnalyticsAgentState) -> dict[str, Any]:
        question = state["question"]
        role = (state.get("role") or "analyst").strip().lower()
        user_id = (state.get("user_id") or f"agent-{role}").strip()
        lang = _detect_lang(question, state.get("lang"))
        enable_memory = bool(state.get("enable_memory", True))
        enable_vqr = bool(state.get("enable_verified_few_shot", True))
        cache_all_hit = bool(state.get("cache_all_hit", True))

        existing_memories = list(state.get("user_memory") or [])
        recalled_mem_dicts: list[dict[str, Any]] = []
        merged_memories = list(existing_memories)

        existing_vqr = list(state.get("verified_queries") or [])
        recalled_vqr_dicts: list[dict[str, Any]] = []
        merged_vqr = list(existing_vqr)

        if services.memory is not None:
            if enable_memory:
                try:
                    mem_records = services.memory.get_user_memories(user_id=user_id, limit=20)
                    recalled_mem_dicts = [m.to_dict() for m in mem_records]
                    for line in services.memory.format_user_memories_for_prompt(mem_records):
                        if line not in merged_memories:
                            merged_memories.append(line)
                except Exception as exc:
                    logger.warning("Failed to load user_memory for '%s': %s", user_id, exc)

            if enable_vqr:
                try:
                    vqr_res = services.memory.recall_verified_queries(
                        question=question,
                        role=role,
                        top_k=3,
                        min_similarity=0.55,
                    )
                    cache_all_hit = cache_all_hit and bool(vqr_res.embed_cache_hit)
                    recalled_vqr_dicts = [r.to_dict() for r in vqr_res.records]
                    for line in services.memory.format_verified_queries_for_prompt(vqr_res.records):
                        if line not in merged_vqr:
                            merged_vqr.append(line)
                except Exception as exc:
                    logger.warning("Failed to recall verified_queries: %s", exc)

        return {
            "lang": lang,
            "role": role,
            "user_id": user_id,
            "user_memory": merged_memories,
            "recalled_user_memories": recalled_mem_dicts,
            "verified_queries": merged_vqr,
            "recalled_verified_queries": recalled_vqr_dicts,
            "cache_all_hit": cache_all_hit,
        }

    return memory_loader_node


def make_router_node(services: AgentServices):
    def router_node(state: AnalyticsAgentState) -> dict[str, Any]:
        question = state["question"]
        role = (state.get("role") or "analyst").strip().lower()
        lang = _detect_lang(question, state.get("lang"))
        enable_vqr = bool(state.get("enable_verified_few_shot", True))
        enable_graph = bool(state.get("enable_lineage_graph", False))
        recalled_vqr = list(state.get("recalled_verified_queries") or [])

        # High-confidence verified golden query fast-path (skips router LLM call, 0 extra tokens)
        if enable_vqr and recalled_vqr:
            top_cand = recalled_vqr[0]
            if _is_high_confidence_verified_match(question, top_cand):
                cloned_plan: list[dict[str, Any]] = []
                sql_attached = False
                for step in top_cand.get("tool_plan") or []:
                    if not isinstance(step, dict) or not step.get("tool"):
                        continue
                    t_name = str(step["tool"]).strip()
                    t_args = dict(step.get("args") or {})
                    if not sql_attached and t_name in ("run_metric", "run_safe_sql") and top_cand.get("canonical_sql"):
                        t_args["_verified_sql"] = str(top_cand["canonical_sql"])
                        t_args["_verified_query_id"] = str(top_cand.get("query_id") or "")
                        sql_attached = True
                    cloned_plan.append({"tool": t_name, "args": t_args})

                return {
                    "lang": lang,
                    "role": role,
                    "intent": str(top_cand.get("intent_type") or "hybrid_attribution"),
                    "router_rationale": f"Verified golden query fast-path (id={top_cand.get('query_id')}, sim={top_cand.get('dense_similarity')})",
                    "tool_plan": cloned_plan,
                    "verified_fast_path_hit": True,
                    "total_tokens": int(state.get("total_tokens") or 0),
                    "cache_all_hit": bool(state.get("cache_all_hit", True)),
                }

        certified_tables = services.catalog.list_certified_assets(role=role)  # type: ignore[union-attr]
        semantic_summary = services.mf_service.get_catalog_summary_for_prompt()  # type: ignore[union-attr]
        tables_prompt = _build_certified_table_prompt(certified_tables)
        few_shot_block = _format_verified_few_shot_block(recalled_vqr) if enable_vqr else ""

        memory_hint = ""
        user_mem = state.get("user_memory") or []
        if user_mem:
            memory_hint = "\nUser Memory:\n" + "\n".join(f"- {m}" for m in user_mem) + "\n"

        history_hint = ""
        compacted_summary = str(state.get("compacted_summary") or "").strip()
        if compacted_summary:
            history_hint += f"\nCompacted Session Summary:\n{compacted_summary}\n"
        hist = state.get("conversation_history") or []
        if hist:
            last = hist[-1]
            history_hint += f"\nPrevious turn context: {str(last.get('content', ''))[:200]}\n"

        if not few_shot_block and not memory_hint and not compacted_summary:
            prompt = (
                f"{semantic_summary}\n\n"
                f"{tables_prompt}\n"
                f"{history_hint}\n"
                f"Caller role: {role}\n"
                f"User question ({lang}): {question}"
            )
        else:
            prompt_parts = [semantic_summary, tables_prompt]
            if few_shot_block:
                prompt_parts.append(few_shot_block)
            if memory_hint:
                prompt_parts.append(memory_hint.strip())
            if history_hint:
                prompt_parts.append(history_hint.strip())
            prompt_parts.append(f"Caller role: {role}\nUser question ({lang}): {question}")
            prompt = "\n\n".join(prompt_parts)

        with services.observability.tool_span(
            name="langgraph_node_router",
            input={"question": question, "role": role, "lang": lang, "few_shot_count": len(recalled_vqr), "enable_graph": enable_graph},
        ) as span:
            sys_prompt = _ROUTER_SYSTEM_PROMPT_WITH_GRAPH if enable_graph else _ROUTER_SYSTEM_PROMPT
            resp = services.llm.generate(  # type: ignore[union-attr]
                prompt=prompt,
                tier="fast",
                system_instruction=sys_prompt,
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
            "verified_fast_path_hit": False,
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
        lineage_results: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        errors: list[str] = []

        total_tokens = int(state.get("total_tokens") or 0)
        cache_all_hit = bool(state.get("cache_all_hit", True))
        bq_bytes = int(state.get("bq_bytes_billed") or 0)
        last_table_ref: Optional[str] = state.get("last_table_ref")
        sql_attempts = 0
        sql_repair_count = 0
        sql_any_first_pass_failed = False
        recalled_vqr = list(state.get("recalled_verified_queries") or [])
        few_shot_repair_hint = _format_verified_few_shot_block(recalled_vqr)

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
                        except Exception as first_err:
                            sql_any_first_pass_failed = True
                            sql_repair_count += 1
                            clean_err = re.sub(r"Job ID:\s*[A-Za-z0-9_-]+", "Job ID: <redacted>", str(first_err))
                            repair_prompt = (
                                f"{services.mf_service.get_catalog_summary_for_prompt()}\n\n"  # type: ignore[union-attr]
                                f"{few_shot_repair_hint}\n\n"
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

                    elif tool_name == "search_context":
                        chosen_strategy = state.get("retrieval_strategy") or args.get("strategy") or "auto"
                        rag_res = services.retrieval_router.search(  # type: ignore[union-attr]
                            query=str(args.get("query") or question),
                            role=role,
                            strategy=str(chosen_strategy),
                            top_k=int(args.get("top_k") or 5),
                            lang_filter=args.get("lang_filter"),
                            use_rerank=bool(args.get("use_rerank", True)),
                        )
                        rag_results.append(rag_res.to_dict())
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

                    elif tool_name == "run_safe_sql":
                        sql_attempts += 1
                        sql_text = str(args.pop("_verified_sql", None) or args.get("sql") or "")
                        args.pop("_verified_query_id", None)
                        try:
                            sql_res = services.executor.execute_sql(sql=sql_text, role=role)  # type: ignore[union-attr]
                        except (RoleAccessDeniedError, QueryCostLimitExceededError):
                            sql_any_first_pass_failed = True
                            raise
                        except Exception as first_sql_err:
                            sql_any_first_pass_failed = True
                            sql_repair_count += 1
                            clean_err = re.sub(r"Job ID:\s*[A-Za-z0-9_-]+", "Job ID: <redacted>", str(first_sql_err))
                            certified_tables = services.catalog.list_certified_assets(role=role)  # type: ignore[union-attr]
                            repair_prompt = (
                                f"{_build_certified_table_prompt(certified_tables)}\n\n"
                                f"{few_shot_repair_hint}\n\n"
                                f"Question: {question}\n"
                                f"SQL error: {clean_err}\n"
                                f"Failed SQL: {sql_text}\n"
                                f'Return STRICT JSON only: {{"sql": "repaired single read-only BigQuery SELECT"}}'
                            )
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
                    elif tool_name == "query_lineage_graph":
                        lg_res = services.get_lineage_graph().query_lineage_graph(
                            entity=str(args.get("entity") or question),
                            hops=int(args.get("hops") or 5),
                            direction=str(args.get("direction") or "both"),
                            include_columns=bool(args.get("include_columns", False)),
                            role=role,
                        )
                        lineage_results.append(lg_res.to_dict())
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

        sql_first_pass_success: Optional[bool] = (not sql_any_first_pass_failed) if sql_attempts > 0 else None
        return {
            "tool_calls_executed": executed,
            "metric_results": metric_results,
            "realtime_results": realtime_results,
            "rag_results": rag_results,
            "sql_results": sql_results,
            "sandbox_results": sandbox_results,
            "lineage_results": lineage_results,
            "last_table_ref": last_table_ref,
            "tool_errors": errors,
            "citations": citations,
            "total_tokens": total_tokens,
            "cache_all_hit": cache_all_hit,
            "bq_bytes_billed": bq_bytes,
            "sql_attempts": sql_attempts,
            "sql_repair_count": sql_repair_count,
            "sql_first_pass_success": sql_first_pass_success,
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
            lineage_results=state.get("lineage_results"),
            tool_errors=state.get("tool_errors"),
            subagent_briefs=state.get("subagent_briefs"),
            conversation_history=state.get("conversation_history"),
            compacted_summary=state.get("compacted_summary"),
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


def make_compact_memory_node(services: AgentServices):
    def compact_memory_node(state: AnalyticsAgentState) -> dict[str, Any]:
        history = list(state.get("conversation_history") or [])
        prev_summary = str(state.get("compacted_summary") or "").strip()
        compaction_count = int(state.get("compaction_count") or 0)
        total_tokens = int(state.get("total_tokens") or 0)
        cache_all_hit = bool(state.get("cache_all_hit", True))

        # Append current user turn
        history.append({"role": "user", "content": state["question"]})

        # Append compact 1-line placeholder for spilled DuckDB sandbox tables
        for sr in state.get("sql_results") or []:
            if sr.get("spilled") and sr.get("table_ref"):
                placeholder = sr.get("placeholder") or (
                    f"[SandboxTable ref={sr['table_ref']} | rows={sr.get('total_row_count', 0)}]"
                )
                history.append(
                    {
                        "role": "tool",
                        "table_ref": sr["table_ref"],
                        "content": placeholder,
                    }
                )

        # Append assistant answer
        final_answer = str(state.get("final_answer") or "")
        if final_answer:
            history.append({"role": "assistant", "content": final_answer})

        # Replace any oversized historical tool outputs inside history with 1-line placeholders
        sanitized_history: list[dict[str, Any]] = []
        for turn in history:
            role = str(turn.get("role", "user")).lower()
            content = str(turn.get("content", ""))
            if role == "tool" and len(content) > 300:
                ref = turn.get("table_ref") or turn.get("ref") or "archived_output"
                sanitized_history.append(
                    {
                        "role": "tool",
                        "table_ref": ref,
                        "content": f"[Compacted Tool Output | ref={ref} | chars={len(content)}]",
                    }
                )
            else:
                sanitized_history.append(dict(turn))

        user_turn_count = sum(1 for t in sanitized_history if str(t.get("role", "")).lower() == "user")
        history_tokens = sum(estimate_tokens(str(t.get("content", ""))) for t in sanitized_history)

        new_summary = prev_summary
        final_history = sanitized_history

        if user_turn_count > services.max_recent_turns or history_tokens > services.compaction_token_threshold:
            older, recent = _split_history_by_user_turns(
                sanitized_history,
                max_recent_user_turns=services.max_recent_turns,
            )
            if not older and len(recent) > 2:
                older, recent = recent[:-2], recent[-2:]

            if older:
                older_lines = [
                    f"{str(t.get('role', 'user')).upper()}: {str(t.get('content', ''))}"
                    for t in older
                ]
                compact_prompt = (
                    f"Previous summary:\n{prev_summary or '(none)'}\n\n"
                    f"Older turns to merge:\n" + "\n".join(older_lines)
                )
                with services.observability.tool_span(
                    name="langgraph_node_compact_memory",
                    input={"older_turns": len(older), "recent_turns": len(recent)},
                ) as span:
                    resp = services.llm.generate(  # type: ignore[union-attr]
                        prompt=compact_prompt,
                        tier="fast",
                        system_instruction=_COMPACT_SYSTEM_PROMPT,
                        temperature=0.0,
                        trace_name="langgraph_compact_memory",
                    )
                    new_summary = resp.text.strip()
                    compaction_count += 1
                    total_tokens += resp.total_tokens
                    cache_all_hit = cache_all_hit and resp.cache_hit
                    if span is not None:
                        span.update(
                            output={"summary_chars": len(new_summary), "compaction_count": compaction_count},
                            metadata={"cache_hit": resp.cache_hit},
                        )
                final_history = recent

        return {
            "conversation_history": final_history,
            "compacted_summary": new_summary,
            "compaction_count": compaction_count,
            "total_tokens": total_tokens,
            "cache_all_hit": cache_all_hit,
        }

    return compact_memory_node
