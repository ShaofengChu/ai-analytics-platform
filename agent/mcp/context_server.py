"""Self-built FastMCP Server (`context-mcp`) - M2 Tool Surface (EDD v2.1).

Exposes:
- `list_certified_assets(role)`
- `run_metric(metrics, group_by, where, start_time, end_time, order_by, limit, role)`
- `run_safe_sql(sql, role)`
- `query_realtime_metrics(category, lookback_minutes, include_alerts, severity, status)`
"""

from __future__ import annotations

from typing import Any, Optional

from dotenv import load_dotenv
from fastmcp import FastMCP

from agent.cache import PostgresExecutionCache
from agent.guards import CertifiedCatalog, SafeBigQueryExecutor
from agent.realtime import RealtimeMetricsService
from agent.semantic import MetricFlowService
from context_engine.retrieval.qdrant_hybrid import QdrantHybridRetriever

load_dotenv()

mcp = FastMCP("context-mcp")

_cache: Optional[PostgresExecutionCache] = None
_catalog: Optional[CertifiedCatalog] = None
_executor: Optional[SafeBigQueryExecutor] = None
_mf_service: Optional[MetricFlowService] = None
_rt_service: Optional[RealtimeMetricsService] = None
_retriever: Optional[QdrantHybridRetriever] = None


def _get_cache() -> PostgresExecutionCache:
    global _cache
    if _cache is None:
        _cache = PostgresExecutionCache()
    return _cache


def _get_catalog() -> CertifiedCatalog:
    global _catalog
    if _catalog is None:
        _catalog = CertifiedCatalog.from_dbt_artifacts()
    return _catalog


def _get_executor() -> SafeBigQueryExecutor:
    global _executor
    if _executor is None:
        _executor = SafeBigQueryExecutor(catalog=_get_catalog(), cache=_get_cache())
    return _executor


def _get_mf_service() -> MetricFlowService:
    global _mf_service
    if _mf_service is None:
        _mf_service = MetricFlowService(
            catalog=_get_catalog(),
            cache=_get_cache(),
            executor=_get_executor(),
        )
    return _mf_service


def _get_rt_service() -> RealtimeMetricsService:
    global _rt_service
    if _rt_service is None:
        _rt_service = RealtimeMetricsService(cache=_get_cache())
    return _rt_service


def _get_retriever() -> QdrantHybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = QdrantHybridRetriever()
    return _retriever


@mcp.tool()
def list_certified_assets(role: str = "analyst") -> dict[str, Any]:
    """List dbt-certified tables and MetricFlow metrics accessible to the given role."""
    catalog = _get_catalog()
    mf = _get_mf_service()
    return {
        "role": role,
        "certified_tables": catalog.list_certified_assets(role=role),
        "core_metrics": mf.list_metrics(core_only=True),
    }


@mcp.tool()
def run_metric(
    metrics: list[str],
    group_by: Optional[list[str]] = None,
    where: Optional[list[str]] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    order_by: Optional[list[str]] = None,
    limit: Optional[int] = None,
    role: str = "analyst",
) -> dict[str, Any]:
    """Compile and execute certified business metrics through local MetricFlow with 500MB guardrails."""
    result = _get_mf_service().run_metric(
        metrics=metrics,
        group_by=group_by,
        where=where,
        start_time=start_time,
        end_time=end_time,
        order_by=order_by,
        limit=limit,
        role=role,
    )
    return result.to_dict()


@mcp.tool()
def run_safe_sql(sql: str, role: str = "analyst") -> dict[str, Any]:
    """Execute read-only SQL validated by SQLGlot AST, certified allowlist, RBAC, and dry_run < 500MB."""
    result = _get_executor().execute_sql(sql=sql, role=role)
    return result.to_dict()


@mcp.tool()
def query_realtime_metrics(
    category: Optional[str] = None,
    lookback_minutes: int = 15,
    include_alerts: bool = True,
    severity: Optional[str] = None,
    status: str = "OPEN",
) -> dict[str, Any]:
    """Query Flink 5m/15m sliding-window real-time metrics and anomaly alerts from PostgreSQL."""
    result = _get_rt_service().query_realtime_metrics(
        category=category,
        lookback_minutes=lookback_minutes,
        include_alerts=include_alerts,
        severity=severity,
        status=status,
    )
    return result.to_dict()


@mcp.tool()
def search_context(
    query: str,
    strategy: str = "hybrid",
    role: str = "analyst",
    lang_filter: Optional[str] = None,
    doc_type_filter: Optional[str] = None,
    top_k: int = 5,
    use_rerank: bool = True,
) -> dict[str, Any]:
    """Search multi-format JA/EN business documents in Qdrant with Dense+Sparse RRF and ACL pre-filter."""
    if strategy != "hybrid":
        raise ValueError(f"Unsupported strategy '{strategy}' in M3 (supported: 'hybrid').")
    result = _get_retriever().search(
        query=query,
        role=role,
        top_k=top_k,
        lang_filter=lang_filter,
        doc_type_filter=doc_type_filter,
        use_rerank=use_rerank,
    )
    return result.to_dict()


if __name__ == "__main__":
    mcp.run()
