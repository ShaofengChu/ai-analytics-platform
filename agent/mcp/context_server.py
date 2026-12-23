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
from agent.memory import MemoryService
from agent.realtime import RealtimeMetricsService
from agent.sandbox import SPILL_ROW_THRESHOLD, DuckDBSandbox
from agent.semantic import MetricFlowService
from context_engine.graph_neo4j import Neo4jLineageGraph
from context_engine.retrieval.qdrant_hybrid import QdrantHybridRetriever
from context_engine.retrieval.router import RetrievalRouter

load_dotenv()

mcp = FastMCP("context-mcp")

_cache: Optional[PostgresExecutionCache] = None
_catalog: Optional[CertifiedCatalog] = None
_executor: Optional[SafeBigQueryExecutor] = None
_mf_service: Optional[MetricFlowService] = None
_rt_service: Optional[RealtimeMetricsService] = None
_retriever: Optional[QdrantHybridRetriever] = None
_retrieval_router: Optional[RetrievalRouter] = None
_sandbox: Optional[DuckDBSandbox] = None
_memory: Optional[MemoryService] = None
_lineage_graph: Optional[Neo4jLineageGraph] = None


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


def _get_retrieval_router() -> RetrievalRouter:
    global _retrieval_router
    if _retrieval_router is None:
        _retrieval_router = RetrievalRouter(hybrid_retriever=_get_retriever())
    return _retrieval_router


def _get_sandbox() -> DuckDBSandbox:
    global _sandbox
    if _sandbox is None:
        _sandbox = DuckDBSandbox()
    return _sandbox


def _get_memory() -> MemoryService:
    global _memory
    if _memory is None:
        _memory = MemoryService(catalog=_get_catalog())
    return _memory


def _get_lineage_graph() -> Neo4jLineageGraph:
    global _lineage_graph
    if _lineage_graph is None:
        _lineage_graph = Neo4jLineageGraph(cache=_get_cache())
    return _lineage_graph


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
def run_safe_sql(
    sql: str,
    role: str = "analyst",
    spill_threshold: int = SPILL_ROW_THRESHOLD,
) -> dict[str, Any]:
    """Execute read-only SQL with AST/RBAC/500MB guards; auto-spill > 20 rows into DuckDB sandbox."""
    result = _get_executor().execute_sql(sql=sql, role=role)
    spill = _get_sandbox().spill_if_large(
        rows=result.rows,
        columns=result.columns,
        sql=result.sql,
        threshold=spill_threshold,
    )
    payload = result.to_dict()
    payload.update(
        {
            "rows": spill.preview_rows,
            "row_count": len(spill.preview_rows),
            "total_row_count": spill.total_row_count,
            "spilled": spill.spilled,
            "table_ref": spill.table_ref,
            "column_stats": spill.column_stats,
            "placeholder": spill.placeholder,
        }
    )
    return payload


@mcp.tool()
def run_python_sandbox(table_ref: str, code: str) -> dict[str, Any]:
    """Run AST-validated Python analysis code against a spilled DuckDB sandbox table."""
    res = _get_sandbox().run_python_sandbox(table_ref=table_ref, code=code)
    return res.to_dict()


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
    strategy: str = "auto",
    role: str = "analyst",
    lang_filter: Optional[str] = None,
    doc_type_filter: Optional[str] = None,
    top_k: int = 5,
    use_rerank: bool = True,
) -> dict[str, Any]:
    """Search multi-format JA/EN documents via `hybrid`, `tree_index`, `llm_wiki`, or `auto` (empirical winner)."""
    result = _get_retrieval_router().search(
        query=query,
        role=role,
        strategy=strategy,
        top_k=top_k,
        lang_filter=lang_filter,
        doc_type_filter=doc_type_filter,
        use_rerank=use_rerank,
    )
    return result.to_dict()


@mcp.tool()
def recall_verified_queries(
    question: str,
    role: str = "analyst",
    top_k: int = 3,
) -> dict[str, Any]:
    """Recall RBAC-validated verified golden queries from Postgres + Qdrant."""
    res = _get_memory().recall_verified_queries(question=question, role=role, top_k=top_k)
    return res.to_dict()


@mcp.tool()
def save_user_memory(
    user_id: str,
    memory_type: str,
    content: str,
) -> dict[str, Any]:
    """Persist a user preference or confirmed metric definition in PostgreSQL user_memory."""
    rec = _get_memory().save_user_memory(user_id=user_id, memory_type=memory_type, content=content)
    return rec.to_dict()


@mcp.tool()
def get_user_memory(
    user_id: str,
    memory_type: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve persisted user memory entries from PostgreSQL."""
    recs = _get_memory().get_user_memories(user_id=user_id, memory_type=memory_type)
    return [r.to_dict() for r in recs]


@mcp.tool()
def query_lineage_graph(
    entity: str,
    hops: int = 4,
    direction: str = "both",
    include_columns: bool = False,
    role: str = "analyst",
) -> dict[str, Any]:
    """Query Neo4j CE multi-hop business ontology, dbt/column lineage, and Kafka/Flink streaming paths."""
    res = _get_lineage_graph().query_lineage_graph(
        entity=entity,
        hops=hops,
        direction=direction,
        include_columns=include_columns,
        role=role,
    )
    return res.to_dict()


if __name__ == "__main__":
    mcp.run()
