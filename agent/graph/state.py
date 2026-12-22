"""LangGraph State Schema for the AI Data Analytics Agent (EDD v2.1 - M4)."""

from __future__ import annotations

from typing import Any, Optional, TypedDict


class AnalyticsAgentState(TypedDict, total=False):
    """Shared state across Router -> Tool Execution -> Context Assembler -> Synthesis."""

    # Inputs
    question: str
    role: str
    lang: str
    thread_id: str
    conversation_history: list[dict[str, Any]]
    user_memory: list[str]
    verified_queries: list[str]

    # Router outputs
    intent: str
    router_rationale: str
    tool_plan: list[dict[str, Any]]

    # Tool execution outputs
    tool_calls_executed: list[str]
    metric_results: list[dict[str, Any]]
    realtime_results: list[dict[str, Any]]
    rag_results: list[dict[str, Any]]
    sql_results: list[dict[str, Any]]
    sandbox_results: list[dict[str, Any]]
    last_table_ref: Optional[str]
    tool_errors: list[str]

    # Context assembler outputs
    assembled_system_prefix: str
    assembled_user_prompt: str
    context_budget_report: dict[str, Any]

    # Synthesis & audit outputs
    final_answer: str
    citations: list[dict[str, Any]]
    total_tokens: int
    cache_all_hit: bool
    bq_bytes_billed: int
    langfuse_trace_id: Optional[str]
