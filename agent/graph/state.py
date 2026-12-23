"""LangGraph State Schema for the AI Data Analytics Agent (EDD v2.1 - M4)."""

from __future__ import annotations

from typing import Any, Optional, TypedDict


class AnalyticsAgentState(TypedDict, total=False):
    """Shared state across Router -> Tool Execution -> Context Assembler -> Synthesis."""

    # Inputs
    question: str
    role: str
    user_id: str
    lang: str
    thread_id: str
    enable_memory: bool
    enable_verified_few_shot: bool
    enable_lineage_graph: bool
    retrieval_strategy: Optional[str]
    conversation_history: list[dict[str, Any]]
    compacted_summary: str
    compaction_count: int
    user_memory: list[str]
    verified_queries: list[str]
    recalled_user_memories: list[dict[str, Any]]
    recalled_verified_queries: list[dict[str, Any]]

    # Router outputs
    intent: str
    router_rationale: str
    tool_plan: list[dict[str, Any]]
    verified_fast_path_hit: bool

    # Tool execution outputs
    tool_calls_executed: list[str]
    metric_results: list[dict[str, Any]]
    realtime_results: list[dict[str, Any]]
    rag_results: list[dict[str, Any]]
    sql_results: list[dict[str, Any]]
    sandbox_results: list[dict[str, Any]]
    lineage_results: list[dict[str, Any]]
    last_table_ref: Optional[str]
    tool_errors: list[str]
    sql_attempts: int
    sql_repair_count: int
    sql_first_pass_success: Optional[bool]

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
