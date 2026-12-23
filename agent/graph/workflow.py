"""LangGraph StateGraph Workflow with PostgreSQL `PostgresSaver` Checkpointer (EDD v2.1 - M4)."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from typing import Any, Optional

from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, StateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from agent.graph.nodes import (
    AgentServices,
    make_compact_memory_node,
    make_context_assembler_node,
    make_memory_loader_node,
    make_router_node,
    make_synthesis_node,
    make_tool_execution_node,
)
from agent.graph.state import AnalyticsAgentState

load_dotenv()


def _build_postgres_uri() -> str:
    host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    if host == "localhost":
        host = "127.0.0.1"
    port = os.getenv("POSTGRES_PORT", "5432")
    user = os.getenv("POSTGRES_USER", "ai_analytics")
    password = os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev")
    dbname = os.getenv("POSTGRES_DB", "ai_analytics")
    return f"postgresql://{user}:{password}@{host}:{port}/{dbname}"


def _route_after_router(state: AnalyticsAgentState) -> str:
    if state.get("tool_plan"):
        return "tool_execution"
    return "context_assembler"


class AnalyticsWorkflow:
    """Production LangGraph analytics agent workflow persisted via PostgresSaver."""

    def __init__(
        self,
        services: Optional[AgentServices] = None,
        postgres_uri: Optional[str] = None,
        setup_checkpointer: bool = True,
    ) -> None:
        self.services = services or AgentServices()
        self.postgres_uri = postgres_uri or _build_postgres_uri()
        self._pool = ConnectionPool(
            conninfo=self.postgres_uri,
            min_size=1,
            max_size=5,
            kwargs={"autocommit": True, "row_factory": dict_row},
        )
        self.checkpointer = PostgresSaver(self._pool)
        if setup_checkpointer:
            self.checkpointer.setup()

        builder = StateGraph(AnalyticsAgentState)
        builder.add_node("memory_loader", make_memory_loader_node(self.services))
        builder.add_node("router", make_router_node(self.services))
        builder.add_node("tool_execution", make_tool_execution_node(self.services))
        builder.add_node("context_assembler", make_context_assembler_node(self.services))
        builder.add_node("synthesis", make_synthesis_node(self.services))
        builder.add_node("compact_memory", make_compact_memory_node(self.services))

        builder.set_entry_point("memory_loader")
        builder.add_edge("memory_loader", "router")
        builder.add_conditional_edges(
            "router",
            _route_after_router,
            {
                "tool_execution": "tool_execution",
                "context_assembler": "context_assembler",
            },
        )
        builder.add_edge("tool_execution", "context_assembler")
        builder.add_edge("context_assembler", "synthesis")
        builder.add_edge("synthesis", "compact_memory")
        builder.add_edge("compact_memory", END)

        self.graph = builder.compile(checkpointer=self.checkpointer)

    def get_thread_state(self, thread_id: str) -> dict[str, Any]:
        """Read persisted LangGraph state for a thread directly from PostgresSaver."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        return dict(snapshot.values) if snapshot and snapshot.values else {}

    def invoke(
        self,
        question: str,
        role: str = "analyst",
        user_id: Optional[str] = None,
        lang: Optional[str] = None,
        thread_id: Optional[str] = None,
        conversation_history: Optional[list[dict[str, Any]]] = None,
        user_memory: Optional[list[str]] = None,
        verified_queries: Optional[list[str]] = None,
        enable_memory: bool = True,
        enable_verified_few_shot: bool = True,
        enable_lineage_graph: bool = True,
        retrieval_strategy: Optional[str] = None,
        trace_name: str = "langgraph_analytics_agent",
        stage_tag: str = "M5",
    ) -> dict[str, Any]:
        resolved_thread = thread_id or f"thread_{uuid.uuid4().hex[:12]}"
        resolved_user_id = (user_id or f"agent-{role}").strip()
        config = {"configurable": {"thread_id": resolved_thread}}

        # Hydrate persisted multi-turn state from PostgresSaver when continuing a thread
        prior_values: dict[str, Any] = {}
        try:
            snap = self.graph.get_state(config)
            if snap and snap.values:
                prior_values = dict(snap.values)
        except Exception:
            prior_values = {}

        effective_history = (
            list(conversation_history)
            if conversation_history is not None
            else list(prior_values.get("conversation_history") or [])
        )
        effective_summary = str(prior_values.get("compacted_summary") or "")
        effective_compaction_count = int(prior_values.get("compaction_count") or 0)
        effective_last_ref = prior_values.get("last_table_ref")

        initial_state: AnalyticsAgentState = {
            "question": question,
            "role": role,
            "user_id": resolved_user_id,
            "lang": lang or "",
            "thread_id": resolved_thread,
            "enable_memory": bool(enable_memory),
            "enable_verified_few_shot": bool(enable_verified_few_shot),
            "enable_lineage_graph": bool(enable_lineage_graph),
            "retrieval_strategy": retrieval_strategy,
            "conversation_history": effective_history,
            "compacted_summary": effective_summary,
            "compaction_count": effective_compaction_count,
            "user_memory": list(user_memory or []),
            "verified_queries": list(verified_queries or []),
            "recalled_user_memories": [],
            "recalled_verified_queries": [],
            "verified_fast_path_hit": False,
            "tool_calls_executed": [],
            "metric_results": [],
            "realtime_results": [],
            "rag_results": [],
            "sql_results": [],
            "sandbox_results": [],
            "lineage_results": [],
            "last_table_ref": effective_last_ref,
            "tool_errors": [],
            "sql_attempts": 0,
            "sql_repair_count": 0,
            "sql_first_pass_success": None,
            "citations": [],
            "total_tokens": 0,
            "cache_all_hit": True,
            "bq_bytes_billed": 0,
        }

        with self.services.observability.trace_span(
            name=trace_name,
            input={"question": question, "role": role, "user_id": resolved_user_id, "thread_id": resolved_thread},
            metadata={"stage": stage_tag, "thread_id": resolved_thread},
            user_id=resolved_user_id,
            tags=[stage_tag, "langgraph", role],
        ) as root_span:
            trace_id = self.services.observability.get_current_trace_id()
            initial_state["langfuse_trace_id"] = trace_id
            final_state = self.graph.invoke(initial_state, config=config)
            final_state["langfuse_trace_id"] = trace_id
            if root_span is not None:
                root_span.update(
                    output={
                        "intent": final_state.get("intent"),
                        "tool_calls_executed": final_state.get("tool_calls_executed"),
                        "verified_fast_path_hit": final_state.get("verified_fast_path_hit"),
                        "answer_preview": str(final_state.get("final_answer", ""))[:500],
                    },
                    metadata={
                        "cache_all_hit": final_state.get("cache_all_hit"),
                        "total_tokens": final_state.get("total_tokens"),
                        "bq_bytes_billed": final_state.get("bq_bytes_billed"),
                        "compaction_count": final_state.get("compaction_count"),
                        "sql_first_pass_success": final_state.get("sql_first_pass_success"),
                    },
                )
        return dict(final_state)

    def close(self) -> None:
        self._pool.close()

    def __enter__(self) -> "AnalyticsWorkflow":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LangGraph AI Data Analytics Agent (M4).")
    parser.add_argument("--question", required=True, help="User question in JA or EN.")
    parser.add_argument("--role", default="analyst", help="ACL role (analyst/ops/exec).")
    parser.add_argument("--thread-id", default=None, help="Optional PostgresSaver thread_id.")
    args = parser.parse_args()

    with AnalyticsWorkflow() as wf:
        res = wf.invoke(question=args.question, role=args.role, thread_id=args.thread_id)
        wf.services.observability.flush()

    print(
        json.dumps(
            {
                "thread_id": res.get("thread_id"),
                "intent": res.get("intent"),
                "tool_calls_executed": res.get("tool_calls_executed"),
                "tool_errors": res.get("tool_errors"),
                "context_budget_report": res.get("context_budget_report"),
                "total_tokens": res.get("total_tokens"),
                "cache_all_hit": res.get("cache_all_hit"),
                "bq_bytes_billed": res.get("bq_bytes_billed"),
                "langfuse_trace_id": res.get("langfuse_trace_id"),
                "citations_count": len(res.get("citations") or []),
                "final_answer": res.get("final_answer"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
