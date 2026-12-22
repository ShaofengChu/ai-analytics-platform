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
    make_context_assembler_node,
    make_router_node,
    make_synthesis_node,
    make_tool_execution_node,
)
from agent.graph.state import AnalyticsAgentState

load_dotenv()


def _build_postgres_uri() -> str:
    host = os.getenv("POSTGRES_HOST", "localhost")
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
        builder.add_node("router", make_router_node(self.services))
        builder.add_node("tool_execution", make_tool_execution_node(self.services))
        builder.add_node("context_assembler", make_context_assembler_node(self.services))
        builder.add_node("synthesis", make_synthesis_node(self.services))

        builder.set_entry_point("router")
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
        builder.add_edge("synthesis", END)

        self.graph = builder.compile(checkpointer=self.checkpointer)

    def invoke(
        self,
        question: str,
        role: str = "analyst",
        lang: Optional[str] = None,
        thread_id: Optional[str] = None,
        conversation_history: Optional[list[dict[str, Any]]] = None,
        user_memory: Optional[list[str]] = None,
        verified_queries: Optional[list[str]] = None,
        trace_name: str = "langgraph_analytics_agent",
    ) -> dict[str, Any]:
        resolved_thread = thread_id or f"thread_{uuid.uuid4().hex[:12]}"
        initial_state: AnalyticsAgentState = {
            "question": question,
            "role": role,
            "lang": lang or "",
            "thread_id": resolved_thread,
            "conversation_history": list(conversation_history or []),
            "user_memory": list(user_memory or []),
            "verified_queries": list(verified_queries or []),
            "tool_calls_executed": [],
            "metric_results": [],
            "realtime_results": [],
            "rag_results": [],
            "sql_results": [],
            "sandbox_results": [],
            "tool_errors": [],
            "citations": [],
            "total_tokens": 0,
            "cache_all_hit": True,
            "bq_bytes_billed": 0,
        }
        config = {"configurable": {"thread_id": resolved_thread}}

        with self.services.observability.trace_span(
            name=trace_name,
            input={"question": question, "role": role, "thread_id": resolved_thread},
            metadata={"stage": "M4", "thread_id": resolved_thread},
            user_id=f"agent-{role}",
            tags=["M4", "langgraph", role],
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
                        "answer_preview": str(final_state.get("final_answer", ""))[:500],
                    },
                    metadata={
                        "cache_all_hit": final_state.get("cache_all_hit"),
                        "total_tokens": final_state.get("total_tokens"),
                        "bq_bytes_billed": final_state.get("bq_bytes_billed"),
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
