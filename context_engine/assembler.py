"""4-Zone Prefix-Caching Context Assembler with 32K Token Budget (EDD v2.1 - M4).

Zone allocation (default 32,768 tokens):
1. Static Prefix (<= 15%): role rules, JA/EN norms, tool-routing & citation iron laws.
2. Semantic & Memory (<= 25%): MetricFlow definitions, certified schemas, optional memory.
3. Evidence & Sandbox (<= 35%): Qdrant cited chunks, Flink real-time snapshot,
   MetricFlow/SQL Top-10 summaries, DuckDB sandbox stats & Python outputs.
4. Conversation & Task (<= 25%): last 3 raw dialogue turns + compacted placeholders + question.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_NON_CJK_WORD_RE = re.compile(r"[A-Za-z0-9_.\-/]+")

_VOLATILE_KEYS = frozenset(
    {
        "cache_hit",
        "cache_all_hit",
        "embed_cache_hit",
        "rerank_cache_hit",
        "cloud_executed",
        "bytes_billed",
        "bytes_processed_estimate",
        "latency_ms",
        "elapsed_ms",
        "updated_at",
    }
)

STATIC_SYSTEM_PREFIX = """You are an enterprise bilingual (Japanese / English) AI Data Analytics Agent.

Core Rules:
1. Respond in Japanese when the user asks in Japanese; respond in English when asked in English.
2. Ground every numeric claim and policy statement strictly in the verified tool evidence provided below. Never fabricate figures, dates, SQL, or document quotes.
3. Always include explicit citations for every source used:
   - Batch metrics / SQL: cite the compiled SQL or metric names and date range.
   - Real-time Flink windows & alerts: cite the window timestamp (`window_start` / `window_end` or `reference_watermark_utc`), category, order count, return rate, and alert severity/status.
   - Documents (PDF/DOCX/PPTX/MD): cite `[doc_path | section_path | p.N]`.
   - Sandbox analysis: cite `table_ref`, key column statistics, or computed Python `result`.
4. Tool Routing Iron Laws:
   - Batch/historical KPIs -> `run_metric`.
   - Recent streaming windows / anomalies (last 15–60 min) -> `query_realtime_metrics`.
   - Business policies, sizing revisions, SLA tables, postmortems -> `search_context`.
   - Detailed certified table rows -> `run_safe_sql` (auto-spills > 20 rows to DuckDB sandbox).
   - Correlation, statistics, distributions, charts on spilled tables -> `run_python_sandbox`.
5. Keep conclusions concise, structured, and executive-ready, separating facts from causal hypotheses."""


def estimate_tokens(text: str) -> int:
    """Bilingual JA/EN conservative token estimator."""
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    words = len(_NON_CJK_WORD_RE.findall(text))
    punct = max(0, len(text) // 16)
    return max(1, cjk_count + int(words * 1.35) + punct)


def _strip_volatile(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_volatile(v) for k, v in obj.items() if k not in _VOLATILE_KEYS}
    if isinstance(obj, list):
        return [_strip_volatile(x) for x in obj]
    return obj


def _truncate_to_tokens(text: str, max_tokens: int) -> tuple[str, bool]:
    if max_tokens <= 0:
        return "", bool(text)
    if estimate_tokens(text) <= max_tokens:
        return text, False
    # Binary search largest safe prefix
    lo, hi = 0, len(text)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if estimate_tokens(text[:mid]) <= max(1, max_tokens - 12):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return text[:best].rstrip() + "\n...[truncated for budget]", True


@dataclass(frozen=True)
class ContextBudget:
    total_tokens: int = 32_768
    static_prefix_ratio: float = 0.15
    semantic_memory_ratio: float = 0.25
    evidence_sandbox_ratio: float = 0.35
    conversation_task_ratio: float = 0.25

    def zone_limits(self) -> dict[str, int]:
        return {
            "static_prefix": int(self.total_tokens * self.static_prefix_ratio),
            "semantic_and_memory": int(self.total_tokens * self.semantic_memory_ratio),
            "evidence_and_sandbox": int(self.total_tokens * self.evidence_sandbox_ratio),
            "conversation_and_task": int(self.total_tokens * self.conversation_task_ratio),
        }


@dataclass
class AssembledContext:
    system_prefix: str
    user_prompt: str
    zone_tokens: dict[str, int]
    zone_limits: dict[str, int]
    total_tokens: int
    max_tokens: int
    truncated_zones: list[str] = field(default_factory=list)
    compacted_turns: int = 0
    prefix_hash: str = ""

    def to_budget_report(self) -> dict[str, Any]:
        return {
            "zone_tokens": dict(self.zone_tokens),
            "zone_limits": dict(self.zone_limits),
            "total_tokens": self.total_tokens,
            "max_tokens": self.max_tokens,
            "truncated_zones": list(self.truncated_zones),
            "compacted_turns": self.compacted_turns,
            "prefix_hash": self.prefix_hash,
        }


class ContextAssembler:
    """Assembles deterministic, prefix-cache-friendly bilingual prompts within 32K budget."""

    def __init__(
        self,
        budget: Optional[ContextBudget] = None,
        max_recent_turns: int = 3,
        static_prefix: str = STATIC_SYSTEM_PREFIX,
    ) -> None:
        self.budget = budget or ContextBudget()
        self.max_recent_turns = max_recent_turns
        self.static_prefix = static_prefix.strip()

    def _format_semantic_and_memory(
        self,
        semantic_summary: str,
        certified_tables: Optional[list[dict[str, Any]]] = None,
        user_memory: Optional[list[str]] = None,
        verified_queries: Optional[list[str]] = None,
        lineage_results: Optional[list[dict[str, Any]]] = None,
    ) -> str:
        parts: list[str] = []
        if semantic_summary.strip():
            parts.append(semantic_summary.strip())
        if certified_tables:
            lines = ["Certified Tables (dynamic from dbt manifest):"]
            for t in sorted(certified_tables, key=lambda x: x.get("model_name", "")):
                cols = [c.get("name", "") for c in (t.get("columns") or [])[:12]]
                lines.append(f"- {t.get('relation_name', t.get('model_name'))}: {', '.join(cols)}")
            parts.append("\n".join(lines))
        if lineage_results:
            l_lines = ["Neo4j Ontology & Lineage Summary:"]
            for lr in lineage_results:
                if lr.get("resolved_node_id"):
                    l_lines.append(
                        f"- {lr['resolved_node_id']} ({lr.get('resolved_label')}) | "
                        f"up={len(lr.get('upstream_paths') or [])} down={len(lr.get('downstream_paths') or [])} "
                        f"ont={len(lr.get('ontology_paths') or [])} col={len(lr.get('column_lineage_paths') or [])}"
                    )
            if len(l_lines) > 1:
                parts.append("\n".join(l_lines))
        if verified_queries:
            parts.append("Verified Queries:\n" + "\n".join(f"- {q}" for q in verified_queries))
        if user_memory:
            parts.append("User Memory:\n" + "\n".join(f"- {m}" for m in user_memory))
        return "\n\n".join(parts)

    def _format_evidence(
        self,
        realtime_results: Optional[list[dict[str, Any]]] = None,
        metric_results: Optional[list[dict[str, Any]]] = None,
        sql_results: Optional[list[dict[str, Any]]] = None,
        sandbox_results: Optional[list[dict[str, Any]]] = None,
        rag_results: Optional[list[dict[str, Any]]] = None,
        lineage_results: Optional[list[dict[str, Any]]] = None,
        tool_errors: Optional[list[str]] = None,
        subagent_briefs: Optional[dict[str, str]] = None,
    ) -> str:
        sections: list[str] = []

        if subagent_briefs:
            b_lines = ["### Isolated Sub-Agent Briefs"]
            for sg_name in sorted(subagent_briefs.keys()):
                b_lines.append(f"- `{sg_name}`: {subagent_briefs[sg_name]}")
            sections.append("\n".join(b_lines))

        if realtime_results:
            cleaned = _strip_volatile(realtime_results)
            sections.append(
                "### Real-Time Flink Window & Anomaly Evidence\n"
                + json.dumps(cleaned, ensure_ascii=False, sort_keys=True)
            )

        if metric_results:
            cleaned_metrics = []
            for m in metric_results:
                mc = _strip_volatile(m)
                if isinstance(mc.get("rows"), list) and len(mc["rows"]) > 15:
                    mc["rows_truncated"] = len(mc["rows"]) - 15
                    mc["rows"] = mc["rows"][:15]
                cleaned_metrics.append(mc)
            sections.append(
                "### Batch Semantic Layer (MetricFlow) Evidence\n"
                + json.dumps(cleaned_metrics, ensure_ascii=False, sort_keys=True)
            )

        if sql_results:
            sections.append(
                "### Safe SQL & DuckDB Sandbox Summary\n"
                + json.dumps(_strip_volatile(sql_results), ensure_ascii=False, sort_keys=True)
            )

        if sandbox_results:
            sections.append(
                "### Python Sandbox Analysis Results\n"
                + json.dumps(_strip_volatile(sandbox_results), ensure_ascii=False, sort_keys=True)
            )

        if rag_results:
            doc_lines = ["### Retrieved Multi-Format Document Evidence"]
            for idx, r in enumerate(rag_results, start=1):
                for ch in r.get("chunks") or []:
                    cite = f"[{ch.get('doc_path')} | {ch.get('section_path')} | p.{ch.get('page_number')}]"
                    doc_lines.append(f"({idx}) {cite}\n{ch.get('text', '').strip()}")
            sections.append("\n\n".join(doc_lines))

        if lineage_results:
            sections.append(
                "### Neo4j CE Multi-Hop Lineage & Ontology Evidence\n"
                + json.dumps(_strip_volatile(lineage_results), ensure_ascii=False, sort_keys=True)
            )

        if tool_errors:
            sanitized = [re.sub(r"Job ID:\s*[A-Za-z0-9_-]+", "Job ID: <redacted>", str(e)) for e in tool_errors]
            sections.append("### Tool Execution Warnings\n" + "\n".join(f"- {e}" for e in sanitized))

        return "\n\n".join(sections) if sections else "No external tool evidence was required."

    def _format_conversation_and_task(
        self,
        question: str,
        lang: str,
        conversation_history: Optional[list[dict[str, Any]]] = None,
        compacted_summary: Optional[str] = None,
    ) -> tuple[str, int]:
        history = list(conversation_history or [])
        compacted_count = 0
        lines: list[str] = []

        if compacted_summary and compacted_summary.strip():
            lines.append("[Compacted Session Summary]")
            lines.append(compacted_summary.strip())

        if len(history) > self.max_recent_turns:
            older = history[: -self.max_recent_turns]
            recent = history[-self.max_recent_turns :]
            compacted_count = len(older)
            lines.append(f"[Compacted {compacted_count} earlier turn(s)]")
            for idx, turn in enumerate(older, start=1):
                role = turn.get("role", "user")
                ref = turn.get("table_ref") or turn.get("ref")
                preview = str(turn.get("content", "")).replace("\n", " ")[:60]
                if ref:
                    lines.append(f"- Turn #{idx} ({role}): ref={ref} | {preview}")
                else:
                    lines.append(f"- Turn #{idx} ({role}): {preview}...")
        else:
            recent = history

        if recent:
            lines.append("Recent Conversation:")
            for turn in recent:
                role = turn.get("role", "user")
                content = str(turn.get("content", ""))
                if role == "tool" and len(content) > 300:
                    ref = turn.get("table_ref") or "archived_output"
                    content = f"[Compacted Tool Output | ref={ref} | chars={len(content)}]"
                    compacted_count += 1
                lines.append(f"{role.upper()}: {content}")

        lang_directive = "Japanese (日本語)" if lang == "ja" else "English"
        lines.append(f"Current Question ({lang_directive}): {question.strip()}")
        return "\n".join(lines), compacted_count

    def assemble(
        self,
        question: str,
        lang: str = "en",
        semantic_summary: str = "",
        certified_tables: Optional[list[dict[str, Any]]] = None,
        realtime_results: Optional[list[dict[str, Any]]] = None,
        metric_results: Optional[list[dict[str, Any]]] = None,
        sql_results: Optional[list[dict[str, Any]]] = None,
        sandbox_results: Optional[list[dict[str, Any]]] = None,
        rag_results: Optional[list[dict[str, Any]]] = None,
        lineage_results: Optional[list[dict[str, Any]]] = None,
        tool_errors: Optional[list[str]] = None,
        subagent_briefs: Optional[dict[str, str]] = None,
        conversation_history: Optional[list[dict[str, Any]]] = None,
        compacted_summary: Optional[str] = None,
        user_memory: Optional[list[str]] = None,
        verified_queries: Optional[list[str]] = None,
    ) -> AssembledContext:
        limits = self.budget.zone_limits()
        truncated: list[str] = []

        z1, t1 = _truncate_to_tokens(self.static_prefix, limits["static_prefix"])
        if t1:
            truncated.append("static_prefix")

        z2_raw = self._format_semantic_and_memory(
            semantic_summary=semantic_summary,
            certified_tables=certified_tables,
            user_memory=user_memory,
            verified_queries=verified_queries,
            lineage_results=lineage_results,
        )
        z2, t2 = _truncate_to_tokens(z2_raw, limits["semantic_and_memory"])
        if t2:
            truncated.append("semantic_and_memory")

        z3_raw = self._format_evidence(
            realtime_results=realtime_results,
            metric_results=metric_results,
            sql_results=sql_results,
            sandbox_results=sandbox_results,
            rag_results=rag_results,
            lineage_results=lineage_results,
            tool_errors=tool_errors,
            subagent_briefs=subagent_briefs,
        )
        z3, t3 = _truncate_to_tokens(z3_raw, limits["evidence_and_sandbox"])
        if t3:
            truncated.append("evidence_and_sandbox")

        z4_raw, compacted_turns = self._format_conversation_and_task(
            question=question,
            lang=lang,
            conversation_history=conversation_history,
            compacted_summary=compacted_summary,
        )
        z4, t4 = _truncate_to_tokens(z4_raw, limits["conversation_and_task"])
        if t4:
            truncated.append("conversation_and_task")

        zone_tokens = {
            "static_prefix": estimate_tokens(z1),
            "semantic_and_memory": estimate_tokens(z2),
            "evidence_and_sandbox": estimate_tokens(z3),
            "conversation_and_task": estimate_tokens(z4),
        }
        user_prompt = (
            f"## Zone 2: Semantic Layer & Memory\n{z2}\n\n"
            f"## Zone 3: Verified Evidence & Sandbox\n{z3}\n\n"
            f"## Zone 4: Conversation & Task\n{z4}"
        )
        total_tokens = sum(zone_tokens.values())
        prefix_hash = hashlib.sha256(z1.encode("utf-8")).hexdigest()[:16]

        return AssembledContext(
            system_prefix=z1,
            user_prompt=user_prompt,
            zone_tokens=zone_tokens,
            zone_limits=limits,
            total_tokens=total_tokens,
            max_tokens=self.budget.total_tokens,
            truncated_zones=truncated,
            compacted_turns=compacted_turns,
            prefix_hash=prefix_hash,
        )
