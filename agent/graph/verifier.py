"""Deterministic Verifier Node & High-Risk Approval Interrupt Gate (EDD v2.1 - M8).

Performs zero-extra-quota checks on every LangGraph execution before finishing:
1. Magnitude & sanity checks on metrics, real-time windows, SQL results, and answer claims.
2. Evidence chain verification (SQL, watermark, PDF page/section, Cypher, sandbox refs).
3. Deterministic confidence scoring & rating (`HIGH` | `MEDIUM` | `LOW`).
4. High-risk operation detection triggering a real LangGraph `interrupt()` persisted
   in `PostgresSaver` for human-in-the-loop Approve / Reject review.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from langgraph.types import interrupt

from agent.graph.nodes import AgentServices
from agent.graph.state import AnalyticsAgentState

logger = logging.getLogger(__name__)

HIGH_RISK_BYTES_WARNING_THRESHOLD = 104_857_600  # 100 MB (below 500 MB hard cap)

_CONFIDENTIAL_DOCS = frozenset(
    {
        "en/exec_board_compensation_and_ma_2026.pdf",
        "ja/exec_fy2026_margin_strategy_confidential.docx",
    }
)

_HIGH_RISK_QUESTION_RE = re.compile(
    r"(?:mark\s+alert\s+(?:as\s+)?resolved|resolve\s+(?:the\s+)?alert|close\s+(?:the\s+)?alert|"
    r"delete\s+record|export\s+confidential|アラートを解決済|アラートをクローズ|機密.*エクスポート|レコードを削除)",
    re.IGNORECASE,
)

_RATE_PCT_CLAIM_RE = re.compile(
    r"(?:return[_\s]?rate|cancellation[_\s]?rate|返品率|キャンセル率)[^.\n。]{0,24}?(-?\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)


@dataclass
class VerificationReport:
    passed: bool
    confidence_level: str  # "HIGH" | "MEDIUM" | "LOW"
    confidence_score: float
    magnitude_checks: list[dict[str, Any]] = field(default_factory=list)
    evidence_checks: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)
    requires_approval: bool = False
    approval_status: str = "not_required"  # "not_required" | "pending" | "approved" | "rejected"
    approval_reason: Optional[str] = None
    approval_reviewer: Optional[str] = None
    approval_comment: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "confidence_level": self.confidence_level,
            "confidence_score": round(float(self.confidence_score), 4),
            "magnitude_checks": list(self.magnitude_checks),
            "evidence_checks": list(self.evidence_checks),
            "warnings": list(self.warnings),
            "failed_checks": list(self.failed_checks),
            "requires_approval": self.requires_approval,
            "approval_status": self.approval_status,
            "approval_reason": self.approval_reason,
            "approval_reviewer": self.approval_reviewer,
            "approval_comment": self.approval_comment,
        }


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return None if (f != f) else f
    except Exception:
        return None


def _check_row_magnitudes(
    row: dict[str, Any],
    source_label: str,
    checks: list[dict[str, Any]],
    failed: list[str],
) -> None:
    lower_row = {str(k).lower(): v for k, v in row.items()}
    for rate_col in ("return_rate", "cancellation_rate"):
        if rate_col in lower_row:
            val = _safe_float(lower_row[rate_col])
            if val is not None:
                ok = 0.0 <= val <= 1.0
                checks.append({"check": f"{source_label}.{rate_col}_bounds", "value": val, "passed": ok})
                if not ok:
                    failed.append(f"{source_label}.{rate_col}={val} outside [0.0, 1.0]")

    for non_neg_col in ("gmv", "gmv_usd", "net_revenue", "net_revenue_usd", "return_amount", "return_amount_usd", "order_count"):
        if non_neg_col in lower_row:
            val = _safe_float(lower_row[non_neg_col])
            if val is not None:
                ok = val >= 0.0
                checks.append({"check": f"{source_label}.{non_neg_col}_non_negative", "value": val, "passed": ok})
                if not ok:
                    failed.append(f"{source_label}.{non_neg_col}={val} is negative")

    gmv = _safe_float(lower_row.get("gmv") if "gmv" in lower_row else lower_row.get("gmv_usd"))
    net_rev = _safe_float(
        lower_row.get("net_revenue") if "net_revenue" in lower_row else lower_row.get("net_revenue_usd")
    )
    gm = _safe_float(
        lower_row.get("gross_margin") if "gross_margin" in lower_row else lower_row.get("gross_margin_usd")
    )
    if gmv is not None and net_rev is not None:
        ok = net_rev <= (gmv * 1.01 + 1e-6)
        checks.append({"check": f"{source_label}.net_revenue_lte_gmv", "net_revenue": net_rev, "gmv": gmv, "passed": ok})
        if not ok:
            failed.append(f"{source_label}: net_revenue ({net_rev}) > gmv ({gmv})")
    if net_rev is not None and gm is not None:
        ok = gm <= (net_rev * 1.01 + 1e-6)
        checks.append(
            {"check": f"{source_label}.gross_margin_lte_net_revenue", "gross_margin": gm, "net_revenue": net_rev, "passed": ok}
        )
        if not ok:
            failed.append(f"{source_label}: gross_margin ({gm}) > net_revenue ({net_rev})")


def verify_agent_output(
    state: AnalyticsAgentState,
    services: Optional[AgentServices] = None,  # kept for signature extensibility
) -> VerificationReport:
    """Deterministically verify magnitude, evidence citations, confidence, and approval triggers."""
    del services
    magnitude_checks: list[dict[str, Any]] = []
    evidence_checks: list[dict[str, Any]] = []
    warnings: list[str] = []
    failed_checks: list[str] = []

    executed = list(state.get("tool_calls_executed") or [])
    citations = list(state.get("citations") or [])
    tool_errors = list(state.get("tool_errors") or [])
    final_answer = str(state.get("final_answer") or "").strip()

    # 1. Magnitude & sanity checks on structured tool outputs
    for idx, mr in enumerate(state.get("metric_results") or []):
        for r_idx, row in enumerate((mr.get("rows") or [])[:50]):
            _check_row_magnitudes(row, f"metric[{idx}].row[{r_idx}]", magnitude_checks, failed_checks)

    for idx, rt in enumerate(state.get("realtime_results") or []):
        for r_idx, row in enumerate((rt.get("window_metrics") or [])[:50]):
            _check_row_magnitudes(row, f"realtime[{idx}].row[{r_idx}]", magnitude_checks, failed_checks)

    for idx, sr in enumerate(state.get("sql_results") or []):
        for r_idx, row in enumerate((sr.get("rows") or [])[:20]):
            _check_row_magnitudes(row, f"sql[{idx}].row[{r_idx}]", magnitude_checks, failed_checks)

    # Answer percentage claim sanity
    for match in _RATE_PCT_CLAIM_RE.finditer(final_answer):
        pct = _safe_float(match.group(1))
        if pct is not None:
            ok = 0.0 <= pct <= 100.0
            magnitude_checks.append({"check": "answer_rate_pct_bounds", "value_pct": pct, "passed": ok})
            if not ok:
                failed_checks.append(f"answer claims invalid rate percentage: {pct}%")

    # 2. Evidence chain checks
    score = 1.0
    if not final_answer:
        evidence_checks.append({"check": "non_empty_final_answer", "passed": False})
        failed_checks.append("final_answer is empty")
        score -= 0.25
    else:
        evidence_checks.append({"check": "non_empty_final_answer", "passed": True})

    if tool_errors:
        score -= 0.25 * len(tool_errors)
        warnings.append(f"{len(tool_errors)} tool execution error(s) observed")

    missing_evidence_count = 0
    if "run_metric" in executed or "run_safe_sql" in executed:
        has_sql_cite = any(c.get("type") in ("metricflow_sql", "safe_sql") and c.get("sql") for c in citations)
        evidence_checks.append({"check": "sql_citation_present", "passed": has_sql_cite})
        if not has_sql_cite:
            missing_evidence_count += 1
            failed_checks.append("Missing SQL citation for executed metric/SQL tool")

    if "query_realtime_metrics" in executed:
        has_wm = any(c.get("type") == "realtime" and c.get("reference_watermark_utc") for c in citations)
        evidence_checks.append({"check": "realtime_watermark_present", "passed": has_wm})
        if not has_wm:
            missing_evidence_count += 1
            failed_checks.append("Missing reference_watermark_utc citation for real-time query")

    if "search_context" in executed:
        has_doc_cite = any(
            c.get("type") == "document" and c.get("doc_path") and c.get("section_path") and c.get("page_number")
            for c in citations
        )
        evidence_checks.append({"check": "document_page_section_citation", "passed": has_doc_cite})
        if not has_doc_cite:
            missing_evidence_count += 1
            failed_checks.append("Missing document page/section citation for search_context")

    if "query_lineage_graph" in executed:
        has_cypher = any(c.get("type") == "neo4j_lineage" and c.get("cypher") for c in citations)
        evidence_checks.append({"check": "lineage_cypher_citation", "passed": has_cypher})
        if not has_cypher:
            missing_evidence_count += 1
            failed_checks.append("Missing Neo4j Cypher citation for query_lineage_graph")

    if "run_python_sandbox" in executed:
        has_sbx = any(c.get("type") == "sandbox" and c.get("table_ref") for c in citations)
        sbx_ok = has_sbx and all(not sr.get("error") for sr in (state.get("sandbox_results") or []))
        evidence_checks.append({"check": "sandbox_evidence_clean", "passed": sbx_ok})
        if not sbx_ok:
            missing_evidence_count += 1
            failed_checks.append("Sandbox citation missing or execution returned an error")

    mag_failures = sum(1 for c in magnitude_checks if not c.get("passed"))
    score -= 0.35 * mag_failures
    score -= 0.20 * missing_evidence_count

    if state.get("tool_plan") and not executed:
        score -= 0.15
        warnings.append("Router planned tools, but 0 tools executed successfully")

    score = max(0.0, min(1.0, score))
    if mag_failures > 0 or score < 0.60:
        confidence_level = "LOW"
    elif score >= 0.85 and not failed_checks and not tool_errors:
        confidence_level = "HIGH"
    else:
        confidence_level = "MEDIUM"

    # 3. High-risk operation detection
    requires_approval = False
    approval_reason: Optional[str] = None
    pending_action = state.get("pending_high_risk_action")
    bq_bytes = int(state.get("bq_bytes_billed") or 0)
    require_flag = bool(state.get("require_approval_for_high_risk", False))
    question = str(state.get("question") or "")

    if pending_action:
        requires_approval = True
        approval_reason = (
            f"Pending high-risk action '{pending_action.get('action_type')}' "
            f"on target '{pending_action.get('target_id', 'N/A')}': {pending_action.get('reason', '')}"
        ).strip()
    elif bq_bytes >= HIGH_RISK_BYTES_WARNING_THRESHOLD:
        requires_approval = True
        approval_reason = (
            f"BigQuery bytes_billed ({bq_bytes:,} B) exceeded 100 MB warning threshold "
            f"({HIGH_RISK_BYTES_WARNING_THRESHOLD:,} B)."
        )
    elif require_flag:
        cited_docs = {
            str(c.get("doc_path", "")).replace("\\", "/")
            for c in citations
            if c.get("type") == "document"
        }
        hit_conf = sorted(cited_docs & _CONFIDENTIAL_DOCS)
        if hit_conf:
            requires_approval = True
            approval_reason = f"Confidential executive document accessed: {', '.join(hit_conf)}"
        elif _HIGH_RISK_QUESTION_RE.search(question):
            requires_approval = True
            approval_reason = "Question requests an operational state change or confidential export."

    passed = (mag_failures == 0) and (missing_evidence_count == 0) and bool(final_answer)
    return VerificationReport(
        passed=passed,
        confidence_level=confidence_level,
        confidence_score=score,
        magnitude_checks=magnitude_checks,
        evidence_checks=evidence_checks,
        warnings=warnings,
        failed_checks=failed_checks,
        requires_approval=requires_approval,
        approval_status="pending" if requires_approval else "not_required",
        approval_reason=approval_reason,
    )


def make_verifier_node(services: AgentServices):
    def verifier_node(state: AnalyticsAgentState) -> dict[str, Any]:
        with services.observability.tool_span(
            name="langgraph_node_verifier",
            input={
                "tools": state.get("tool_calls_executed") or [],
                "has_pending_action": bool(state.get("pending_high_risk_action")),
            },
        ) as span:
            report = verify_agent_output(state, services)
            final_answer = str(state.get("final_answer") or "")
            lang = str(state.get("lang") or "en")

            existing_decision = state.get("approval_decision")
            decision: Optional[dict[str, Any]] = None

            if report.requires_approval:
                if existing_decision is not None:
                    decision = dict(existing_decision)
                else:
                    decision = interrupt(
                        {
                            "reason": report.approval_reason,
                            "pending_high_risk_action": state.get("pending_high_risk_action"),
                            "confidence_level": report.confidence_level,
                            "confidence_score": report.confidence_score,
                            "bq_bytes_billed": int(state.get("bq_bytes_billed") or 0),
                            "question": state.get("question"),
                        }
                    )

                approved = bool((decision or {}).get("approved", False))
                reviewer = str((decision or {}).get("reviewer") or "human_reviewer")
                comment = str((decision or {}).get("comment") or "")
                report.approval_status = "approved" if approved else "rejected"
                report.approval_reviewer = reviewer
                report.approval_comment = comment

                pending_action = state.get("pending_high_risk_action") or {}
                action_type = str(pending_action.get("action_type") or "")
                target_id = str(pending_action.get("target_id") or "")

                if approved and action_type in ("resolve_alert", "mark_alert_investigated") and target_id:
                    new_status = "RESOLVED" if action_type == "resolve_alert" else "INVESTIGATED"
                    try:
                        upd = services.rt_service.update_alert_status(  # type: ignore[union-attr]
                            alert_id=target_id,
                            status=new_status,
                            agent_trace_id=state.get("langfuse_trace_id"),
                        )
                        notice = (
                            f"\n\n[承認済み / APPROVED by {reviewer}] アラート `{target_id}` を `{new_status}` に更新しました (updated={upd.get('updated')})。"
                            if lang == "ja"
                            else f"\n\n[APPROVED by {reviewer}] Alert `{target_id}` updated to `{new_status}` (updated={upd.get('updated')})."
                        )
                        final_answer += notice
                    except Exception as exc:
                        logger.warning("Approved alert status update failed: %s", exc)
                        report.warnings.append(f"Approved action execution error: {exc}")
                elif not approved:
                    notice = (
                        f"\n\n[却下 / REJECTED by {reviewer}] 高リスク操作は実行されませんでした。理由: {comment or '承認なし'}"
                        if lang == "ja"
                        else f"\n\n[REJECTED by {reviewer}] High-risk action was declined and NOT executed. Comment: {comment or 'none'}"
                    )
                    final_answer += notice

            trace_id = state.get("langfuse_trace_id")
            if trace_id:
                services.observability.score_trace(trace_id, "verifier_confidence", report.confidence_score)
                services.observability.score_trace(trace_id, "verifier_passed", 1.0 if report.passed else 0.0)
            if span is not None:
                span.update(
                    output={
                        "passed": report.passed,
                        "confidence_level": report.confidence_level,
                        "confidence_score": report.confidence_score,
                        "approval_status": report.approval_status,
                    }
                )

        return {
            "final_answer": final_answer,
            "verification_report": report.to_dict(),
            "confidence_level": report.confidence_level,
            "confidence_score": report.confidence_score,
            "approval_decision": decision,
        }

    return verifier_node
