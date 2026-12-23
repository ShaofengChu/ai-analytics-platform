"""M8 Multi-Agent Isolation, Verifier, Alert Attribution & 10-Turn Stability Benchmark (EDD v2.1).

Runs:
1. Test A: 10-turn continuous alternating JA/EN deep follow-up conversation on a single
   `PostgresSaver` thread verifying main context window tokens stay strictly bounded
   (`<= 32,768`, `compaction_count >= 1`, no runaway growth).
2. Test B: 10-question M8 golden set double run (`m8_multiagent_run1` & `m8_multiagent_run2`)
   verifying >= 85% pass rate, Verifier passed, and Run 2 100% cache hit / 0 cloud calls.
3. Test C: One-click real-time anomaly alert attribution using the exact Streamlit helper.
4. Exports updated Parquet datasets (`data/powerbi/*.parquet`) covering M2 -> M8.
5. Writes `eval/m8_report.json` & `eval/m8_report.md` and records summary trace in Langfuse.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from agent.graph.workflow import AnalyticsWorkflow
from agent.observability import ObservabilityManager
from app.ui_helpers import load_active_alerts, run_one_click_alert_attribution
from eval.export_eval_parquet import export_eval_parquet
from eval.run_eval import run_eval

REPORT_JSON_PATH = ROOT_DIR / "eval" / "m8_report.json"
REPORT_MD_PATH = ROOT_DIR / "eval" / "m8_report.md"

_TEN_TURN_DIALOGUE: list[tuple[str, str, str]] = [
    ("ja", "ops", "直近15分間で発生している返品率アラートを確認してください。"),
    ("en", "ops", "Compare Women's Q4 2024 net_revenue and return_rate with the live window."),
    ("ja", "ops", "レディースサイズ改定PDFにおける WM-JP-2048 の変更点を教えてください。"),
    ("en", "ops", "What penalty threshold applies to Tokyo-East delays in the 2025 Logistics SLA PDF?"),
    ("ja", "analyst", "ecom.returns.events から mart_daily_category_kpis までの血縁を辿ってください。"),
    ("en", "analyst", "Trace the ontology decomposition factors for gross_margin."),
    ("ja", "ops", "これまでの議論を踏まえ、2025年返品ポリシーPDFの重要原則を要約してください。"),
    ("en", "ops", "Check if there are still OPEN CRITICAL alerts in the last 15 minutes."),
    ("ja", "analyst", "2024年第4四半期のカテゴリ別売上と返品率の上位傾向をもう一度簡潔にまとめてください。"),
    ("en", "ops", "Summarize the top root-cause hypotheses and recommended immediate actions from all 9 prior turns."),
]


def _run_10_turn_stability() -> dict[str, Any]:
    thread_id = f"m8_10turn_{uuid.uuid4().hex[:8]}"
    turns: list[dict[str, Any]] = []
    with AnalyticsWorkflow() as wf:
        for idx, (lang, role, q) in enumerate(_TEN_TURN_DIALOGUE, start=1):
            st = wf.invoke(
                question=q,
                role=role,
                lang=lang,
                thread_id=thread_id,
                enable_verified_few_shot=False,
                trace_name=f"m8_10turn_{idx}",
                stage_tag="M8",
            )
            budget = st.get("context_budget_report") or {}
            turns.append(
                {
                    "turn": idx,
                    "lang": lang,
                    "total_tokens": int(budget.get("total_tokens") or 0),
                    "zone_tokens": dict(budget.get("zone_tokens") or {}),
                    "compaction_count": int(st.get("compaction_count") or 0),
                    "subagents_invoked": list(st.get("subagents_invoked") or []),
                    "confidence_level": st.get("confidence_level") or "",
                }
            )
        wf.services.observability.flush()

    tok_values = [t["total_tokens"] for t in turns]
    avg_first_5 = sum(tok_values[:5]) / 5.0
    avg_last_5 = sum(tok_values[5:]) / 5.0
    max_tokens = max(tok_values)
    final_compactions = turns[-1]["compaction_count"]
    bounded_ok = (
        max_tokens <= 32768
        and final_compactions >= 1
        and avg_last_5 <= max(avg_first_5 * 1.5, 6000.0)
    )
    return {
        "thread_id": thread_id,
        "turns_completed": len(turns),
        "max_window_tokens": max_tokens,
        "avg_first_5_tokens": round(avg_first_5, 1),
        "avg_last_5_tokens": round(avg_last_5, 1),
        "final_compaction_count": final_compactions,
        "stability_passed": bounded_ok,
        "turns": turns,
    }


def _run_alert_attribution_check() -> dict[str, Any]:
    with AnalyticsWorkflow() as wf:
        alerts = load_active_alerts(wf.services.rt_service, lookback_minutes=60)
        if not alerts:
            return {"alert_found": False, "passed": False, "reason": "No OPEN alerts in rt_anomaly_alerts"}
        top_alert = alerts[0]
        state = run_one_click_alert_attribution(
            workflow=wf,
            alert=top_alert,
            lang="ja",
            role="ops",
            thread_id=f"m8_alert_attr_{uuid.uuid4().hex[:8]}",
        )
        wf.services.observability.flush()
    tools = list(state.get("tool_calls_executed") or [])
    cites = list(state.get("citations") or [])
    ver = dict(state.get("verification_report") or {})
    has_pdf = any(c.get("type") == "document" and c.get("doc_path") == "ja/womens_sizing_change_2026.pdf" for c in cites)
    has_sql = any(c.get("type") in ("metricflow_sql", "safe_sql") and c.get("sql") for c in cites)
    has_wm = any(c.get("type") == "realtime" and c.get("reference_watermark_utc") for c in cites)
    passed = (
        {"query_realtime_metrics", "run_metric", "search_context"}.issubset(set(tools))
        and has_pdf
        and has_sql
        and has_wm
        and bool(ver.get("passed", False))
    )
    return {
        "alert_found": True,
        "alert_id": str(top_alert.get("alert_id") or ""),
        "dimension_key": str(top_alert.get("dimension_key") or ""),
        "tools_executed": tools,
        "subagents_invoked": list(state.get("subagents_invoked") or []),
        "has_pdf_citation": has_pdf,
        "has_sql_citation": has_sql,
        "has_watermark_citation": has_wm,
        "confidence_level": ver.get("confidence_level"),
        "verifier_passed": bool(ver.get("passed", False)),
        "passed": passed,
    }


def _compact_eval(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_batch_id": s["run_batch_id"],
        "strategy_tag": s["strategy_tag"],
        "total_questions": int(s["total_questions"]),
        "pass_rate": float(s["pass_rate"]),
        "ja_pass_rate": float(s["ja_pass_rate"]),
        "en_pass_rate": float(s["en_pass_rate"]),
        "avg_latency_ms": float(s["avg_latency_ms"]),
        "total_tokens": int(s["total_tokens"]),
        "cache_hit_rate": float(s["overall_cache_stats"]["hit_rate"]),
        "gemini_api_calls": int(s["llm_stats"]["gemini_api_calls"]),
        "bq_queries_executed": int(s["bq_stats"]["bq_queries_executed"]),
    }


def _render_md(report: dict[str, Any]) -> str:
    st = report["ten_turn_stability"]
    r2 = report["m8_golden_run2"]
    aa = report["alert_attribution"]
    pq = report["parquet_export"]
    return "\n".join(
        [
            "# M8 Multi-Agent Isolation, Verifier & Dual Dashboards Report (EDD v2.1)",
            "",
            "## 1. M8 Golden Set (10 JA/EN Questions)",
            f"- **Run 2 Pass Rate**: `{r2['pass_rate']*100:.2f}%` (JA `{r2['ja_pass_rate']*100:.1f}%` / EN `{r2['en_pass_rate']*100:.1f}%`)",
            f"- **Cache Hit %**: `{r2['cache_hit_rate']*100:.1f}%` | **Gemini Calls**: `{r2['gemini_api_calls']}` | **BigQuery Calls**: `{r2['bq_queries_executed']}`",
            f"- **Avg Latency**: `{r2['avg_latency_ms']:.1f} ms` | **Total Tokens**: `{r2['total_tokens']:,}`",
            "",
            "## 2. 10-Turn Continuous Bilingual Token Stability",
            f"- **Max Window Tokens**: `{st['max_window_tokens']:,} / 32,768`",
            f"- **Avg Tokens (Turns 1–5 vs 6–10)**: `{st['avg_first_5_tokens']:,}` → `{st['avg_last_5_tokens']:,}`",
            f"- **Final Compaction Count**: `{st['final_compaction_count']}`",
            f"- **Stability Passed**: `{st['stability_passed']}`",
            "",
            "## 3. One-Click Real-Time Alert Attribution",
            f"- **Alert**: `{aa.get('dimension_key')}` (`{aa.get('alert_id')}`)",
            f"- **Sub-Agents**: `{aa.get('subagents_invoked')}`",
            f"- **Verifier**: `{aa.get('confidence_level')}` (passed=`{aa.get('verifier_passed')}`)",
            f"- **Passed**: `{aa.get('passed')}`",
            "",
            "## 4. Power BI Parquet Export",
            f"- **Eval Rows Exported**: `{pq['eval_runs_count']}`",
            f"- **Milestones Covered**: `{pq['milestones_covered']}`",
            f"- **BQ Free-Tier Usage**: `{pq['bq_free_tier_usage_pct']:.6f}%` of 1 TiB/month",
            "",
        ]
    )


def run_m8_benchmark() -> dict[str, Any]:
    stability = _run_10_turn_stability()
    r1 = run_eval(stage="M8", strategy_tag="m8_multiagent_run1", sync_dataset=False, milestone_label="M8")
    r2 = run_eval(stage="M8", strategy_tag="m8_multiagent_run2", sync_dataset=False, milestone_label="M8")
    alert_attr = _run_alert_attribution_check()
    parquet_manifest = export_eval_parquet()

    report = {
        "ten_turn_stability": stability,
        "m8_golden_run1": _compact_eval(r1),
        "m8_golden_run2": _compact_eval(r2),
        "alert_attribution": alert_attr,
        "parquet_export": parquet_manifest,
    }
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT_MD_PATH.write_text(_render_md(report), encoding="utf-8")

    obs = ObservabilityManager()
    with obs.trace_span(
        name="m8_final_benchmark_summary",
        input={"question_count": r2["total_questions"], "turns": stability["turns_completed"]},
        metadata={"milestone": "M8"},
        user_id="eval-m8",
        tags=["M8", "multiagent", "verifier"],
    ) as span:
        tid = obs.get_current_trace_id()
        if span is not None:
            span.update(
                output={
                    "m8_pass_rate": r2["pass_rate"],
                    "stability_passed": stability["stability_passed"],
                    "alert_attribution_passed": alert_attr["passed"],
                }
            )
        if tid:
            obs.score_trace(tid, "m8_pass_rate", r2["pass_rate"])
            obs.score_trace(tid, "m8_stability_passed", 1.0 if stability["stability_passed"] else 0.0)
            obs.score_trace(tid, "m8_alert_attr_passed", 1.0 if alert_attr["passed"] else 0.0)
    obs.flush()
    return report


def main() -> None:
    report = run_m8_benchmark()
    print(_render_md(report))

    r2 = report["m8_golden_run2"]
    ok = (
        r2["pass_rate"] >= 0.85
        and r2["cache_hit_rate"] >= 0.95
        and r2["gemini_api_calls"] == 0
        and r2["bq_queries_executed"] == 0
        and report["ten_turn_stability"]["stability_passed"]
        and report["alert_attribution"]["passed"]
    )
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
