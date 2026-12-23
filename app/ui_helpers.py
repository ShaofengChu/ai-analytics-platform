"""Testable helpers & i18n text for the Bilingual (JA/EN) Streamlit App (EDD v2.1 - M8).

Zero hardcoded physical BigQuery table names — all data access routes through
`RealtimeMetricsService`, `MetricFlowService`, `AnalyticsWorkflow`, and exported Parquet files.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_POWERBI_DATA_DIR = ROOT_DIR / "data" / "powerbi"

UI_TEXT: dict[str, dict[str, str]] = {
    "ja": {
        "app_title": "AI-Ready データ分析プラットフォーム (EDD v2.1)",
        "app_subtitle": "批流一体・マルチエージェント隔離・Verifier検証・OpenMetadata・双看板統合コンソール",
        "tab_copilot": "AI 分析コパイロット",
        "tab_dashboards": "双看板 (経営KPI・M2→M8監視)",
        "sidebar_settings": "セッション・権限設定",
        "lang_label": "表示言語 / Language",
        "role_label": "ACL ロール",
        "user_id_label": "ユーザーID",
        "new_session": "新しいスレッドを開始",
        "budget_title": "32K コンテキスト予算",
        "links_title": "運用・観測リンク",
        "alert_bar_title": "Flink リアルタイム異常アラート監視",
        "alert_none": "現在 OPEN 状態のリアルタイム異常アラートはありません。",
        "trigger_attribution": "AI 帰因を実行",
        "request_resolve": "解決申請 (承認ゲート)",
        "chat_placeholder": "指標・リアルタイム異常・PDF規程・血縁について質問してください...",
        "confidence": "信頼度",
        "subagents": "隔離サブエージェント",
        "evidence_title": "エビデンスチェーン",
        "approval_title": "Verifier 高リスク操作 承認待ち",
        "approve_btn": "承認して実行",
        "reject_btn": "却下 (実行しない)",
        "promote_btn": "Verified Query として登録",
        "promoted_ok": "Verified Queries (PostgreSQL + Qdrant) に登録しました。",
        "dashboard_monitor_title": "Agent 運用監視看板 (M2 → M8 反復曲線)",
        "dashboard_biz_title": "認証済み経営 KPI サマリー (MetricFlow)",
        "no_parquet": "Parquet データが未生成です。`make export-eval-parquet` を実行してください。",
    },
    "en": {
        "app_title": "AI-Ready Data Analytics Platform (EDD v2.1)",
        "app_subtitle": "Batch+Stream Unification · Isolated Multi-Agent Sub-graphs · Verifier · OpenMetadata · Dual Dashboards",
        "tab_copilot": "AI Analytics Copilot",
        "tab_dashboards": "Dual Dashboards (KPIs & M2→M8 Monitor)",
        "sidebar_settings": "Session & Access Control",
        "lang_label": "Language / 表示言語",
        "role_label": "ACL Role",
        "user_id_label": "User ID",
        "new_session": "Start New Thread",
        "budget_title": "32K Context Budget",
        "links_title": "Observability & Catalog Links",
        "alert_bar_title": "Flink Real-Time Anomaly Alerts",
        "alert_none": "No OPEN real-time anomaly alerts at the moment.",
        "trigger_attribution": "Trigger AI Attribution",
        "request_resolve": "Request Resolution (Approval Gate)",
        "chat_placeholder": "Ask about KPIs, real-time alerts, PDF policies, or data lineage...",
        "confidence": "Confidence",
        "subagents": "Isolated Sub-Agents",
        "evidence_title": "Evidence Chain",
        "approval_title": "Verifier High-Risk Action Pending Approval",
        "approve_btn": "Approve & Execute",
        "reject_btn": "Reject (Do Not Execute)",
        "promote_btn": "Promote to Verified Queries",
        "promoted_ok": "Saved to Verified Queries (PostgreSQL + Qdrant).",
        "dashboard_monitor_title": "Agent Operations Monitor (M2 → M8 Iteration Curve)",
        "dashboard_biz_title": "Certified Business KPI Summary (MetricFlow)",
        "no_parquet": "Parquet files not found yet. Run `make export-eval-parquet`.",
    },
}


def load_active_alerts(rt_service: Any, lookback_minutes: int = 60) -> list[dict[str, Any]]:
    """Fetch active OPEN Flink anomaly alerts from PostgreSQL."""
    try:
        res = rt_service.query_realtime_metrics(
            category=None,
            lookback_minutes=lookback_minutes,
            include_alerts=True,
            status="OPEN",
        )
        return list(res.anomaly_alerts or [])
    except Exception as exc:
        logger.warning("Failed to load active real-time alerts: %s", exc)
        return []


def _extract_category_from_dimension_key(dimension_key: str) -> str:
    raw = str(dimension_key or "")
    if "=" in raw:
        return raw.split("=", 1)[1].strip() or "Women"
    return raw.strip() or "Women"


def build_alert_attribution_prompt(alert: dict[str, Any], lang: str = "ja") -> str:
    """Build a structured tri-source attribution prompt for a clicked Flink alert."""
    cat = _extract_category_from_dimension_key(str(alert.get("dimension_key") or "product_category=Women"))
    cur_val = float(alert.get("current_value") or 0.0)
    base_val = float(alert.get("baseline_value") or 0.0)
    sev = str(alert.get("severity") or "CRITICAL").upper()
    metric_name = str(alert.get("metric_name") or "return_rate_15m")

    if (lang or "ja").lower() == "ja":
        return (
            f"今（直近15分）{cat}カテゴリで {sev} 異常アラート（{metric_name}: 現在値 {cur_val*100:.1f}% / "
            f"ベースライン {base_val*100:.1f}%）が発生しています。"
            f"直近15分ウィンドウ指標、過去の返品率・売上推移、および関連するサイズ改定PDFを踏まえて原因を分析してください。"
        )
    return (
        f"A {sev} anomaly alert ({metric_name}: current {cur_val*100:.1f}% vs baseline {base_val*100:.1f}%) "
        f"just fired for category {cat} in the last 15 minutes. "
        f"Investigate using live 15-minute window metrics, historical return rate/revenue trend, and the sizing change PDF."
    )


def run_one_click_alert_attribution(
    workflow: Any,
    alert: dict[str, Any],
    lang: str = "ja",
    role: str = "ops",
    thread_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> dict[str, Any]:
    """Execute single-turn tri-source attribution for a clicked Flink anomaly alert."""
    prompt = build_alert_attribution_prompt(alert, lang=lang)
    state = workflow.invoke(
        question=prompt,
        role=role,
        user_id=user_id or f"streamlit-{role}",
        lang=lang,
        thread_id=thread_id,
        alert_context=dict(alert),
        trace_name="streamlit_alert_attribution",
        stage_tag="M8",
    )
    alert_id = str(alert.get("alert_id") or "")
    trace_id = state.get("langfuse_trace_id")
    if alert_id and trace_id and getattr(workflow.services, "rt_service", None) is not None:
        try:
            workflow.services.rt_service.update_alert_status(
                alert_id=alert_id,
                status=str(alert.get("status") or "OPEN"),
                agent_trace_id=str(trace_id),
            )
        except Exception as exc:
            logger.debug("Optional alert trace_id link skipped: %s", exc)
    return state


def load_monitor_parquet_frames(data_dir: Path = DEFAULT_POWERBI_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load Power BI monitor Parquet datasets if present."""
    frames: dict[str, pd.DataFrame] = {}
    d = Path(data_dir)
    for name in ("milestone_summary", "eval_runs", "quota_and_cache_summary"):
        p = d / f"{name}.parquet"
        if p.exists():
            try:
                frames[name] = pd.read_parquet(p)
            except Exception as exc:
                logger.warning("Failed to read %s: %s", p, exc)
    return frames
