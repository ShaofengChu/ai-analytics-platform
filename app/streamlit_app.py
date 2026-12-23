"""Bilingual (JA/EN) Streamlit Analytics Frontend & Dual Dashboard Console (EDD v2.1 - M8).

Launch:
    uv run --env-file .env streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ui_helpers import (
    UI_TEXT,
    load_active_alerts,
    load_monitor_parquet_frames,
    run_one_click_alert_attribution,
)

load_dotenv(ROOT_DIR / ".env")

st.set_page_config(
    page_title="AI-Ready Data Analytics Platform",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def get_workflow():
    from agent.graph.workflow import AnalyticsWorkflow

    return AnalyticsWorkflow()


def _init_session_state() -> None:
    if "lang" not in st.session_state:
        st.session_state.lang = "ja"
    if "role" not in st.session_state:
        st.session_state.role = "ops"
    if "user_id" not in st.session_state:
        st.session_state.user_id = "streamlit-ops"
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"ui_{uuid.uuid4().hex[:10]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_state" not in st.session_state:
        st.session_state.last_state = None
    if "pending_interrupt_thread" not in st.session_state:
        st.session_state.pending_interrupt_thread = None
    if "pending_interrupt_payload" not in st.session_state:
        st.session_state.pending_interrupt_payload = None


def _render_evidence_and_meta(state: dict[str, Any], t: dict[str, str], msg_idx: int) -> None:
    conf_level = state.get("confidence_level") or "N/A"
    conf_score = float(state.get("confidence_score") or 0.0)
    badge_color = {"HIGH": "green", "MEDIUM": "orange", "LOW": "red"}.get(conf_level, "gray")
    subagents = state.get("subagents_invoked") or []
    tools = state.get("tool_calls_executed") or []

    c1, c2, c3 = st.columns([1.2, 2.0, 2.0])
    with c1:
        st.markdown(f"**{t['confidence']}:** :{badge_color}[{conf_level} ({conf_score:.2f})]")
    with c2:
        st.caption(f"**{t['subagents']}:** {', '.join(subagents) or 'none'}")
    with c3:
        st.caption(f"**Tools:** {', '.join(tools) or 'none'} | **Tokens:** {int(state.get('total_tokens') or 0):,}")

    citations = state.get("citations") or []
    with st.expander(f"{t['evidence_title']} ({len(citations)})"):
        et1, et2, et3, et4 = st.tabs(["SQL", "Real-Time", "Docs", "Lineage"])
        with et1:
            sql_cites = [c for c in citations if c.get("type") in ("metricflow_sql", "safe_sql")]
            if sql_cites:
                for c in sql_cites:
                    st.code(str(c.get("sql") or ""), language="sql")
            else:
                st.caption("—")
        with et2:
            rt_cites = [c for c in citations if c.get("type") == "realtime"]
            if rt_cites:
                st.json(rt_cites)
            else:
                st.caption("—")
        with et3:
            doc_cites = [c for c in citations if c.get("type") == "document"]
            if doc_cites:
                for c in doc_cites:
                    st.markdown(f"- `{c.get('doc_path')}` | `{c.get('section_path')}` | p.{c.get('page_number')}")
            else:
                st.caption("—")
        with et4:
            lg_cites = [c for c in citations if c.get("type") == "neo4j_lineage"]
            if lg_cites:
                for c in lg_cites:
                    st.markdown(f"- Entity: `{c.get('entity')}` (hops={c.get('hops')})")
                    for q in (c.get("cypher") or [])[:3]:
                        st.code(str(q), language="cypher")
            else:
                st.caption("—")

    # Render DuckDB sandbox charts if generated
    for sr in state.get("sandbox_results") or []:
        for ch_path in sr.get("charts") or []:
            p = Path(ch_path)
            if p.exists():
                st.image(str(p), caption=p.name)

    if state.get("metric_results") or state.get("sql_results"):
        if st.button(t["promote_btn"], key=f"promote_{msg_idx}"):
            wf = get_workflow()
            try:
                wf.services.memory.promote_workflow_result(state, verified_by=st.session_state.user_id)
                st.success(t["promoted_ok"])
            except Exception as exc:
                st.error(str(exc))


def main() -> None:
    _init_session_state()
    wf = get_workflow()

    # Sidebar
    with st.sidebar:
        st.header(UI_TEXT[st.session_state.lang]["sidebar_settings"])
        lang_choice = st.radio(
            UI_TEXT[st.session_state.lang]["lang_label"],
            options=["ja", "en"],
            format_func=lambda x: "日本語 (JA)" if x == "ja" else "English (EN)",
            index=0 if st.session_state.lang == "ja" else 1,
            key="lang_selector",
        )
        st.session_state.lang = lang_choice
        t = UI_TEXT[lang_choice]

        st.session_state.role = st.selectbox(
            t["role_label"],
            options=["ops", "analyst", "exec"],
            index=["ops", "analyst", "exec"].index(st.session_state.role),
            key="role_selector",
        )
        st.session_state.user_id = st.text_input(t["user_id_label"], value=st.session_state.user_id)
        st.caption(f"Thread: `{st.session_state.thread_id}`")
        if st.button(t["new_session"]):
            st.session_state.thread_id = f"ui_{uuid.uuid4().hex[:10]}"
            st.session_state.messages = []
            st.session_state.last_state = None
            st.session_state.pending_interrupt_thread = None
            st.session_state.pending_interrupt_payload = None
            st.rerun()

        st.divider()
        st.subheader(t["budget_title"])
        last_state = st.session_state.last_state or {}
        budget = last_state.get("context_budget_report") or {}
        total_tok = int(budget.get("total_tokens") or 0)
        max_tok = int(budget.get("max_tokens") or 32768)
        st.progress(min(1.0, total_tok / max(1, max_tok)), text=f"{total_tok:,} / {max_tok:,} tokens")
        st.caption(f"Compactions: {int(last_state.get('compaction_count') or 0)}")
        for z_name, z_val in (budget.get("zone_tokens") or {}).items():
            st.caption(f"- `{z_name}`: {z_val:,}")

        st.divider()
        st.subheader(t["links_title"])
        st.markdown(
            "- [Langfuse UI (:3000)](http://localhost:3000)\n"
            "- [Flink Web UI (:8081)](http://localhost:8081)\n"
            "- [Neo4j Browser (:7474)](http://localhost:7474)\n"
            "- [OpenMetadata (:8585)](http://localhost:8585)"
        )

    t = UI_TEXT[st.session_state.lang]
    st.title(t["app_title"])
    st.caption(t["app_subtitle"])

    # Pinned Top Flink Real-Time Anomaly Alert Bar
    alerts = load_active_alerts(wf.services.rt_service, lookback_minutes=60)
    with st.container(border=True):
        st.subheader(f"🚨 {t['alert_bar_title']}")
        if alerts:
            top_alert = alerts[0]
            a_col1, a_col2, a_col3 = st.columns([3.2, 1.3, 1.3])
            with a_col1:
                sev = str(top_alert.get("severity") or "CRITICAL")
                dim = str(top_alert.get("dimension_key") or "unknown")
                cur_v = float(top_alert.get("current_value") or 0.0) * 100.0
                base_v = float(top_alert.get("baseline_value") or 0.0) * 100.0
                st.error(
                    f"**[{sev}]** `{dim}` | `{top_alert.get('metric_name')}` = **{cur_v:.1f}%** "
                    f"(baseline {base_v:.1f}%) | detected: `{top_alert.get('detected_at')}`"
                )
            with a_col2:
                if st.button(f"⚡ {t['trigger_attribution']}", key="trigger_alert_attribution_btn", use_container_width=True):
                    attr_state = run_one_click_alert_attribution(
                        workflow=wf,
                        alert=top_alert,
                        lang=st.session_state.lang,
                        role=st.session_state.role,
                        thread_id=st.session_state.thread_id,
                        user_id=st.session_state.user_id,
                    )
                    st.session_state.last_state = attr_state
                    st.session_state.messages.append({"role": "user", "content": attr_state.get("question", "")})
                    st.session_state.messages.append(
                        {"role": "assistant", "content": attr_state.get("final_answer", ""), "state": attr_state}
                    )
            with a_col3:
                if st.button(f"✅ {t['request_resolve']}", key="request_alert_resolve_btn", use_container_width=True):
                    res_state = wf.invoke(
                        question=f"Mark alert {top_alert.get('alert_id')} resolved after review.",
                        role=st.session_state.role,
                        user_id=st.session_state.user_id,
                        lang=st.session_state.lang,
                        thread_id=f"resolve_{uuid.uuid4().hex[:8]}",
                        pending_high_risk_action={
                            "action_type": "resolve_alert",
                            "target_id": str(top_alert.get("alert_id")),
                            "reason": "Human-requested alert resolution from Streamlit UI.",
                        },
                    )
                    st.session_state.last_state = res_state
                    if res_state.get("interrupted"):
                        st.session_state.pending_interrupt_thread = res_state.get("thread_id")
                        st.session_state.pending_interrupt_payload = res_state.get("interrupt_payload")
        else:
            st.info(t["alert_none"])

    # Pending Verifier Interrupt Approval Panel
    if st.session_state.pending_interrupt_thread:
        with st.container(border=True):
            st.warning(f"⏸️ {t['approval_title']}")
            st.json(st.session_state.pending_interrupt_payload or {})
            ap_c1, ap_c2 = st.columns(2)
            with ap_c1:
                if st.button(t["approve_btn"], key="approve_interrupt_btn"):
                    resumed = wf.resume_approval(
                        thread_id=st.session_state.pending_interrupt_thread,
                        approved=True,
                        reviewer=st.session_state.user_id,
                        comment="Approved via Streamlit UI",
                    )
                    st.session_state.last_state = resumed
                    st.session_state.messages.append(
                        {"role": "assistant", "content": resumed.get("final_answer", ""), "state": resumed}
                    )
                    st.session_state.pending_interrupt_thread = None
                    st.session_state.pending_interrupt_payload = None
                    st.rerun()
            with ap_c2:
                if st.button(t["reject_btn"], key="reject_interrupt_btn"):
                    resumed = wf.resume_approval(
                        thread_id=st.session_state.pending_interrupt_thread,
                        approved=False,
                        reviewer=st.session_state.user_id,
                        comment="Rejected via Streamlit UI",
                    )
                    st.session_state.last_state = resumed
                    st.session_state.messages.append(
                        {"role": "assistant", "content": resumed.get("final_answer", ""), "state": resumed}
                    )
                    st.session_state.pending_interrupt_thread = None
                    st.session_state.pending_interrupt_payload = None
                    st.rerun()

    tab_copilot, tab_dashboards = st.tabs([t["tab_copilot"], t["tab_dashboards"]])

    with tab_copilot:
        for idx, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("state"):
                    _render_evidence_and_meta(msg["state"], t, idx)

        user_prompt = st.chat_input(t["chat_placeholder"])
        if user_prompt:
            st.session_state.messages.append({"role": "user", "content": user_prompt})
            res = wf.invoke(
                question=user_prompt,
                role=st.session_state.role,
                user_id=st.session_state.user_id,
                lang=st.session_state.lang,
                thread_id=st.session_state.thread_id,
            )
            st.session_state.last_state = res
            if res.get("interrupted"):
                st.session_state.pending_interrupt_thread = res.get("thread_id")
                st.session_state.pending_interrupt_payload = res.get("interrupt_payload")
            st.session_state.messages.append(
                {"role": "assistant", "content": res.get("final_answer", ""), "state": res}
            )
            st.rerun()

    with tab_dashboards:
        st.subheader(t["dashboard_monitor_title"])
        frames = load_monitor_parquet_frames()
        if "milestone_summary" in frames and not frames["milestone_summary"].empty:
            df_ms = frames["milestone_summary"].sort_values("milestone_order")
            chart_df = df_ms.set_index("milestone")[["pass_rate", "ja_pass_rate", "en_pass_rate"]]
            st.line_chart(chart_df)
            st.dataframe(df_ms, use_container_width=True)
            if "quota_and_cache_summary" in frames:
                st.markdown("**Cache Savings & BigQuery Always-Free Quota Watermark**")
                st.dataframe(frames["quota_and_cache_summary"], use_container_width=True)
        else:
            st.info(t["no_parquet"])

        st.divider()
        st.subheader(t["dashboard_biz_title"])
        try:
            mf_res = wf.services.mf_service.run_metric(
                metrics=["net_revenue", "gmv", "return_rate"],
                group_by=["order_item__product_category"],
                start_time="2024-10-01",
                end_time="2024-12-31",
                role=st.session_state.role,
            )
            if mf_res.rows:
                df_biz = pd.DataFrame(mf_res.rows)
                st.dataframe(df_biz, use_container_width=True)
        except Exception as exc:
            st.caption(f"Live MetricFlow KPI preview unavailable: {exc}")


if __name__ == "__main__":
    main()
