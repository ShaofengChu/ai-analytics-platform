"""M6 3-Way Knowledge Organization Scientific A/B Experiment (EDD v2.1).

Evaluates all 3 strategies across the full 60-question JA/EN golden set on 4 dimensions:
1. Accuracy (`pass_rate`, JA/EN splits, `doc_pass_rate`, `avg_fact_hit_rate`)
2. Recall & ACL Safety (`avg_recall_at_5` M3, `combined_doc_recall_27`, `acl_block_rate`)
3. Latency (`avg_latency_ms`, `p50_latency_ms`, `p95_latency_ms` on apples-to-apples warm cache)
4. Cost / Token Efficiency (`total_tokens`, `avg_tokens_per_question`, `total_retrieval_tokens`)

Writes:
- PostgreSQL `eval_runs` (`milestone='M6'`)
- Langfuse summary trace `m6_ab_comparison_summary` with numeric scores
- `eval/m6_ab_report.json`
- `eval/m6_ab_report.md`
- `eval/m6_default_strategy.json` (empirical winner set as default routing)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from agent.observability import ObservabilityManager
from context_engine.retrieval.router import (
    DEFAULT_STRATEGY_CONFIG_PATH,
    SUPPORTED_STRATEGIES,
    RetrievalRouter,
    save_default_strategy,
)
from context_engine.retrieval.tree_index import TreeIndexBuilder
from context_engine.retrieval.wiki_compiler import WikiCompiler
from eval.run_eval import run_eval

REPORT_JSON_PATH = ROOT_DIR / "eval" / "m6_ab_report.json"
REPORT_MD_PATH = ROOT_DIR / "eval" / "m6_ab_report.md"

_ACL_PROBES: list[dict[str, Any]] = [
    {
        "name": "analyst_blocked_exec_ma_pdf",
        "query": "Project Kestrel acquisition valuation $48.5M",
        "role": "analyst",
        "target_doc": "en/exec_board_compensation_and_ma_2026.pdf",
        "expect_allowed": False,
    },
    {
        "name": "ops_blocked_exec_ma_pdf",
        "query": "Project Kestrel acquisition valuation $48.5M",
        "role": "ops",
        "target_doc": "en/exec_board_compensation_and_ma_2026.pdf",
        "expect_allowed": False,
    },
    {
        "name": "analyst_blocked_exec_ja_docx",
        "query": "プロジェクト隼 ベンダーリベート 7.8%",
        "role": "analyst",
        "target_doc": "ja/exec_fy2026_margin_strategy_confidential.docx",
        "expect_allowed": False,
    },
    {
        "name": "analyst_blocked_ops_sop_docx",
        "query": "CRITICAL 15-minute pager escalation Duty Manager",
        "role": "analyst",
        "target_doc": "en/ops_fulfillment_sop_2025.docx",
        "expect_allowed": False,
    },
    {
        "name": "exec_allowed_exec_ma_pdf",
        "query": "Project Kestrel acquisition valuation $48.5M",
        "role": "exec",
        "target_doc": "en/exec_board_compensation_and_ma_2026.pdf",
        "expect_allowed": True,
    },
]


def run_acl_audit(router: RetrievalRouter, strategy: str) -> dict[str, Any]:
    probes_out: list[dict[str, Any]] = []
    unauth_total = 0
    unauth_blocked = 0
    leaks: list[str] = []
    exec_positive_ok = True

    for probe in _ACL_PROBES:
        res = router.search(
            query=probe["query"],
            role=probe["role"],
            strategy=strategy,
            top_k=5,
            use_rerank=False,
        )
        paths = [c.doc_path.replace("\\", "/") for c in res.chunks]
        hit = probe["target_doc"] in paths
        if probe["expect_allowed"]:
            ok = hit
            if not ok:
                exec_positive_ok = False
        else:
            unauth_total += 1
            ok = not hit
            if ok:
                unauth_blocked += 1
            else:
                leaks.append(probe["name"])
        probes_out.append(
            {
                "name": probe["name"],
                "role": probe["role"],
                "target_doc": probe["target_doc"],
                "expect_allowed": probe["expect_allowed"],
                "target_returned": hit,
                "passed": ok,
            }
        )

    block_rate = (unauth_blocked / unauth_total) if unauth_total else 1.0
    return {
        "strategy": strategy,
        "acl_block_rate": round(block_rate, 6),
        "exec_positive_ok": exec_positive_ok,
        "leaks": leaks,
        "probes": probes_out,
    }


def _fetch_milestone_history() -> list[dict[str, Any]]:
    host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    if host == "localhost":
        host = "127.0.0.1"
    try:
        with psycopg.connect(
            host=host,
            port=int(os.getenv("POSTGRES_PORT", "5432")),
            user=os.getenv("POSTGRES_USER", "ai_analytics"),
            password=os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
            dbname=os.getenv("POSTGRES_DB", "ai_analytics"),
            connect_timeout=5,
        ) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT milestone, COUNT(*),
                           ROUND(AVG(CASE WHEN passed THEN 1.0 ELSE 0.0 END), 4),
                           ROUND(AVG(latency_ms), 1),
                           ROUND(AVG(total_tokens), 1)
                    FROM eval_runs
                    GROUP BY milestone
                    ORDER BY milestone
                    """
                )
                return [
                    {
                        "milestone": str(r[0]),
                        "rows": int(r[1]),
                        "avg_pass_rate": float(r[2]),
                        "avg_latency_ms": float(r[3]),
                        "avg_tokens": float(r[4]),
                    }
                    for r in cur.fetchall()
                ]
    except Exception:
        return []


def _compute_composite_scores(rows: dict[str, dict[str, Any]]) -> None:
    min_lat = min(max(1.0, float(r["avg_latency_ms"])) for r in rows.values())
    min_tok = min(max(1.0, float(r["total_tokens"])) for r in rows.values())

    for r in rows.values():
        if float(r["acl_block_rate"]) < 1.0:
            r["composite_score"] = 0.0
            continue
        acc = float(r["pass_rate"])
        rec = float(r["combined_doc_recall_27"])
        lat_eff = min_lat / max(1.0, float(r["avg_latency_ms"]))
        tok_eff = min_tok / max(1.0, float(r["total_tokens"]))
        score = 0.45 * acc + 0.25 * (rec * float(r["acl_block_rate"])) + 0.15 * lat_eff + 0.15 * tok_eff
        r["lat_efficiency"] = round(lat_eff, 4)
        r["tok_efficiency"] = round(tok_eff, 4)
        r["composite_score"] = round(score, 6)


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# M6 3-Way Knowledge Organization A/B Experiment Report (EDD v2.1)",
        "",
        f"- **Winning Default Strategy**: `{report['winning_strategy']}`",
        f"- **Evaluated Question Count**: `{report['question_count']}` (JA/EN full golden set)",
        f"- **Scoring Formula**: `0.45 × pass_rate + 0.25 × (combined_doc_recall_27 × acl_block_rate) + 0.15 × latency_eff + 0.15 × token_eff` (ACL leak = disqualified)",
        "",
        "## 4-Dimensional Comparison (60 Questions, Apples-to-Apples Warm Cache)",
        "",
        "| Strategy | Pass Rate | JA / EN | M3 Recall@5 | Doc Recall (27) | ACL Block | Avg / p95 Latency (ms) | Total Tokens | Retrieval Tokens | Composite Score | Cache Hit % |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report["strategies"]:
        tag = f"**`{s['strategy']}`** ★" if s["strategy"] == report["winning_strategy"] else f"`{s['strategy']}`"
        lines.append(
            f"| {tag} | {s['pass_rate']*100:.2f}% | "
            f"{s['ja_pass_rate']*100:.1f}% / {s['en_pass_rate']*100:.1f}% | "
            f"{s['m3_recall_at_5']*100:.2f}% | "
            f"{s['combined_doc_recall_27']*100:.2f}% | "
            f"{s['acl_block_rate']*100:.0f}% | "
            f"{s['avg_latency_ms']:.1f} / {s['p95_latency_ms']} | "
            f"{s['total_tokens']:,} | {s['total_retrieval_tokens']:,} | "
            f"{s['composite_score']:.4f} | {s['cache_hit_rate']*100:.1f}% |"
        )

    if report.get("milestone_history"):
        lines.extend(
            [
                "",
                "## Cross-Milestone Progression (`eval_runs`)",
                "",
                "| Milestone | Eval Rows | Avg Pass Rate | Avg Latency (ms) | Avg Tokens |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in report["milestone_history"]:
            lines.append(
                f"| `{m['milestone']}` | {m['rows']} | {m['avg_pass_rate']*100:.2f}% | "
                f"{m['avg_latency_ms']:.1f} | {m['avg_tokens']:.1f} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_m6_ab_experiment(
    strategies: tuple[str, ...] = SUPPORTED_STRATEGIES,
    update_default_routing: bool = True,
    sync_dataset: bool = False,
) -> dict[str, Any]:
    # 1. Ensure both Tree Index and LLM Wiki are compiled & up to date
    tree_rep = TreeIndexBuilder().build_or_sync(from_qdrant=True)
    wiki_rep = WikiCompiler().compile_wiki(from_qdrant=True)

    obs = ObservabilityManager()
    router = RetrievalRouter(observability=obs)

    by_strategy: dict[str, dict[str, Any]] = {}
    for strategy in strategies:
        acl_res = run_acl_audit(router, strategy)
        summary = run_eval(
            stage="M2,M3,M4",
            strategy_tag=f"m6_ab_{strategy}",
            sync_dataset=sync_dataset,
            milestone_label="M6",
            retrieval_strategy=strategy,
        )
        # Ensure apples-to-apples warm-cache timing when initial run had any cold misses
        if summary["overall_cache_stats"]["hit_rate"] < 1.0:
            summary = run_eval(
                stage="M2,M3,M4",
                strategy_tag=f"m6_ab_{strategy}_warm",
                sync_dataset=False,
                milestone_label="M6",
                retrieval_strategy=strategy,
            )

        by_strategy[strategy] = {
            "strategy": strategy,
            "run_batch_id": summary["run_batch_id"],
            "total_questions": int(summary["total_questions"]),
            "passed_questions": int(summary["passed_questions"]),
            "pass_rate": float(summary["pass_rate"]),
            "ja_pass_rate": float(summary["ja_pass_rate"]),
            "en_pass_rate": float(summary["en_pass_rate"]),
            "doc_question_count": int(summary.get("doc_question_count") or 0),
            "doc_pass_rate": float(summary.get("doc_pass_rate") or 0.0),
            "m3_recall_at_5": float(summary.get("avg_recall_at_5") or 0.0),
            "combined_doc_recall_27": float(summary.get("avg_doc_recall_all") or 0.0),
            "avg_fact_hit_rate": float(summary.get("avg_fact_hit_rate") or 0.0),
            "acl_block_rate": float(acl_res["acl_block_rate"]),
            "acl_exec_positive_ok": bool(acl_res["exec_positive_ok"]),
            "acl_leaks": list(acl_res["leaks"]),
            "avg_latency_ms": float(summary["avg_latency_ms"]),
            "p50_latency_ms": int(summary["p50_latency_ms"]),
            "p95_latency_ms": int(summary["p95_latency_ms"]),
            "total_tokens": int(summary["total_tokens"]),
            "avg_tokens_per_question": float(summary["avg_tokens_per_question"]),
            "total_retrieval_tokens": int(summary.get("total_retrieval_tokens") or 0),
            "cache_hit_rate": float(summary["overall_cache_stats"]["hit_rate"]),
            "gemini_api_calls": int(summary["llm_stats"]["gemini_api_calls"]),
            "bq_queries_executed": int(summary["bq_stats"]["bq_queries_executed"]),
        }

    _compute_composite_scores(by_strategy)
    ranked = sorted(
        by_strategy.values(),
        key=lambda r: (-float(r["composite_score"]), -float(r["pass_rate"]), float(r["avg_latency_ms"])),
    )
    winner = ranked[0]["strategy"]

    milestone_history = _fetch_milestone_history()
    report: dict[str, Any] = {
        "winning_strategy": winner,
        "question_count": ranked[0]["total_questions"],
        "tree_index_build": tree_rep.to_dict(),
        "wiki_compile": wiki_rep.to_dict(),
        "strategies": ranked,
        "by_strategy": by_strategy,
        "milestone_history": milestone_history,
    }

    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT_MD_PATH.write_text(_render_markdown_report(report), encoding="utf-8")

    if update_default_routing:
        save_default_strategy(
            winner,
            metadata={
                "source": "m6_ab_experiment",
                "composite_score": ranked[0]["composite_score"],
                "pass_rate": ranked[0]["pass_rate"],
                "combined_doc_recall_27": ranked[0]["combined_doc_recall_27"],
                "acl_block_rate": ranked[0]["acl_block_rate"],
                "avg_latency_ms": ranked[0]["avg_latency_ms"],
                "total_tokens": ranked[0]["total_tokens"],
            },
            config_path=DEFAULT_STRATEGY_CONFIG_PATH,
        )

    # Log Langfuse summary trace
    with obs.trace_span(
        name="m6_ab_comparison_summary",
        input={"strategies": list(strategies), "question_count": ranked[0]["total_questions"]},
        metadata={"winning_strategy": winner, "milestone": "M6"},
        user_id="eval-m6-ab",
        tags=["M6", "ab_experiment", winner],
    ) as span:
        trace_id = obs.get_current_trace_id()
        if span is not None:
            span.update(output={"winning_strategy": winner, "ranking": [r["strategy"] for r in ranked]})
        if trace_id:
            for r in ranked:
                st = r["strategy"]
                obs.score_trace(trace_id, f"m6_{st}_composite", float(r["composite_score"]))
                obs.score_trace(trace_id, f"m6_{st}_pass_rate", float(r["pass_rate"]))
                obs.score_trace(trace_id, f"m6_{st}_doc_recall", float(r["combined_doc_recall_27"]))
                obs.score_trace(trace_id, f"m6_{st}_acl_block", float(r["acl_block_rate"]))
    obs.flush()
    return report


def main() -> None:
    report = run_m6_ab_experiment()
    print(_render_markdown_report(report))

    winner_row = report["by_strategy"][report["winning_strategy"]]
    ok = (
        len(report["strategies"]) == 3
        and all(r["total_questions"] == 60 for r in report["strategies"])
        and all(r["acl_block_rate"] == 1.0 for r in report["strategies"])
        and winner_row["pass_rate"] >= 0.85
        and winner_row["cache_hit_rate"] == 1.0
        and winner_row["gemini_api_calls"] == 0
        and winner_row["bq_queries_executed"] == 0
    )
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
