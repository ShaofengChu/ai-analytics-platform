"""M7 Benchmark: M6 (No Graph) vs M7 (Neo4j CE Ontology & Lineage Graph) (EDD v2.1).

1. Syncs dbt manifest, SQLGlot column lineage, Kafka/Flink streaming topology,
   Power BI TMDL, and `ontology.yml` into Neo4j CE.
2. Evaluates 10 JA/EN multi-hop lineage & ontology questions (`stage: M7`):
   - M6 baseline (`enable_lineage_graph=False`)
   - M7 Neo4j Graph Run 1 & Run 2 (`enable_lineage_graph=True`)
3. Logs summary trace to Langfuse and writes `eval/m7_lineage_report.{json,md}`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from agent.observability import ObservabilityManager
from context_engine.graph_neo4j import Neo4jLineageGraph
from eval.run_eval import run_eval

REPORT_JSON_PATH = ROOT_DIR / "eval" / "m7_lineage_report.json"
REPORT_MD_PATH = ROOT_DIR / "eval" / "m7_lineage_report.md"


def _compact(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_batch_id": summary["run_batch_id"],
        "strategy_tag": summary["strategy_tag"],
        "total_questions": int(summary["total_questions"]),
        "pass_rate": float(summary["pass_rate"]),
        "answer_pass_rate": float(summary.get("answer_pass_rate") or 0.0),
        "avg_answer_fact_hit_rate": float(summary.get("avg_answer_fact_hit_rate") or 0.0),
        "avg_tool_recall": float(summary.get("avg_tool_recall") or 0.0),
        "ja_pass_rate": float(summary["ja_pass_rate"]),
        "en_pass_rate": float(summary["en_pass_rate"]),
        "avg_latency_ms": float(summary["avg_latency_ms"]),
        "total_tokens": int(summary["total_tokens"]),
        "cache_hit_rate": float(summary["overall_cache_stats"]["hit_rate"]),
        "gemini_api_calls": int(summary["llm_stats"]["gemini_api_calls"]),
        "bq_queries_executed": int(summary["bq_stats"]["bq_queries_executed"]),
    }


def _render_md(report: dict[str, Any]) -> str:
    g = report["graph_sync"]
    m6 = report["m6_no_graph_baseline"]
    m7 = report["m7_neo4j_run2"]
    d = report["deltas"]
    return "\n".join(
        [
            "# M7 Neo4j CE Multi-Hop Lineage & Ontology Benchmark Report (EDD v2.1)",
            "",
            f"- **Graph Size**: `{g['nodes_total']}` nodes, `{g['edges_total']}` edges (`column_lineage={g['column_lineage_edges']}`, `streaming={g['streaming_edges']}`, `ontology={g['ontology_edges']}`)",
            "",
            "| Config | Tool+Fact Pass Rate | Answer Pass Rate | Avg Answer Fact Hit | Avg Tool Recall | Avg Latency (ms) | Total Tokens | Cache Hit % |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| `M6 (no graph)` | {m6['pass_rate']*100:.2f}% | {m6['answer_pass_rate']*100:.2f}% | {m6['avg_answer_fact_hit_rate']*100:.2f}% | {m6['avg_tool_recall']*100:.2f}% | {m6['avg_latency_ms']:.1f} | {m6['total_tokens']:,} | {m6['cache_hit_rate']*100:.1f}% |",
            f"| **`M7 (Neo4j CE)`** ★ | **{m7['pass_rate']*100:.2f}%** | **{m7['answer_pass_rate']*100:.2f}%** | **{m7['avg_answer_fact_hit_rate']*100:.2f}%** | **{m7['avg_tool_recall']*100:.2f}%** | {m7['avg_latency_ms']:.1f} | {m7['total_tokens']:,} | {m7['cache_hit_rate']*100:.1f}% |",
            "",
            "## Deltas (M7 vs M6)",
            f"- **Pass Rate Gain**: `{d['pass_rate_delta']*100:+.2f}%`",
            f"- **Answer Pass Rate Gain**: `{d['answer_pass_rate_delta']*100:+.2f}%`",
            f"- **Answer Fact Hit Gain**: `{d['answer_fact_hit_delta']*100:+.2f}%`",
            "",
        ]
    )


def run_m7_benchmark() -> dict[str, Any]:
    with Neo4jLineageGraph() as graph:
        sync_rep = graph.sync_all(clear=True)

    m6 = run_eval(
        stage="M7",
        strategy_tag="m6_no_graph_baseline",
        sync_dataset=False,
        enable_lineage_graph=False,
        enable_verified_few_shot=False,
        milestone_label="M6",
    )
    m7_r1 = run_eval(
        stage="M7",
        strategy_tag="m7_neo4j_run1",
        sync_dataset=False,
        enable_lineage_graph=True,
        enable_verified_few_shot=False,
        milestone_label="M7",
    )
    m7_r2 = run_eval(
        stage="M7",
        strategy_tag="m7_neo4j_run2",
        sync_dataset=False,
        enable_lineage_graph=True,
        enable_verified_few_shot=False,
        milestone_label="M7",
    )

    m6_c = _compact(m6)
    m7_1c = _compact(m7_r1)
    m7_2c = _compact(m7_r2)

    report = {
        "graph_sync": sync_rep.to_dict(),
        "m6_no_graph_baseline": m6_c,
        "m7_neo4j_run1": m7_1c,
        "m7_neo4j_run2": m7_2c,
        "deltas": {
            "pass_rate_delta": round(m7_2c["pass_rate"] - m6_c["pass_rate"], 6),
            "answer_pass_rate_delta": round(m7_2c["answer_pass_rate"] - m6_c["answer_pass_rate"], 6),
            "answer_fact_hit_delta": round(m7_2c["avg_answer_fact_hit_rate"] - m6_c["avg_answer_fact_hit_rate"], 6),
        },
    }
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT_MD_PATH.write_text(_render_md(report), encoding="utf-8")

    obs = ObservabilityManager()
    with obs.trace_span(
        name="m7_lineage_ab_summary",
        input={"question_count": m7_2c["total_questions"]},
        metadata={"milestone": "M7"},
        user_id="eval-m7",
        tags=["M7", "neo4j", "lineage"],
    ) as span:
        tid = obs.get_current_trace_id()
        if span is not None:
            span.update(output=report["deltas"])
        if tid:
            obs.score_trace(tid, "m7_pass_rate", m7_2c["pass_rate"])
            obs.score_trace(tid, "m6_answer_fact_hit", m6_c["avg_answer_fact_hit_rate"])
            obs.score_trace(tid, "m7_answer_fact_hit", m7_2c["avg_answer_fact_hit_rate"])
    obs.flush()
    return report


def main() -> None:
    report = run_m7_benchmark()
    print(_render_md(report))

    m6 = report["m6_no_graph_baseline"]
    m7 = report["m7_neo4j_run2"]
    ok = (
        m7["pass_rate"] >= 0.85
        and m7["answer_pass_rate"] > m6["answer_pass_rate"]
        and m7["avg_answer_fact_hit_rate"] > m6["avg_answer_fact_hit_rate"]
        and m7["cache_hit_rate"] == 1.0
        and m7["gemini_api_calls"] == 0
        and m7["bq_queries_executed"] == 0
    )
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
