"""M5 Quantitative Benchmark: M4 Baseline vs M5 Verified Queries + Memory (EDD v2.1).

1. Seeds 10 JA/EN verified golden queries (`eval/verified_queries_seed_m5.yaml`) into
   PostgreSQL `verified_queries` and Qdrant `verified_queries_vec`.
2. Loads the recorded M4 milestone baseline from PostgreSQL `eval_runs` (when present).
3. Runs M4 live warm baseline (`enable_verified_few_shot=False, enable_memory=False`).
4. Runs M5 warm evaluation Run 1 & Run 2 (`enable_verified_few_shot=True, enable_memory=True`).
5. Saves comparison JSON to `eval/m5_comparison_report.json` and enforces DoD gates.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

import psycopg
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from agent.memory import MemoryService
from agent.semantic import MetricFlowService
from eval.run_eval import run_eval

SEED_YAML_PATH = ROOT_DIR / "eval" / "verified_queries_seed_m5.yaml"
REPORT_PATH = ROOT_DIR / "eval" / "m5_comparison_report.json"


def _compact_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    total_llm_tokens = sum(int(r.get("total_tokens") or 0) for r in (summary.get("results") or []))
    return {
        "run_batch_id": summary["run_batch_id"],
        "strategy_tag": summary["strategy_tag"],
        "pass_rate": summary["pass_rate"],
        "sql_first_pass_rate": summary.get("sql_first_pass_rate"),
        "total_sql_repairs": summary.get("total_sql_repairs", 0),
        "avg_latency_ms": summary["avg_latency_ms"],
        "p50_latency_ms": summary["p50_latency_ms"],
        "p95_latency_ms": summary["p95_latency_ms"],
        "total_llm_tokens": total_llm_tokens,
        "verified_query_hits": summary.get("verified_query_hits", 0),
        "verified_fast_path_hits": summary.get("verified_fast_path_hits", 0),
        "cache_hit_rate": summary["overall_cache_stats"]["hit_rate"],
        "gemini_api_calls": summary["llm_stats"]["gemini_api_calls"],
        "bq_queries_executed": summary["bq_stats"]["bq_queries_executed"],
        "tokens_saved": summary["llm_stats"]["tokens_saved"],
    }


def _fetch_recorded_m4_baseline() -> Optional[dict[str, Any]]:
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
                # Prefer the canonical warm M4 final milestone run
                cur.execute(
                    """
                    SELECT strategy_tag, COUNT(*), ROUND(AVG(latency_ms), 2),
                           ROUND(AVG(CASE WHEN passed THEN 1.0 ELSE 0.0 END), 6),
                           COALESCE(SUM(total_tokens), 0)
                    FROM eval_runs
                    WHERE milestone = 'M4'
                      AND strategy_tag IN ('m4_langgraph_final_run2', 'm4_langgraph_final_run1', 'm4_pytest_run2')
                    GROUP BY strategy_tag
                    ORDER BY CASE strategy_tag
                        WHEN 'm4_langgraph_final_run2' THEN 1
                        WHEN 'm4_langgraph_final_run1' THEN 2
                        WHEN 'm4_pytest_run2' THEN 3
                        ELSE 4
                    END
                    LIMIT 1
                    """
                )
                row = cur.fetchone()
                if row:
                    return {
                        "strategy_tag": str(row[0]),
                        "sample_count": int(row[1]),
                        "avg_latency_ms": float(row[2]),
                        "pass_rate": float(row[3]),
                        "total_llm_tokens": int(row[4]),
                    }
    except Exception:
        return None
    return None


def run_m5_benchmark(seed_path: Path = SEED_YAML_PATH) -> dict[str, Any]:
    mem = MemoryService()
    mf = MetricFlowService(catalog=mem.catalog, cache=mem.gateway.cache)
    seeded = mem.seed_from_yaml(seed_path, mf_service=mf)
    counts = mem.count_verified_queries()
    recorded_m4 = _fetch_recorded_m4_baseline()

    # Live warm M4 baseline (no verified query recall / fast-path)
    m4_warm = run_eval(
        stage="M4",
        strategy_tag="m4_baseline_no_vqr",
        sync_dataset=False,
        enable_verified_few_shot=False,
        enable_memory=False,
        milestone_label="M4",
    )

    # M5 with verified queries + memory (Run 1 warms new router/synth prompts)
    m5_run1 = run_eval(
        stage="M4",
        strategy_tag="m5_verified_run1",
        sync_dataset=False,
        enable_verified_few_shot=True,
        enable_memory=True,
        milestone_label="M5",
    )

    # M5 Run 2 (must achieve 100% cache hit & 0 cloud calls)
    m5_run2 = run_eval(
        stage="M4",
        strategy_tag="m5_verified_run2",
        sync_dataset=False,
        enable_verified_few_shot=True,
        enable_memory=True,
        milestone_label="M5",
    )

    m4_compact = _compact_metrics(m4_warm)
    m5_r1_compact = _compact_metrics(m5_run1)
    m5_r2_compact = _compact_metrics(m5_run2)

    recorded_m4_baseline = recorded_m4 or {
        "strategy_tag": m4_compact["strategy_tag"],
        "sample_count": len(m4_warm.get("results") or []),
        "avg_latency_ms": m4_compact["avg_latency_ms"],
        "pass_rate": m4_compact["pass_rate"],
        "total_llm_tokens": m4_compact["total_llm_tokens"],
    }

    m4_warm_avg = float(m4_compact["avg_latency_ms"])
    m4_rec_avg = float(recorded_m4_baseline["avg_latency_ms"])
    m5_avg = float(m5_r2_compact["avg_latency_ms"])

    lat_vs_warm_ms = round(m4_warm_avg - m5_avg, 2)
    lat_vs_warm_pct = round((lat_vs_warm_ms / m4_warm_avg * 100.0) if m4_warm_avg > 0 else 0.0, 2)
    lat_vs_rec_ms = round(m4_rec_avg - m5_avg, 2)
    lat_vs_rec_pct = round((lat_vs_rec_ms / m4_rec_avg * 100.0) if m4_rec_avg > 0 else 0.0, 2)

    m4_tokens = int(m4_compact["total_llm_tokens"])
    m5_tokens = int(m5_r2_compact["total_llm_tokens"])
    tokens_saved = m4_tokens - m5_tokens
    tokens_pct = round((tokens_saved / m4_tokens * 100.0) if m4_tokens > 0 else 0.0, 2)

    m4_fp = float(m4_compact.get("sql_first_pass_rate") or 0.0)
    m5_fp = float(m5_r2_compact.get("sql_first_pass_rate") or 0.0)

    report = {
        "seeded_verified_queries": len(seeded),
        "verified_store_counts": counts,
        "recorded_m4_baseline": recorded_m4_baseline,
        "m4_baseline": m4_compact,
        "m5_run1": m5_r1_compact,
        "m5_run2": m5_r2_compact,
        "deltas": {
            "pass_rate_delta": round(float(m5_r2_compact["pass_rate"]) - float(m4_compact["pass_rate"]), 6),
            "sql_first_pass_delta": round(m5_fp - m4_fp, 6),
            "total_tokens_saved": tokens_saved,
            "total_tokens_reduction_pct": tokens_pct,
            "latency_vs_recorded_m4_ms": lat_vs_rec_ms,
            "latency_vs_recorded_m4_pct": lat_vs_rec_pct,
            "latency_vs_warm_m4_ms": lat_vs_warm_ms,
            "latency_vs_warm_m4_pct": lat_vs_warm_pct,
            "verified_query_hits": int(m5_r2_compact.get("verified_query_hits") or 0),
            "verified_fast_path_hits": int(m5_r2_compact.get("verified_fast_path_hits") or 0),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    report = run_m5_benchmark()
    rec = report["recorded_m4_baseline"]
    m4 = report["m4_baseline"]
    m5 = report["m5_run2"]
    d = report["deltas"]

    print("=" * 76)
    print("M5 Benchmark Report: M4 Baseline vs M5 Verified Queries + Memory")
    print("=" * 76)
    print(
        f"Seeded Verified Queries     : {report['seeded_verified_queries']} "
        f"(PG={report['verified_store_counts']['postgres_count']}, "
        f"Qdrant={report['verified_store_counts']['qdrant_count']})"
    )
    print(
        f"Pass Rate                   : M4={m4['pass_rate']*100:.2f}% -> M5={m5['pass_rate']*100:.2f}% "
        f"(delta={d['pass_rate_delta']*100:+.2f}%)"
    )
    print(
        f"SQL 1st-Pass Rate           : M4={float(m4['sql_first_pass_rate'] or 0)*100:.2f}% -> "
        f"M5={float(m5['sql_first_pass_rate'] or 0)*100:.2f}% (delta={d['sql_first_pass_delta']*100:+.2f}%)"
    )
    print(
        f"Total LLM Tokens            : M4={m4['total_llm_tokens']:,} -> M5={m5['total_llm_tokens']:,} "
        f"(saved={d['total_tokens_saved']:+,} / {d['total_tokens_reduction_pct']:+.2f}%)"
    )
    print(
        f"Avg Latency vs Recorded M4  : M4({rec['strategy_tag']})={rec['avg_latency_ms']:.1f}ms -> "
        f"M5={m5['avg_latency_ms']:.1f}ms (saved={d['latency_vs_recorded_m4_ms']:+.1f}ms / "
        f"{d['latency_vs_recorded_m4_pct']:+.2f}%)"
    )
    print(
        f"Avg Latency vs Warm M4      : M4_warm={m4['avg_latency_ms']:.1f}ms -> "
        f"M5={m5['avg_latency_ms']:.1f}ms (diff={d['latency_vs_warm_m4_ms']:+.1f}ms / "
        f"{d['latency_vs_warm_m4_pct']:+.2f}%)"
    )
    print(
        f"Verified Query Hits         : {d['verified_query_hits']}/15 "
        f"(fast-path={d['verified_fast_path_hits']}/15)"
    )
    print(
        f"M5 Run 2 Cache Hit Rate     : {m5['cache_hit_rate']*100:.2f}% "
        f"(Gemini={m5['gemini_api_calls']}, BQ={m5['bq_queries_executed']})"
    )
    print("=" * 76)

    if (
        m5["pass_rate"] < 0.85
        or m5["pass_rate"] < m4["pass_rate"]
        or float(m5["sql_first_pass_rate"] or 0.0) < 0.93
        or float(m5["sql_first_pass_rate"] or 0.0) < float(m4["sql_first_pass_rate"] or 0.0)
        or d["verified_query_hits"] < 10
        or d["verified_fast_path_hits"] < 10
        or d["total_tokens_saved"] <= 0
        or d["latency_vs_recorded_m4_ms"] <= 0
        or m5["cache_hit_rate"] < 1.0
        or m5["gemini_api_calls"] > 0
        or m5["bq_queries_executed"] > 0
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
