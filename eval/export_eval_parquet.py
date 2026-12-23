"""Export PostgreSQL `eval_runs` & Cache/Quota Watermark to Parquet for Power BI (EDD v2.1 - M8).

Outputs under `data/powerbi/`:
- `eval_runs.parquet`
- `milestone_summary.parquet`
- `quota_and_cache_summary.parquet`
- `export_manifest.json`
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import duckdb
import psycopg
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EXPORT_DIR = ROOT_DIR / "data" / "powerbi"
BQ_FREE_TIER_QUERY_BYTES = 1_099_511_627_776  # 1 TiB / month
BQ_FREE_TIER_WRITE_BYTES = 2_199_023_255_552  # 2 TiB / month (Storage Write API)

load_dotenv(ROOT_DIR / ".env")


def _pg_connect() -> psycopg.Connection[Any]:
    host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    if host == "localhost":
        host = "127.0.0.1"
    return psycopg.connect(
        host=host,
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        user=os.getenv("POSTGRES_USER", "ai_analytics"),
        password=os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
        dbname=os.getenv("POSTGRES_DB", "ai_analytics"),
        connect_timeout=5,
    )


def _milestone_order(m: str) -> int:
    s = (m or "").strip().upper()
    digits = "".join(ch for ch in s if ch.isdigit())
    return int(digits) if digits else 99


def export_eval_parquet(output_dir: Path = DEFAULT_EXPORT_DIR) -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with _pg_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT run_id, milestone, strategy_tag, question_id, lang, passed,
                       faithfulness_score, bq_bytes_scanned, cache_hit, total_tokens,
                       latency_ms, langfuse_trace_id, created_at
                FROM eval_runs
                ORDER BY created_at ASC
                """
            )
            eval_cols = [d.name for d in cur.description]
            eval_rows = cur.fetchall()

            cur.execute(
                """
                SELECT namespace,
                       COUNT(*) AS cached_entries,
                       COALESCE(SUM(tokens_saved), 0) AS total_tokens_saved,
                       COALESCE(SUM(bytes_billed), 0) AS total_bytes_recorded
                FROM execution_cache
                GROUP BY namespace
                ORDER BY namespace
                """
            )
            cache_cols = [d.name for d in cur.description]
            cache_rows = cur.fetchall()

    # Build enriched dicts using DuckDB -> Parquet
    eval_records: list[dict[str, Any]] = []
    for r in eval_rows:
        d = dict(zip(eval_cols, r))
        d["milestone_order"] = _milestone_order(str(d.get("milestone") or ""))
        d["passed_int"] = 1 if d.get("passed") else 0
        d["cache_hit_int"] = 1 if d.get("cache_hit") else 0
        d["bq_mb_scanned"] = round(float(d.get("bq_bytes_scanned") or 0) / (1024 * 1024), 6)
        d["created_at"] = d["created_at"].isoformat() if d.get("created_at") else None
        eval_records.append(d)

    con = duckdb.connect(":memory:")
    eval_parquet = out / "eval_runs.parquet"
    ms_parquet = out / "milestone_summary.parquet"
    quota_parquet = out / "quota_and_cache_summary.parquet"

    if eval_records:
        import pandas as pd

        df_eval = pd.DataFrame(eval_records)
        con.register("df_eval", df_eval)
        con.execute(f"COPY df_eval TO '{eval_parquet.as_posix()}' (FORMAT PARQUET)")

        con.execute(
            f"""
            COPY (
                SELECT
                    milestone,
                    MIN(milestone_order) AS milestone_order,
                    COUNT(*) AS eval_count,
                    ROUND(AVG(CAST(passed_int AS DOUBLE)), 6) AS pass_rate,
                    ROUND(AVG(CASE WHEN LOWER(lang) = 'ja' THEN CAST(passed_int AS DOUBLE) END), 6) AS ja_pass_rate,
                    ROUND(AVG(CASE WHEN LOWER(lang) = 'en' THEN CAST(passed_int AS DOUBLE) END), 6) AS en_pass_rate,
                    ROUND(AVG(CAST(COALESCE(faithfulness_score, 0.0) AS DOUBLE)), 6) AS avg_faithfulness,
                    ROUND(AVG(CAST(COALESCE(latency_ms, 0) AS DOUBLE)), 2) AS avg_latency_ms,
                    ROUND(QUANTILE_CONT(CAST(COALESCE(latency_ms, 0) AS DOUBLE), 0.95), 2) AS p95_latency_ms,
                    ROUND(AVG(CAST(COALESCE(total_tokens, 0) AS DOUBLE)), 2) AS avg_tokens,
                    ROUND(SUM(CAST(COALESCE(total_tokens, 0) AS BIGINT)), 0) AS total_tokens,
                    ROUND(AVG(CAST(cache_hit_int AS DOUBLE)), 6) AS cache_hit_rate,
                    SUM(CAST(COALESCE(bq_bytes_scanned, 0) AS BIGINT)) AS total_bq_bytes_scanned,
                    ROUND(SUM(CAST(COALESCE(bq_bytes_scanned, 0) AS DOUBLE)) / {BQ_FREE_TIER_QUERY_BYTES}.0 * 100.0, 6) AS bq_free_tier_usage_pct
                FROM df_eval
                GROUP BY milestone
                ORDER BY milestone_order, milestone
            ) TO '{ms_parquet.as_posix()}' (FORMAT PARQUET)
            """
        )
        milestones = [
            str(r[0])
            for r in con.execute(f"SELECT milestone FROM '{ms_parquet.as_posix()}' ORDER BY milestone_order").fetchall()
        ]
        total_bq_scanned = int(
            (con.execute("SELECT COALESCE(SUM(bq_bytes_scanned), 0) FROM df_eval").fetchall()[0][0]) or 0
        )
    else:
        import pandas as pd

        empty_eval = pd.DataFrame(
            columns=[
                "run_id", "milestone", "strategy_tag", "question_id", "lang", "passed",
                "faithfulness_score", "bq_bytes_scanned", "cache_hit", "total_tokens",
                "latency_ms", "langfuse_trace_id", "created_at", "milestone_order",
                "passed_int", "cache_hit_int", "bq_mb_scanned",
            ]
        )
        con.register("df_eval", empty_eval)
        con.execute(f"COPY df_eval TO '{eval_parquet.as_posix()}' (FORMAT PARQUET)")
        empty_ms = pd.DataFrame(
            columns=[
                "milestone", "milestone_order", "eval_count", "pass_rate", "ja_pass_rate",
                "en_pass_rate", "avg_faithfulness", "avg_latency_ms", "p95_latency_ms",
                "avg_tokens", "total_tokens", "cache_hit_rate", "total_bq_bytes_scanned",
                "bq_free_tier_usage_pct",
            ]
        )
        con.register("df_ms", empty_ms)
        con.execute(f"COPY df_ms TO '{ms_parquet.as_posix()}' (FORMAT PARQUET)")
        milestones = []
        total_bq_scanned = 0

    import pandas as pd

    quota_records: list[dict[str, Any]] = []
    for r in cache_rows:
        d = dict(zip(cache_cols, r))
        quota_records.append(
            {
                "category": "cache_namespace",
                "metric_key": str(d["namespace"]),
                "cached_entries": int(d["cached_entries"] or 0),
                "total_tokens_saved": int(d["total_tokens_saved"] or 0),
                "bytes_value": int(d["total_bytes_recorded"] or 0),
                "free_tier_limit_bytes": BQ_FREE_TIER_QUERY_BYTES,
                "free_tier_usage_pct": 0.0,
            }
        )
    quota_records.append(
        {
            "category": "bq_quota",
            "metric_key": "monthly_query_bytes_scanned",
            "cached_entries": len(eval_records),
            "total_tokens_saved": 0,
            "bytes_value": total_bq_scanned,
            "free_tier_limit_bytes": BQ_FREE_TIER_QUERY_BYTES,
            "free_tier_usage_pct": round(total_bq_scanned / BQ_FREE_TIER_QUERY_BYTES * 100.0, 6),
        }
    )
    quota_records.append(
        {
            "category": "bq_quota",
            "metric_key": "storage_write_api_free_tier",
            "cached_entries": 0,
            "total_tokens_saved": 0,
            "bytes_value": 0,
            "free_tier_limit_bytes": BQ_FREE_TIER_WRITE_BYTES,
            "free_tier_usage_pct": 0.0,
        }
    )
    con_q = duckdb.connect(":memory:")
    df_quota = pd.DataFrame(quota_records)
    con_q.register("df_quota", df_quota)
    con_q.execute(f"COPY df_quota TO '{quota_parquet.as_posix()}' (FORMAT PARQUET)")
    con_q.close()
    con.close()

    manifest = {
        "export_dir": out.as_posix(),
        "eval_runs_count": len(eval_records),
        "milestones_covered": milestones,
        "total_bq_bytes_scanned": total_bq_scanned,
        "bq_free_tier_usage_pct": round(total_bq_scanned / BQ_FREE_TIER_QUERY_BYTES * 100.0, 6),
        "files": {
            "eval_runs.parquet": eval_parquet.stat().st_size,
            "milestone_summary.parquet": ms_parquet.stat().st_size,
            "quota_and_cache_summary.parquet": quota_parquet.stat().st_size,
        },
    }
    (out / "export_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export eval_runs & cache/quota metrics to Parquet for Power BI.")
    parser.add_argument("--output-dir", default=str(DEFAULT_EXPORT_DIR), help="Target Parquet directory.")
    args = parser.parse_args()
    manifest = export_eval_parquet(Path(args.output_dir))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
