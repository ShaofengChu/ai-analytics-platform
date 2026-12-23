"""Real-Time Flink Window Metrics & Anomaly Alerts Service (EDD v2.1).

Reads PostgreSQL `rt_window_metrics` and `rt_anomaly_alerts` populated by
the M1.5 Apache Flink JDBC Sink. Uses the latest stream watermark when the
wall-clock window has no recent rows so offline/replayed demos remain accurate.
"""

from __future__ import annotations

import datetime
import os
import threading
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Optional

import psycopg

from agent.cache import PostgresExecutionCache


def _json_val(v: Any) -> Any:
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (datetime.datetime, datetime.date)):
        return v.isoformat()
    return v


@dataclass
class RealtimeQueryResult:
    window_metrics: list[dict[str, Any]]
    anomaly_alerts: list[dict[str, Any]]
    category: Optional[str]
    lookback_minutes: int
    reference_watermark_utc: Optional[str]
    window_mode: str
    cache_hit: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_metrics": self.window_metrics,
            "anomaly_alerts": self.anomaly_alerts,
            "metric_row_count": len(self.window_metrics),
            "alert_count": len(self.anomaly_alerts),
            "category": self.category,
            "lookback_minutes": self.lookback_minutes,
            "reference_watermark_utc": self.reference_watermark_utc,
            "window_mode": self.window_mode,
            "cache_hit": self.cache_hit,
        }


class RealtimeMetricsService:
    """Read-only cached query service over Flink PostgreSQL real-time tables."""

    def __init__(
        self,
        cache: Optional[PostgresExecutionCache] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        dbname: Optional[str] = None,
    ) -> None:
        self.cache = cache or PostgresExecutionCache()
        resolved_host = host or os.getenv("POSTGRES_HOST", "127.0.0.1")
        if resolved_host == "localhost":
            resolved_host = "127.0.0.1"
        self._conninfo = {
            "host": resolved_host,
            "port": int(port if port is not None else os.getenv("POSTGRES_PORT", "5432")),
            "user": user or os.getenv("POSTGRES_USER", "ai_analytics"),
            "password": password or os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
            "dbname": dbname or os.getenv("POSTGRES_DB", "ai_analytics"),
            "connect_timeout": 5,
        }
        self._lock = threading.Lock()
        self._cache_hits = 0
        self._cache_misses = 0

    def _connect(self) -> psycopg.Connection[Any]:
        return psycopg.connect(**self._conninfo)

    def _get_watermarks(self) -> tuple[Optional[datetime.datetime], Optional[datetime.datetime]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT MAX(window_end) FROM rt_window_metrics")
                max_win = cur.fetchone()[0]
                cur.execute("SELECT MAX(detected_at) FROM rt_anomaly_alerts")
                max_alert = cur.fetchone()[0]
        return max_win, max_alert

    def query_realtime_metrics(
        self,
        category: Optional[str] = None,
        lookback_minutes: int = 15,
        include_alerts: bool = True,
        severity: Optional[str] = None,
        status: Optional[str] = "OPEN",
    ) -> RealtimeQueryResult:
        lookback = max(1, int(lookback_minutes))
        max_win, max_alert = self._get_watermarks()
        wm_str = max_win.isoformat() if max_win else None
        alert_wm_str = max_alert.isoformat() if max_alert else None

        cache_key = PostgresExecutionCache.compute_key(
            "realtime_metrics",
            {
                "category": (category or "").strip(),
                "lookback_minutes": lookback,
                "include_alerts": bool(include_alerts),
                "severity": (severity or "").strip().upper(),
                "status": (status or "").strip().upper(),
                "watermark": wm_str,
                "alert_watermark": alert_wm_str,
            },
        )
        cached = self.cache.get("realtime_metrics", cache_key)
        if cached is not None:
            with self._lock:
                self._cache_hits += 1
            return RealtimeQueryResult(
                window_metrics=cached["window_metrics"],
                anomaly_alerts=cached["anomaly_alerts"],
                category=category,
                lookback_minutes=lookback,
                reference_watermark_utc=cached.get("reference_watermark_utc"),
                window_mode=cached.get("window_mode", "cached"),
                cache_hit=True,
            )

        with self._lock:
            self._cache_misses += 1

        window_mode = "live"
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        cutoff = now_utc - datetime.timedelta(minutes=lookback)
        if max_win is not None and max_win < cutoff:
            cutoff = max_win - datetime.timedelta(minutes=lookback)
            window_mode = "latest_watermark"

        metrics_rows: list[dict[str, Any]] = []
        alerts_rows: list[dict[str, Any]] = []

        with self._connect() as conn:
            with conn.cursor() as cur:
                clauses = ["window_end >= %s"]
                params: list[Any] = [cutoff]
                if category:
                    clauses.append("LOWER(product_category) = LOWER(%s)")
                    params.append(category.strip())

                where_sql = " AND ".join(clauses)
                cur.execute(
                    f"""
                    SELECT window_start, window_end, product_category,
                           order_count, return_count, gmv_usd, return_rate, updated_at
                    FROM rt_window_metrics
                    WHERE {where_sql}
                    ORDER BY window_end DESC, return_rate DESC, product_category ASC
                    LIMIT 50
                    """,
                    params,
                )
                cols = [d.name for d in cur.description]
                metrics_rows = [{c: _json_val(v) for c, v in zip(cols, row)} for row in cur.fetchall()]

                if include_alerts:
                    a_clauses = ["1=1"]
                    a_params: list[Any] = []
                    if category:
                        a_clauses.append("LOWER(dimension_key) = LOWER(%s)")
                        a_params.append(f"product_category={category.strip()}")
                    if severity:
                        a_clauses.append("UPPER(severity) = UPPER(%s)")
                        a_params.append(severity.strip())
                    if status:
                        a_clauses.append("UPPER(status) = UPPER(%s)")
                        a_params.append(status.strip())
                    a_where = " AND ".join(a_clauses)
                    cur.execute(
                        f"""
                        SELECT alert_id::text, detected_at, metric_name, dimension_key,
                               current_value, baseline_value, severity, status, agent_trace_id
                        FROM rt_anomaly_alerts
                        WHERE {a_where}
                        ORDER BY detected_at DESC
                        LIMIT 20
                        """,
                        a_params,
                    )
                    a_cols = [d.name for d in cur.description]
                    alerts_rows = [{c: _json_val(v) for c, v in zip(a_cols, row)} for row in cur.fetchall()]

        payload = {
            "window_metrics": metrics_rows,
            "anomaly_alerts": alerts_rows,
            "reference_watermark_utc": wm_str,
            "window_mode": window_mode,
        }
        self.cache.set(
            namespace="realtime_metrics",
            cache_key=cache_key,
            model_or_target="postgres:rt_window_metrics",
            response_json=payload,
        )

        return RealtimeQueryResult(
            window_metrics=metrics_rows,
            anomaly_alerts=alerts_rows,
            category=category,
            lookback_minutes=lookback,
            reference_watermark_utc=wm_str,
            window_mode=window_mode,
            cache_hit=False,
        )

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._cache_hits + self._cache_misses
            return {
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "cache_hit_rate": round((self._cache_hits / total) if total else 0.0, 6),
            }

    def reset_stats(self) -> None:
        with self._lock:
            self._cache_hits = 0
            self._cache_misses = 0

    def update_alert_status(
        self,
        alert_id: str,
        status: str,
        agent_trace_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Controlled status transition on PostgreSQL `rt_anomaly_alerts`.

        Should only be called when recording an attribution trace ID or after
        explicit human approval via the Verifier interrupt gate.
        """
        norm_status = (status or "").strip().upper()
        if norm_status not in {"OPEN", "INVESTIGATED", "RESOLVED"}:
            raise ValueError(f"Invalid alert status '{status}'. Expected OPEN, INVESTIGATED, or RESOLVED.")
        with self._connect() as conn:
            with conn.cursor() as cur:
                if agent_trace_id:
                    cur.execute(
                        """
                        UPDATE rt_anomaly_alerts
                        SET status = %s, agent_trace_id = %s
                        WHERE alert_id::text = %s
                        RETURNING alert_id::text, status, agent_trace_id
                        """,
                        (norm_status, str(agent_trace_id), str(alert_id)),
                    )
                else:
                    cur.execute(
                        """
                        UPDATE rt_anomaly_alerts
                        SET status = %s
                        WHERE alert_id::text = %s
                        RETURNING alert_id::text, status, agent_trace_id
                        """,
                        (norm_status, str(alert_id)),
                    )
                row = cur.fetchone()
            conn.commit()
        if row is None:
            return {"updated": False, "alert_id": str(alert_id), "status": norm_status, "agent_trace_id": agent_trace_id}
        return {"updated": True, "alert_id": row[0], "status": row[1], "agent_trace_id": row[2]}
