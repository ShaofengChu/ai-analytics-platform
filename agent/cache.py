"""Deterministic PostgreSQL Execution Cache (EDD v2.1).

Provides SHA-256 content-addressed caching backed by the PostgreSQL
`execution_cache` table for LLM generations, embeddings, BigQuery SQL,
MetricFlow queries, and real-time window queries.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import threading
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import psycopg
from psycopg_pool import ConnectionPool


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    by_namespace: dict[str, dict[str, int]] = field(default_factory=dict)

    def record(self, namespace: str, hit: bool) -> None:
        if hit:
            self.hits += 1
        else:
            self.misses += 1
        bucket = self.by_namespace.setdefault(namespace, {"hits": 0, "misses": 0})
        if hit:
            bucket["hits"] += 1
        else:
            bucket["misses"] += 1

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return (self.hits / self.total) if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total": self.total,
            "hit_rate": round(self.hit_rate, 6),
            "by_namespace": {k: dict(v) for k, v in self.by_namespace.items()},
        }


class PostgresExecutionCache:
    """Thread-safe PostgreSQL-backed deterministic cache."""

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        dbname: Optional[str] = None,
        connect_timeout: int = 5,
    ) -> None:
        resolved_host = host or os.getenv("POSTGRES_HOST", "127.0.0.1")
        if resolved_host == "localhost":
            resolved_host = "127.0.0.1"
        self._conninfo = {
            "host": resolved_host,
            "port": int(port if port is not None else os.getenv("POSTGRES_PORT", "5432")),
            "user": user or os.getenv("POSTGRES_USER", "ai_analytics"),
            "password": password or os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
            "dbname": dbname or os.getenv("POSTGRES_DB", "ai_analytics"),
            "connect_timeout": connect_timeout,
        }
        self._lock = threading.Lock()
        self._stats = CacheStats()
        self._pool: Optional[ConnectionPool] = None
        self._pool_lock = threading.Lock()
        _self_ref = weakref.ref(self)

        def _cleanup() -> None:
            inst = _self_ref()
            if inst is not None:
                inst.close()

        atexit.register(_cleanup)

    def _get_pool(self) -> ConnectionPool:
        if self._pool is None:
            with self._pool_lock:
                if self._pool is None:
                    self._pool = ConnectionPool(
                        conninfo=psycopg.conninfo.make_conninfo(**self._conninfo),
                        min_size=1,
                        max_size=4,
                        open=True,
                    )
        return self._pool

    def close(self) -> None:
        with self._pool_lock:
            if self._pool is not None:
                try:
                    self._pool.close()
                except Exception:
                    pass
                self._pool = None

    @staticmethod
    def compute_key(namespace: str, payload: Any) -> str:
        raw = f"{namespace}:{_canonical_json(payload)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection[Any]]:
        with self._get_pool().connection() as conn:
            yield conn

    def get(self, namespace: str, cache_key: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT response_json
                    FROM execution_cache
                    WHERE cache_key = %s AND namespace = %s
                    """,
                    (cache_key, namespace),
                )
                row = cur.fetchone()
        hit = row is not None
        with self._lock:
            self._stats.record(namespace, hit)
        if not hit:
            return None
        val = row[0]
        if isinstance(val, str):
            return json.loads(val)
        return val

    def set(
        self,
        namespace: str,
        cache_key: str,
        model_or_target: str,
        response_json: dict[str, Any],
        bytes_billed: int = 0,
        tokens_saved: int = 0,
    ) -> None:
        serialized = json.dumps(response_json, ensure_ascii=False, default=str)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO execution_cache (
                        cache_key, namespace, model_or_target, response_json, bytes_billed, tokens_saved
                    )
                    VALUES (%s, %s, %s, %s::jsonb, %s, %s)
                    ON CONFLICT (cache_key) DO UPDATE SET
                        namespace = EXCLUDED.namespace,
                        model_or_target = EXCLUDED.model_or_target,
                        response_json = EXCLUDED.response_json,
                        bytes_billed = EXCLUDED.bytes_billed,
                        tokens_saved = EXCLUDED.tokens_saved,
                        created_at = NOW()
                    """,
                    (cache_key, namespace, model_or_target, serialized, int(bytes_billed), int(tokens_saved)),
                )
            conn.commit()

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return self._stats.to_dict()

    def reset_stats(self) -> None:
        with self._lock:
            self._stats = CacheStats()
