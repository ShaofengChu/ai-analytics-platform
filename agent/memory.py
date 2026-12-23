"""PostgreSQL User Memory & Dual-Synced Verified Golden Queries (EDD v2.1 - M5).

Features:
- Long-term `user_memory` CRUD persisted in PostgreSQL 16 (singleton preferences
  and deduplicated confirmed definitions/notes).
- `verified_queries` closed-loop feedback dual-synced to PostgreSQL and Qdrant
  (`verified_queries_vec`, Dense 1536 + Sparse BM25 IDF).
- Mandatory `agent/guards.py` SQLGlot AST + certified catalog + RBAC validation
  both on write (`record_verified_query`) AND on recall (`recall_verified_queries`).
- Zero hardcoded physical BigQuery table names in this module.
"""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import math
import os
import re
import threading
import uuid
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

import psycopg
import yaml
from dotenv import load_dotenv
from psycopg_pool import ConnectionPool
from qdrant_client import models

from agent.guards import CertifiedCatalog, GuardrailError, validate_sql_query
from agent.llm import GeminiGateway
from agent.observability import ObservabilityManager
from rag_pipeline.qdrant_admin import (
    DENSE_DIM,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    QdrantAdmin,
)
from rag_pipeline.tokenizer_ja_en import build_sparse_vector

load_dotenv()
logger = logging.getLogger(__name__)

_SINGLETON_MEMORY_TYPES = frozenset({"lang_preference", "role_preference"})
_VERIFIED_QUERY_NAMESPACE = uuid.UUID("1f6b6c20-5e7a-4b11-9d2a-000000000005")
_RELATION_PLACEHOLDER_RE = re.compile(r"\{relation:([a-zA-Z0-9_]+)\}")


def _deterministic_query_id(question: str, lang: str) -> str:
    seed = f"{(lang or 'en').strip().lower()}::{(question or '').strip()}"
    return str(uuid.uuid5(_VERIFIED_QUERY_NAMESPACE, seed))


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    return (dot / denom) if denom > 0.0 else 0.0


def _sanitize_tool_plan(tool_plan: Optional[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for step in tool_plan or []:
        if not isinstance(step, dict) or not step.get("tool"):
            continue
        raw_args = step.get("args") or {}
        clean_args = {
            k: v
            for k, v in raw_args.items()
            if not str(k).startswith("_verified_")
        }
        cleaned.append({"tool": str(step["tool"]).strip(), "args": clean_args})
    return cleaned


@dataclass
class UserMemoryRecord:
    memory_id: str
    user_id: str
    memory_type: str
    content: str
    updated_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "user_id": self.user_id,
            "memory_type": self.memory_type,
            "content": self.content,
            "updated_at": self.updated_at,
        }


@dataclass
class VerifiedQueryRecord:
    query_id: str
    question: str
    lang: str
    intent_type: str
    canonical_sql: str
    metrics_used: list[str] = field(default_factory=list)
    verified_by: str = "human_review"
    qdrant_point_id: Optional[str] = None
    tool_plan: list[dict[str, Any]] = field(default_factory=list)
    dense_similarity: float = 0.0
    rrf_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "question": self.question,
            "lang": self.lang,
            "intent_type": self.intent_type,
            "canonical_sql": self.canonical_sql,
            "metrics_used": list(self.metrics_used),
            "verified_by": self.verified_by,
            "qdrant_point_id": self.qdrant_point_id,
            "tool_plan": list(self.tool_plan),
            "dense_similarity": round(float(self.dense_similarity), 6),
            "rrf_score": round(float(self.rrf_score), 6),
        }


@dataclass
class VerifiedRecallResult:
    query: str
    records: list[VerifiedQueryRecord] = field(default_factory=list)
    embed_cache_hit: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "records": [r.to_dict() for r in self.records],
            "embed_cache_hit": self.embed_cache_hit,
        }


class MemoryService:
    """Manages PostgreSQL user memory and dual-synced Postgres+Qdrant verified queries."""

    def __init__(
        self,
        catalog: Optional[CertifiedCatalog] = None,
        gateway: Optional[GeminiGateway] = None,
        qdrant_admin: Optional[QdrantAdmin] = None,
        observability: Optional[ObservabilityManager] = None,
        pg_conninfo: Optional[dict[str, Any]] = None,
        ensure_schema: bool = True,
    ) -> None:
        self.catalog = catalog or CertifiedCatalog.from_dbt_artifacts()
        self.observability = observability or ObservabilityManager()
        self.gateway = gateway or GeminiGateway(observability=self.observability)
        self.qdrant_admin = qdrant_admin or QdrantAdmin()
        default_host = os.getenv("POSTGRES_HOST", "127.0.0.1")
        if default_host == "localhost":
            default_host = "127.0.0.1"
        self._conninfo = dict(
            pg_conninfo
            or {
                "host": default_host,
                "port": int(os.getenv("POSTGRES_PORT", "5432")),
                "user": os.getenv("POSTGRES_USER", "ai_analytics"),
                "password": os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
                "dbname": os.getenv("POSTGRES_DB", "ai_analytics"),
                "connect_timeout": 5,
            }
        )
        self._pool: Optional[ConnectionPool] = None
        self._pool_lock = threading.Lock()
        self._has_verified_queries: Optional[bool] = None
        _self_ref = weakref.ref(self)

        def _cleanup() -> None:
            inst = _self_ref()
            if inst is not None:
                inst.close()

        atexit.register(_cleanup)
        if ensure_schema:
            self._ensure_schema()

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

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection[Any]]:
        with self._get_pool().connection() as conn:
            yield conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS verified_queries (
                        query_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        question TEXT NOT NULL,
                        lang VARCHAR(8) NOT NULL,
                        intent_type VARCHAR(32) NOT NULL,
                        canonical_sql TEXT NOT NULL,
                        metrics_used TEXT[],
                        verified_by TEXT,
                        qdrant_point_id UUID,
                        tool_plan_json JSONB,
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    )
                    """
                )
                cur.execute(
                    "ALTER TABLE verified_queries ADD COLUMN IF NOT EXISTS tool_plan_json JSONB"
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_verified_queries_lang_intent
                        ON verified_queries (lang, intent_type, created_at DESC)
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS user_memory (
                        memory_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        user_id TEXT NOT NULL,
                        memory_type VARCHAR(32) NOT NULL,
                        content TEXT NOT NULL,
                        updated_at TIMESTAMPTZ DEFAULT NOW()
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_user_memory_user_updated
                        ON user_memory (user_id, updated_at DESC)
                    """
                )
            conn.commit()
        self.qdrant_admin.ensure_collections()

    # ==========================================================================
    # User Memory API (PostgreSQL `user_memory`)
    # ==========================================================================
    def save_user_memory(
        self,
        user_id: str,
        memory_type: str,
        content: str,
    ) -> UserMemoryRecord:
        uid = (user_id or "").strip()
        mtype = (memory_type or "").strip().lower()
        text = (content or "").strip()
        if not uid or not mtype or not text:
            raise ValueError("user_id, memory_type, and content must all be non-empty.")

        with self._connect() as conn:
            with conn.cursor() as cur:
                if mtype in _SINGLETON_MEMORY_TYPES:
                    cur.execute(
                        """
                        SELECT memory_id::text
                        FROM user_memory
                        WHERE user_id = %s AND memory_type = %s
                        ORDER BY updated_at DESC
                        LIMIT 1
                        """,
                        (uid, mtype),
                    )
                    existing = cur.fetchone()
                    if existing:
                        cur.execute(
                            """
                            UPDATE user_memory
                            SET content = %s, updated_at = NOW()
                            WHERE memory_id = %s::uuid
                            RETURNING memory_id::text, updated_at
                            """,
                            (text, existing[0]),
                        )
                    else:
                        cur.execute(
                            """
                            INSERT INTO user_memory (user_id, memory_type, content, updated_at)
                            VALUES (%s, %s, %s, NOW())
                            RETURNING memory_id::text, updated_at
                            """,
                            (uid, mtype, text),
                        )
                else:
                    cur.execute(
                        """
                        SELECT memory_id::text
                        FROM user_memory
                        WHERE user_id = %s AND memory_type = %s AND content = %s
                        LIMIT 1
                        """,
                        (uid, mtype, text),
                    )
                    existing = cur.fetchone()
                    if existing:
                        cur.execute(
                            """
                            UPDATE user_memory
                            SET updated_at = NOW()
                            WHERE memory_id = %s::uuid
                            RETURNING memory_id::text, updated_at
                            """,
                            (existing[0],),
                        )
                    else:
                        cur.execute(
                            """
                            INSERT INTO user_memory (user_id, memory_type, content, updated_at)
                            VALUES (%s, %s, %s, NOW())
                            RETURNING memory_id::text, updated_at
                            """,
                            (uid, mtype, text),
                        )
                row = cur.fetchone()
            conn.commit()

        return UserMemoryRecord(
            memory_id=str(row[0]),
            user_id=uid,
            memory_type=mtype,
            content=text,
            updated_at=row[1].isoformat() if row[1] else None,
        )

    def get_user_memories(
        self,
        user_id: str,
        memory_type: Optional[str] = None,
        limit: int = 20,
    ) -> list[UserMemoryRecord]:
        uid = (user_id or "").strip()
        if not uid:
            return []
        clauses = ["user_id = %s"]
        params: list[Any] = [uid]
        if memory_type:
            clauses.append("memory_type = %s")
            params.append(memory_type.strip().lower())
        params.append(max(1, int(limit)))

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT memory_id::text, user_id, memory_type, content, updated_at
                    FROM user_memory
                    WHERE {' AND '.join(clauses)}
                    ORDER BY updated_at DESC, memory_type ASC, content ASC
                    LIMIT %s
                    """,
                    params,
                )
                rows = cur.fetchall()

        return [
            UserMemoryRecord(
                memory_id=str(r[0]),
                user_id=str(r[1]),
                memory_type=str(r[2]),
                content=str(r[3]),
                updated_at=r[4].isoformat() if r[4] else None,
            )
            for r in rows
        ]

    def delete_user_memories(
        self,
        user_id: str,
        memory_type: Optional[str] = None,
    ) -> int:
        uid = (user_id or "").strip()
        if not uid:
            return 0
        clauses = ["user_id = %s"]
        params: list[Any] = [uid]
        if memory_type:
            clauses.append("memory_type = %s")
            params.append(memory_type.strip().lower())

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM user_memory WHERE {' AND '.join(clauses)}",
                    params,
                )
                deleted = cur.rowcount or 0
            conn.commit()
        return int(deleted)

    @staticmethod
    def format_user_memories_for_prompt(records: list[UserMemoryRecord]) -> list[str]:
        """Deterministic prompt formatting without volatile timestamps."""
        ordered = sorted(records, key=lambda r: (r.memory_type, r.content))
        return [f"[{r.memory_type}] {r.content}" for r in ordered]

    # ==========================================================================
    # Verified Queries Closed-Loop API (Postgres + Qdrant `verified_queries_vec`)
    # ==========================================================================
    def _validate_plan_sql(self, tool_plan: list[dict[str, Any]], validation_role: str) -> None:
        for step in tool_plan:
            if step.get("tool") == "run_safe_sql":
                sql_txt = str((step.get("args") or {}).get("sql") or "")
                if sql_txt.strip():
                    validate_sql_query(
                        sql=sql_txt,
                        role=validation_role,
                        catalog=self.catalog,
                        allow_time_spine=True,
                    )

    def record_verified_query(
        self,
        question: str,
        lang: str,
        intent_type: str,
        canonical_sql: str,
        metrics_used: Optional[list[str]] = None,
        verified_by: str = "human_review",
        tool_plan: Optional[list[dict[str, Any]]] = None,
        validation_role: str = "exec",
    ) -> VerifiedQueryRecord:
        q_text = (question or "").strip()
        norm_lang = (lang or "en").strip().lower()
        norm_intent = (intent_type or "metric").strip().lower()
        sql_text = (canonical_sql or "").strip()
        metrics_list = [str(m).strip() for m in (metrics_used or []) if str(m).strip()]
        clean_plan = _sanitize_tool_plan(tool_plan)

        if not q_text or not sql_text:
            raise ValueError("Both question and canonical_sql must be non-empty.")

        # Mandatory guardrails before writing to either Postgres or Qdrant
        validate_sql_query(
            sql=sql_text,
            role=validation_role,
            catalog=self.catalog,
            allow_time_spine=True,
        )
        self._validate_plan_sql(clean_plan, validation_role=validation_role)

        query_id = _deterministic_query_id(q_text, norm_lang)
        embed_resp = self.gateway.embed_texts(
            [q_text],
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=DENSE_DIM,
        )
        dense_vec = embed_resp.embeddings[0]
        sparse_input = f"{q_text} {' '.join(metrics_list)}".strip()
        sp_indices, sp_values = build_sparse_vector(sparse_input)

        vector_payload: dict[str, Any] = {DENSE_VECTOR_NAME: dense_vec}
        if sp_indices:
            vector_payload[SPARSE_VECTOR_NAME] = models.SparseVector(
                indices=sp_indices,
                values=sp_values,
            )

        payload = {
            "query_id": query_id,
            "question": q_text,
            "lang": norm_lang,
            "intent_type": norm_intent,
            "canonical_sql": sql_text,
            "metrics_used": metrics_list,
            "verified_by": verified_by,
            "tool_plan": clean_plan,
        }

        self.qdrant_admin.client.upsert(
            collection_name=self.qdrant_admin.verified_collection,
            points=[models.PointStruct(id=query_id, vector=vector_payload, payload=payload)],
            wait=True,
        )

        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO verified_queries (
                            query_id, question, lang, intent_type, canonical_sql,
                            metrics_used, verified_by, qdrant_point_id, tool_plan_json, created_at
                        )
                        VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s::uuid, %s::jsonb, NOW())
                        ON CONFLICT (query_id) DO UPDATE SET
                            question = EXCLUDED.question,
                            lang = EXCLUDED.lang,
                            intent_type = EXCLUDED.intent_type,
                            canonical_sql = EXCLUDED.canonical_sql,
                            metrics_used = EXCLUDED.metrics_used,
                            verified_by = EXCLUDED.verified_by,
                            qdrant_point_id = EXCLUDED.qdrant_point_id,
                            tool_plan_json = EXCLUDED.tool_plan_json,
                            created_at = NOW()
                        """,
                        (
                            query_id,
                            q_text,
                            norm_lang,
                            norm_intent,
                            sql_text,
                            metrics_list,
                            verified_by,
                            query_id,
                            json.dumps(clean_plan, ensure_ascii=False),
                        ),
                    )
                conn.commit()
        except Exception:
            # Keep Postgres and Qdrant consistent on DB failure
            try:
                self.qdrant_admin.client.delete(
                    collection_name=self.qdrant_admin.verified_collection,
                    points_selector=models.PointIdsList(points=[query_id]),
                    wait=True,
                )
            except Exception as cleanup_exc:
                logger.warning("Qdrant rollback failed for %s: %s", query_id, cleanup_exc)
            raise

        self._has_verified_queries = True
        return VerifiedQueryRecord(
            query_id=query_id,
            question=q_text,
            lang=norm_lang,
            intent_type=norm_intent,
            canonical_sql=sql_text,
            metrics_used=metrics_list,
            verified_by=verified_by,
            qdrant_point_id=query_id,
            tool_plan=clean_plan,
        )

    def promote_workflow_result(
        self,
        state: dict[str, Any],
        verified_by: str = "analyst_review",
        validation_role: Optional[str] = None,
    ) -> VerifiedQueryRecord:
        question = str(state.get("question") or "").strip()
        lang = str(state.get("lang") or "en").strip().lower()
        intent_type = str(state.get("intent") or "metric").strip().lower()
        role = validation_role or str(state.get("role") or "exec")

        metric_results = state.get("metric_results") or []
        sql_results = state.get("sql_results") or []

        canonical_sql = ""
        metrics_used: list[str] = []
        if metric_results:
            canonical_sql = str(metric_results[0].get("compiled_sql") or "").strip()
            for mr in metric_results:
                for m in mr.get("metrics") or []:
                    if m not in metrics_used:
                        metrics_used.append(str(m))
        elif sql_results:
            canonical_sql = str(sql_results[0].get("sql") or "").strip()

        if not canonical_sql:
            raise ValueError("Workflow state contains no compiled metric SQL or safe SQL to promote.")

        return self.record_verified_query(
            question=question,
            lang=lang,
            intent_type=intent_type,
            canonical_sql=canonical_sql,
            metrics_used=metrics_used,
            verified_by=verified_by,
            tool_plan=state.get("tool_plan") or [],
            validation_role=role,
        )

    def delete_verified_query(self, query_id: str) -> bool:
        deleted = False
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM verified_queries WHERE query_id = %s::uuid",
                    (query_id,),
                )
                deleted = (cur.rowcount or 0) > 0
            conn.commit()
        self.qdrant_admin.client.delete(
            collection_name=self.qdrant_admin.verified_collection,
            points_selector=models.PointIdsList(points=[query_id]),
            wait=True,
        )
        self._has_verified_queries = None
        return deleted

    def list_verified_queries(
        self,
        lang: Optional[str] = None,
        limit: int = 100,
    ) -> list[VerifiedQueryRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if lang:
            clauses.append("lang = %s")
            params.append(lang.strip().lower())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT query_id::text, question, lang, intent_type, canonical_sql,
                           COALESCE(metrics_used, ARRAY[]::TEXT[]), COALESCE(verified_by, ''),
                           qdrant_point_id::text, COALESCE(tool_plan_json, '[]'::jsonb)
                    FROM verified_queries
                    {where_sql}
                    ORDER BY created_at DESC, query_id ASC
                    LIMIT %s
                    """,
                    params,
                )
                rows = cur.fetchall()

        records: list[VerifiedQueryRecord] = []
        for r in rows:
            plan_raw = r[8]
            plan = json.loads(plan_raw) if isinstance(plan_raw, str) else list(plan_raw or [])
            records.append(
                VerifiedQueryRecord(
                    query_id=str(r[0]),
                    question=str(r[1]),
                    lang=str(r[2]),
                    intent_type=str(r[3]),
                    canonical_sql=str(r[4]),
                    metrics_used=[str(m) for m in (r[5] or [])],
                    verified_by=str(r[6]),
                    qdrant_point_id=str(r[7]) if r[7] else None,
                    tool_plan=plan,
                )
            )
        return records

    def count_verified_queries(self) -> dict[str, int]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM verified_queries")
                pg_count = int(cur.fetchone()[0])
        qdrant_stats = self.qdrant_admin.get_collection_stats(self.qdrant_admin.verified_collection)
        return {
            "postgres_count": pg_count,
            "qdrant_count": int(qdrant_stats.get("points_count", 0)),
        }

    def recall_verified_queries(
        self,
        question: str,
        role: str = "analyst",
        top_k: int = 3,
        lang_filter: Optional[str] = None,
        intent_filter: Optional[str] = None,
        min_similarity: float = 0.55,
    ) -> VerifiedRecallResult:
        q_text = (question or "").strip()
        if not q_text or top_k <= 0:
            return VerifiedRecallResult(query=q_text, records=[], embed_cache_hit=True)

        if self._has_verified_queries is None:
            stats = self.qdrant_admin.get_collection_stats(self.qdrant_admin.verified_collection)
            self._has_verified_queries = int(stats.get("points_count", 0)) > 0
        if not self._has_verified_queries:
            return VerifiedRecallResult(query=q_text, records=[], embed_cache_hit=True)

        with self.observability.tool_span(
            name="recall_verified_queries",
            input={
                "question": q_text,
                "role": role,
                "top_k": top_k,
                "lang_filter": lang_filter,
                "intent_filter": intent_filter,
                "min_similarity": min_similarity,
            },
        ) as span:
            embed_resp = self.gateway.embed_texts(
                [q_text],
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=DENSE_DIM,
            )
            query_dense = embed_resp.embeddings[0]
            sp_indices, sp_values = build_sparse_vector(q_text)

            must_conds: list[models.Condition] = []
            if lang_filter:
                must_conds.append(
                    models.FieldCondition(
                        key="lang",
                        match=models.MatchValue(value=lang_filter.strip().lower()),
                    )
                )
            if intent_filter:
                must_conds.append(
                    models.FieldCondition(
                        key="intent_type",
                        match=models.MatchValue(value=intent_filter.strip().lower()),
                    )
                )
            q_filter = models.Filter(must=must_conds) if must_conds else None

            fetch_limit = max(top_k * 3, 10)
            prefetches: list[models.Prefetch] = [
                models.Prefetch(
                    query=query_dense,
                    using=DENSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=fetch_limit,
                )
            ]
            if sp_indices:
                prefetches.append(
                    models.Prefetch(
                        query=models.SparseVector(indices=sp_indices, values=sp_values),
                        using=SPARSE_VECTOR_NAME,
                        filter=q_filter,
                        limit=fetch_limit,
                    )
                )

            response = self.qdrant_admin.client.query_points(
                collection_name=self.qdrant_admin.verified_collection,
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=q_filter,
                limit=fetch_limit,
                with_payload=True,
                with_vectors=[DENSE_VECTOR_NAME],
            )

            sim_map: dict[str, tuple[float, float]] = {}
            candidate_ids: list[str] = []
            for pt in response.points:
                pl = pt.payload or {}
                qid = str(pl.get("query_id") or pt.id)
                pt_vec = None
                if isinstance(pt.vector, dict):
                    pt_vec = pt.vector.get(DENSE_VECTOR_NAME)
                elif isinstance(pt.vector, list):
                    pt_vec = pt.vector
                dense_sim = _cosine_similarity(query_dense, list(pt_vec or []))
                if dense_sim < min_similarity:
                    continue
                sim_map[qid] = (dense_sim, float(pt.score or 0.0))
                candidate_ids.append(qid)

            recalled: list[VerifiedQueryRecord] = []
            if candidate_ids:
                with self._connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT query_id::text, question, lang, intent_type, canonical_sql,
                                   COALESCE(metrics_used, ARRAY[]::TEXT[]), COALESCE(verified_by, ''),
                                   qdrant_point_id::text, COALESCE(tool_plan_json, '[]'::jsonb)
                            FROM verified_queries
                            WHERE query_id = ANY(%s::uuid[])
                            """,
                            (candidate_ids,),
                        )
                        rows = cur.fetchall()

                norm_role = (role or "analyst").strip().lower()
                # Sort candidates by similarity/RRF BEFORE validating SQL so we only validate up to top_k
                rows_sorted = sorted(
                    rows,
                    key=lambda r: (
                        -round(sim_map.get(str(r[0]), (0.0, 0.0))[0], 6),
                        -round(sim_map.get(str(r[0]), (0.0, 0.0))[1], 6),
                        str(r[0]),
                    ),
                )
                for r in rows_sorted:
                    if len(recalled) >= top_k:
                        break
                    qid = str(r[0])
                    canonical_sql = str(r[4])
                    plan_raw = r[8]
                    plan = json.loads(plan_raw) if isinstance(plan_raw, str) else list(plan_raw or [])
                    try:
                        validate_sql_query(
                            sql=canonical_sql,
                            role=norm_role,
                            catalog=self.catalog,
                            allow_time_spine=True,
                        )
                        self._validate_plan_sql(plan, validation_role=norm_role)
                    except GuardrailError as exc:
                        logger.debug("Skipping verified query %s for role '%s': %s", qid, norm_role, exc)
                        continue
                    dense_sim, rrf_score = sim_map.get(qid, (0.0, 0.0))
                    recalled.append(
                        VerifiedQueryRecord(
                            query_id=qid,
                            question=str(r[1]),
                            lang=str(r[2]),
                            intent_type=str(r[3]),
                            canonical_sql=canonical_sql,
                            metrics_used=[str(m) for m in (r[5] or [])],
                            verified_by=str(r[6]),
                            qdrant_point_id=str(r[7]) if r[7] else None,
                            tool_plan=plan,
                            dense_similarity=dense_sim,
                            rrf_score=rrf_score,
                        )
                    )

            final_records = recalled[:top_k]

            embed_hit = embed_resp.cache_hit_rate == 1.0
            if span is not None:
                span.update(
                    output={
                        "recalled_count": len(final_records),
                        "query_ids": [r.query_id for r in final_records],
                        "similarities": [round(r.dense_similarity, 4) for r in final_records],
                    },
                    metadata={"embed_cache_hit": embed_hit},
                )
            return VerifiedRecallResult(query=q_text, records=final_records, embed_cache_hit=embed_hit)

    @staticmethod
    def format_verified_queries_for_prompt(records: list[VerifiedQueryRecord]) -> list[str]:
        """Compact deterministic few-shot formatting without volatile timestamps."""
        lines: list[str] = []
        for r in records:
            metrics_str = ", ".join(r.metrics_used) if r.metrics_used else "sql"
            sql_one_line = " ".join(r.canonical_sql.split())
            if len(sql_one_line) > 360:
                sql_one_line = sql_one_line[:357] + "..."
            lines.append(
                f"[{r.lang}/{r.intent_type} | sim={r.dense_similarity:.2f}] "
                f"Q: {r.question} | Metrics: {metrics_str} | SQL: {sql_one_line}"
            )
        return lines

    def _resolve_relation_placeholders(self, text: str) -> str:
        def _replace(match: re.Match[str]) -> str:
            model_name = match.group(1)
            return self.catalog.resolve_relation(model_name)

        return _RELATION_PLACEHOLDER_RE.sub(_replace, text)

    def _resolve_plan_placeholders(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self._resolve_relation_placeholders(obj)
        if isinstance(obj, list):
            return [self._resolve_plan_placeholders(x) for x in obj]
        if isinstance(obj, dict):
            return {k: self._resolve_plan_placeholders(v) for k, v in obj.items()}
        return obj

    def seed_from_yaml(
        self,
        yaml_path: Path | str,
        mf_service: Any,
        verified_by: str = "m5_golden_seed",
    ) -> list[VerifiedQueryRecord]:
        path = Path(yaml_path)
        entries = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        seeded: list[VerifiedQueryRecord] = []

        for entry in entries:
            question = str(entry["question"])
            lang = str(entry["lang"])
            intent_type = str(entry["intent_type"])
            metrics_used = list(entry.get("metrics_used") or [])
            tool_plan = self._resolve_plan_placeholders(entry.get("tool_plan") or [])
            validation_role = str(entry.get("validation_role") or "exec")

            if entry.get("metricflow_spec"):
                spec = dict(entry["metricflow_spec"])
                canonical_sql = mf_service.explain_metric(
                    metrics=spec.get("metrics") or [],
                    group_by=spec.get("group_by") or None,
                    where=spec.get("where") or None,
                    start_time=spec.get("start_time"),
                    end_time=spec.get("end_time"),
                    order_by=spec.get("order_by") or None,
                    limit=spec.get("limit"),
                )
            elif entry.get("sql_template"):
                canonical_sql = self._resolve_relation_placeholders(str(entry["sql_template"]))
            else:
                raise ValueError(f"Seed entry '{question}' must provide metricflow_spec or sql_template.")

            rec = self.record_verified_query(
                question=question,
                lang=lang,
                intent_type=intent_type,
                canonical_sql=canonical_sql,
                metrics_used=metrics_used,
                verified_by=verified_by,
                tool_plan=tool_plan,
                validation_role=validation_role,
            )
            seeded.append(rec)

        return seeded


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage PostgreSQL user_memory and verified_queries (M5).")
    parser.add_argument("--seed", type=str, default=None, help="Seed verified queries from YAML file.")
    parser.add_argument("--list", action="store_true", help="List stored verified queries.")
    parser.add_argument("--stats", action="store_true", help="Show Postgres vs Qdrant counts.")
    parser.add_argument("--recall", type=str, default=None, help="Recall verified queries for a question.")
    parser.add_argument("--role", type=str, default="analyst", help="Caller role for recall RBAC check.")
    parser.add_argument("--top-k", type=int, default=3, help="Top-K results for recall.")
    args = parser.parse_args()

    svc = MemoryService()
    if args.seed:
        from agent.semantic import MetricFlowService

        mf = MetricFlowService(catalog=svc.catalog, cache=svc.gateway.cache)
        seeded = svc.seed_from_yaml(Path(args.seed), mf_service=mf)
        print(
            json.dumps(
                {
                    "seeded_count": len(seeded),
                    "counts": svc.count_verified_queries(),
                    "ids": [r.query_id for r in seeded],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.recall:
        res = svc.recall_verified_queries(args.recall, role=args.role, top_k=args.top_k)
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    elif args.list:
        recs = svc.list_verified_queries()
        print(json.dumps([r.to_dict() for r in recs], indent=2, ensure_ascii=False))
    elif args.stats:
        print(json.dumps(svc.count_verified_queries(), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(svc.count_verified_queries(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
