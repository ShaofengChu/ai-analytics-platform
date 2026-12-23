"""Qdrant Hybrid Dense + Sparse BM25 + RRF + Pre-Filter ACL + Cached Rerank (EDD v2.1 - M3).

Retrieval flow:
1. Embed query via `GeminiGateway.embed_texts(task_type='RETRIEVAL_QUERY', dim=1536)`.
2. Build JA/EN sparse query vector via `rag_pipeline.tokenizer_ja_en.build_sparse_vector`.
3. Enforce MANDATORY Payload `acl_roles` pre-filter on BOTH prefetch branches AND outer query.
4. Execute a single Qdrant `query_points` call:
     Prefetch(dense Top-50, filter=acl) + Prefetch(sparse_bm25 Top-50, filter=acl)
     -> FusionQuery(fusion=Fusion.RRF) -> Top-15 candidates.
5. Optional cached Listwise Rerank via `GeminiGateway.generate(tier='fast', JSON)` -> Top-K.
6. Record Langfuse `tool_span("qdrant_hybrid_search")` with scores and citations.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from qdrant_client import QdrantClient, models

from agent.llm import GeminiGateway
from agent.observability import ObservabilityManager
from rag_pipeline.qdrant_admin import (
    DEFAULT_DOCS_COLLECTION,
    DENSE_DIM,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
)
from rag_pipeline.tokenizer_ja_en import build_sparse_vector

logger = logging.getLogger(__name__)

_RERANK_SYSTEM_PROMPT = """You are a precise bilingual (JA/EN) retrieval reranker.
Given a user query and numbered candidate chunks, rank the most relevant chunks first.
Return STRICT JSON only (no markdown fences):
{"ranked_ids": [0, 3, 1, ...]}
Include only valid integer candidate IDs from the input list, ordered from most relevant to least relevant."""


@dataclass
class RetrievedChunk:
    doc_path: str
    source_file: str
    section_path: str
    page_number: int
    lang: str
    doc_type: str
    acl_roles: list[str]
    is_table: bool
    rrf_score: float
    rerank_rank: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_path": self.doc_path,
            "source_file": self.source_file,
            "section_path": self.section_path,
            "page_number": self.page_number,
            "lang": self.lang,
            "doc_type": self.doc_type,
            "acl_roles": list(self.acl_roles),
            "is_table": self.is_table,
            "rrf_score": round(float(self.rrf_score), 6),
            "rerank_rank": self.rerank_rank,
            "text": self.text,
        }


@dataclass
class HybridSearchResult:
    query: str
    role: str
    strategy: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    candidate_count: int = 0
    rerank_applied: bool = False
    rerank_cache_hit: Optional[bool] = None
    embed_cache_hit: Optional[bool] = None
    llm_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "role": self.role,
            "strategy": self.strategy,
            "candidate_count": self.candidate_count,
            "rerank_applied": self.rerank_applied,
            "rerank_cache_hit": self.rerank_cache_hit,
            "embed_cache_hit": self.embed_cache_hit,
            "llm_tokens": self.llm_tokens,
            "chunks": [c.to_dict() for c in self.chunks],
        }


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


class QdrantHybridRetriever:
    """Production hybrid retriever over Qdrant with mandatory ACL pre-filtering."""

    def __init__(
        self,
        qdrant_url: Optional[str] = None,
        collection_name: Optional[str] = None,
        client: Optional[QdrantClient] = None,
        gateway: Optional[GeminiGateway] = None,
        observability: Optional[ObservabilityManager] = None,
    ) -> None:
        host = os.getenv("QDRANT_HOST", "127.0.0.1")
        if host == "localhost":
            host = "127.0.0.1"
        port = os.getenv("QDRANT_PORT", "6333")
        self.url = (qdrant_url or f"http://{host}:{port}").rstrip("/").replace("://localhost:", "://127.0.0.1:")
        self.collection_name = collection_name or os.getenv("QDRANT_DOCS_COLLECTION", DEFAULT_DOCS_COLLECTION)
        self._client = client
        self.observability = observability or ObservabilityManager()
        self.gateway = gateway or GeminiGateway(observability=self.observability)

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(url=self.url, timeout=30.0, check_compatibility=False)
        return self._client

    def _build_acl_filter(
        self,
        role: str,
        lang_filter: Optional[str] = None,
        doc_type_filter: Optional[str] = None,
    ) -> models.Filter:
        norm_role = (role or "").strip().lower()
        if not norm_role:
            raise ValueError("A non-empty `role` is required for ACL-filtered retrieval.")

        must_conditions: list[models.Condition] = [
            models.FieldCondition(
                key="acl_roles",
                match=models.MatchValue(value=norm_role),
            )
        ]
        if lang_filter:
            must_conditions.append(
                models.FieldCondition(
                    key="lang",
                    match=models.MatchValue(value=lang_filter.strip().lower()),
                )
            )
        if doc_type_filter:
            must_conditions.append(
                models.FieldCondition(
                    key="doc_type",
                    match=models.MatchValue(value=doc_type_filter.strip().lower()),
                )
            )
        return models.Filter(must=must_conditions)

    def _listwise_rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> tuple[list[RetrievedChunk], bool, int]:
        preview_items = []
        for idx, ch in enumerate(candidates):
            preview_items.append(
                {
                    "id": idx,
                    "doc_path": ch.doc_path,
                    "section": ch.section_path,
                    "page": ch.page_number,
                    "snippet": ch.text[:450],
                }
            )
        prompt = (
            f"Query: {query}\n\n"
            f"Candidates:\n{json.dumps(preview_items, ensure_ascii=False)}"
        )
        resp = self.gateway.generate(
            prompt=prompt,
            tier="fast",
            system_instruction=_RERANK_SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            trace_name="rag_listwise_rerank",
        )
        ranked: list[RetrievedChunk] = []
        seen: set[int] = set()
        try:
            payload = json.loads(_strip_json_fences(resp.text))
            for raw_id in payload.get("ranked_ids", []):
                cid = int(raw_id)
                if 0 <= cid < len(candidates) and cid not in seen:
                    seen.add(cid)
                    ranked.append(candidates[cid])
        except Exception as exc:
            logger.warning("Rerank JSON parse failed, falling back to RRF order: %s", exc)

        # Append any unranked candidates in original RRF order
        for idx, ch in enumerate(candidates):
            if idx not in seen:
                ranked.append(ch)

        final_chunks = ranked[:top_k]
        for rank_idx, ch in enumerate(final_chunks, start=1):
            ch.rerank_rank = rank_idx
        return final_chunks, resp.cache_hit, int(resp.total_tokens or 0)

    def search(
        self,
        query: str,
        role: str,
        top_k: int = 5,
        lang_filter: Optional[str] = None,
        doc_type_filter: Optional[str] = None,
        prefetch_limit: int = 50,
        rerank_candidates: int = 15,
        use_rerank: bool = True,
    ) -> HybridSearchResult:
        if not query or not query.strip():
            raise ValueError("Search query must be non-empty.")

        acl_filter = self._build_acl_filter(role=role, lang_filter=lang_filter, doc_type_filter=doc_type_filter)
        with self.observability.tool_span(
            name="qdrant_hybrid_search",
            input={
                "query": query,
                "role": role,
                "top_k": top_k,
                "lang_filter": lang_filter,
                "use_rerank": use_rerank,
            },
        ) as span:
            embed_resp = self.gateway.embed_texts(
                [query],
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=DENSE_DIM,
            )
            dense_query = embed_resp.embeddings[0]
            sp_indices, sp_values = build_sparse_vector(query)

            prefetches: list[models.Prefetch] = [
                models.Prefetch(
                    query=dense_query,
                    using=DENSE_VECTOR_NAME,
                    filter=acl_filter,
                    limit=prefetch_limit,
                )
            ]
            if sp_indices:
                prefetches.append(
                    models.Prefetch(
                        query=models.SparseVector(indices=sp_indices, values=sp_values),
                        using=SPARSE_VECTOR_NAME,
                        filter=acl_filter,
                        limit=prefetch_limit,
                    )
                )

            limit_fetch = max(top_k, rerank_candidates if use_rerank else top_k)
            response = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=acl_filter,
                limit=limit_fetch,
                with_payload=True,
            )

            candidates: list[RetrievedChunk] = []
            for rank_idx, pt in enumerate(response.points, start=1):
                pl = pt.payload or {}
                candidates.append(
                    RetrievedChunk(
                        doc_path=str(pl.get("doc_path", "")),
                        source_file=str(pl.get("source_file", "")),
                        section_path=str(pl.get("section_path", "Root")),
                        page_number=int(pl.get("page_number", 1)),
                        lang=str(pl.get("lang", "")),
                        doc_type=str(pl.get("doc_type", "")),
                        acl_roles=[str(r) for r in (pl.get("acl_roles") or [])],
                        is_table=bool(pl.get("is_table", False)),
                        rrf_score=float(pt.score or 0.0),
                        rerank_rank=rank_idx,
                        text=str(pl.get("text", "")),
                    )
                )

            # Deterministic tie-breaking when two chunks have identical RRF scores
            candidates.sort(key=lambda c: (-c.rrf_score, c.doc_path, c.section_path, c.page_number, c.text[:32]))
            for rank_idx, c in enumerate(candidates, start=1):
                c.rerank_rank = rank_idx

            rerank_applied = False
            rerank_cache_hit: Optional[bool] = None
            rerank_tokens = 0
            if use_rerank and len(candidates) > 1:
                try:
                    final_chunks, rerank_cache_hit, rerank_tokens = self._listwise_rerank(
                        query, candidates, top_k=top_k
                    )
                    rerank_applied = True
                except Exception as exc:
                    logger.warning("Rerank failed, keeping RRF ordering: %s", exc)
                    final_chunks = candidates[:top_k]
            else:
                final_chunks = candidates[:top_k]

            result = HybridSearchResult(
                query=query,
                role=role.strip().lower(),
                strategy="hybrid",
                chunks=final_chunks,
                candidate_count=len(candidates),
                rerank_applied=rerank_applied,
                rerank_cache_hit=rerank_cache_hit,
                embed_cache_hit=(embed_resp.cache_hit_rate == 1.0),
                llm_tokens=rerank_tokens,
            )
            if span is not None:
                span.update(
                    output={
                        "returned_count": len(final_chunks),
                        "candidate_count": len(candidates),
                        "citations": [
                            {
                                "doc_path": c.doc_path,
                                "section_path": c.section_path,
                                "page_number": c.page_number,
                                "rrf_score": round(c.rrf_score, 5),
                            }
                            for c in final_chunks
                        ],
                    },
                    metadata={
                        "rerank_applied": rerank_applied,
                        "rerank_cache_hit": rerank_cache_hit,
                        "embed_cache_hit": result.embed_cache_hit,
                    },
                )
            return result
