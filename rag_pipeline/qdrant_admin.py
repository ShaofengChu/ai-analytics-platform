"""Qdrant Collection Administration & Payload Index Management (EDD v2.1).

Manages two production collections:
1. `business_docs_ja_en`: Dense (1536, Cosine, INT8 Scalar Quantization) +
   Sparse BM25 (`Modifier.IDF`) + 9 payload indexes including `acl_roles`.
2. `verified_queries_vec`: Dense (1536, Cosine) + Sparse BM25 (`Modifier.IDF`) +
   payload indexes for future verified few-shot SQL recall (M5).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse_bm25"
DENSE_DIM = 1536

DEFAULT_DOCS_COLLECTION = os.getenv("QDRANT_DOCS_COLLECTION", "business_docs_ja_en")
DEFAULT_VERIFIED_COLLECTION = os.getenv("QDRANT_VERIFIED_COLLECTION", "verified_queries_vec")

DOCS_PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "source_file": models.PayloadSchemaType.KEYWORD,
    "doc_path": models.PayloadSchemaType.KEYWORD,
    "section_path": models.PayloadSchemaType.TEXT,
    "page_number": models.PayloadSchemaType.INTEGER,
    "lang": models.PayloadSchemaType.KEYWORD,
    "acl_roles": models.PayloadSchemaType.KEYWORD,
    "doc_type": models.PayloadSchemaType.KEYWORD,
    "content_hash": models.PayloadSchemaType.KEYWORD,
    "ingested_at": models.PayloadSchemaType.KEYWORD,
}

VERIFIED_PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "query_id": models.PayloadSchemaType.KEYWORD,
    "lang": models.PayloadSchemaType.KEYWORD,
    "intent_type": models.PayloadSchemaType.KEYWORD,
}


class QdrantAdmin:
    """Idempotent Qdrant schema, quantization, and payload index manager."""

    def __init__(
        self,
        url: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        docs_collection: Optional[str] = None,
        verified_collection: Optional[str] = None,
        client: Optional[QdrantClient] = None,
    ) -> None:
        self.host = host or os.getenv("QDRANT_HOST", "127.0.0.1")
        if self.host == "localhost":
            self.host = "127.0.0.1"
        self.port = int(port if port is not None else os.getenv("QDRANT_PORT", "6333"))
        self.url = (url or f"http://{self.host}:{self.port}").rstrip("/").replace("://localhost:", "://127.0.0.1:")
        self.docs_collection = docs_collection or os.getenv("QDRANT_DOCS_COLLECTION", DEFAULT_DOCS_COLLECTION)
        self.verified_collection = verified_collection or os.getenv(
            "QDRANT_VERIFIED_COLLECTION", DEFAULT_VERIFIED_COLLECTION
        )
        self._client = client

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(url=self.url, timeout=30.0, check_compatibility=False)
        return self._client

    def _ensure_collection(
        self,
        name: str,
        payload_indexes: dict[str, models.PayloadSchemaType],
        use_quantization: bool = True,
    ) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if name not in existing:
            quant_cfg = (
                models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(
                        type=models.ScalarType.INT8,
                        quantile=0.99,
                        always_ram=True,
                    )
                )
                if use_quantization
                else None
            )
            self.client.create_collection(
                collection_name=name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=DENSE_DIM,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
                quantization_config=quant_cfg,
            )
            logger.info("Created Qdrant collection '%s' (dim=%d, quant=%s, sparse=IDF)", name, DENSE_DIM, use_quantization)

        info = self.client.get_collection(name)
        existing_schema = set((info.payload_schema or {}).keys())
        for field_name, field_type in payload_indexes.items():
            if field_name not in existing_schema:
                self.client.create_payload_index(
                    collection_name=name,
                    field_name=field_name,
                    field_schema=field_type,
                )

    def ensure_collections(self) -> None:
        """Create/verify both dual collections and all required payload indexes idempotently."""
        self._ensure_collection(self.docs_collection, DOCS_PAYLOAD_INDEXES, use_quantization=True)
        self._ensure_collection(self.verified_collection, VERIFIED_PAYLOAD_INDEXES, use_quantization=True)

    def get_collection_stats(self, collection_name: Optional[str] = None) -> dict[str, Any]:
        name = collection_name or self.docs_collection
        info = self.client.get_collection(name)
        vectors_cfg = info.config.params.vectors
        sparse_cfg = info.config.params.sparse_vectors
        quant_cfg = info.config.quantization_config
        return {
            "collection_name": name,
            "points_count": int(info.points_count or 0),
            "status": str(info.status),
            "dense_config": (
                {
                    "size": vectors_cfg[DENSE_VECTOR_NAME].size,
                    "distance": str(vectors_cfg[DENSE_VECTOR_NAME].distance),
                }
                if isinstance(vectors_cfg, dict) and DENSE_VECTOR_NAME in vectors_cfg
                else None
            ),
            "sparse_config": (
                {
                    "modifier": str(sparse_cfg[SPARSE_VECTOR_NAME].modifier),
                }
                if isinstance(sparse_cfg, dict) and SPARSE_VECTOR_NAME in sparse_cfg
                else None
            ),
            "quantization_enabled": quant_cfg is not None,
            "payload_indexes": sorted((info.payload_schema or {}).keys()),
        }

    def count_points_for_doc(self, doc_path: str, collection_name: Optional[str] = None) -> int:
        name = collection_name or self.docs_collection
        resp = self.client.count(
            collection_name=name,
            count_filter=models.Filter(
                must=[models.FieldCondition(key="doc_path", match=models.MatchValue(value=doc_path))]
            ),
            exact=True,
        )
        return int(resp.count or 0)

    def delete_points_for_doc(self, doc_path: str, collection_name: Optional[str] = None) -> None:
        name = collection_name or self.docs_collection
        self.client.delete(
            collection_name=name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="doc_path", match=models.MatchValue(value=doc_path))]
                )
            ),
            wait=True,
        )


if __name__ == "__main__":
    import json

    admin = QdrantAdmin()
    admin.ensure_collections()
    print(
        json.dumps(
            {
                "docs": admin.get_collection_stats(admin.docs_collection),
                "verified": admin.get_collection_stats(admin.verified_collection),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
