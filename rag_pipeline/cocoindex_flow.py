"""CocoIndex v1.4 Declarative Incremental RAG Pipeline (EDD v2.1 - M3).

Pipeline:
  docs/raw_assets/ (*.pdf, *.docx, *.pptx, *.md)
    -> localfs.walk_dir (CocoIndex Rust incremental change detection)
    -> @coco.fn(memo=True) Docling layout/table/OCR parser + section-aware chunker
    -> SudachiPy JA/EN sparse BM25 vector (Modifier.IDF)
    -> GeminiGateway.embed_texts (agent/llm.py, 1536-dim, Postgres execution_cache)
    -> CocoIndex Qdrant CollectionTarget (incremental upsert + cascade orphan delete)
    -> PostgreSQL `rag_document_lineage` audit table
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import cocoindex as coco
import psycopg
from cocoindex.connectors import localfs, qdrant as coco_qdrant
from cocoindex.connectorkits import target as coco_target
from cocoindex.resources import schema as coco_schema
from cocoindex.resources.file import FileLike, PatternFilePathMatcher
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from agent.llm import GeminiGateway
from rag_pipeline.docling_parser import (
    DEFAULT_ASSETS_DIR,
    load_metadata_registry,
    parse_and_chunk,
)
from rag_pipeline.qdrant_admin import (
    DENSE_DIM,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    QdrantAdmin,
)
from rag_pipeline.tokenizer_ja_en import build_sparse_vector

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

logger = logging.getLogger(__name__)

DEFAULT_STATE_DIR = ROOT_DIR / "data" / "cocoindex_state"


class _FixedDenseVectorSchema:
    """CocoIndex VectorSchemaProvider for fixed 1536-dim Gemini embeddings."""

    def __init__(self, dim: int = DENSE_DIM) -> None:
        self._dim = dim

    async def __coco_vector_schema__(self) -> coco_schema.VectorSchema:
        import numpy as np

        return coco_schema.VectorSchema(size=self._dim, dtype=np.dtype(np.float32))


@dataclass
class SyncReport:
    source_dir: str
    collection_name: str
    files_discovered: int = 0
    files_processed: list[str] = field(default_factory=list)
    files_skipped: list[str] = field(default_factory=list)
    files_deleted: list[str] = field(default_factory=list)
    chunks_upserted: int = 0
    embedding_api_calls: int = 0
    embedding_cache_hits: int = 0
    embedding_calls_by_file: dict[str, int] = field(default_factory=dict)
    total_qdrant_points: int = 0
    elapsed_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_dir": self.source_dir,
            "collection_name": self.collection_name,
            "files_discovered": self.files_discovered,
            "files_processed": self.files_processed,
            "files_skipped": self.files_skipped,
            "files_deleted": self.files_deleted,
            "chunks_upserted": self.chunks_upserted,
            "embedding_api_calls": self.embedding_api_calls,
            "embedding_cache_hits": self.embedding_cache_hits,
            "embedding_calls_by_file": self.embedding_calls_by_file,
            "total_qdrant_points": self.total_qdrant_points,
            "elapsed_ms": self.elapsed_ms,
        }


def _pg_connect() -> psycopg.Connection[Any]:
    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        user=os.getenv("POSTGRES_USER", "ai_analytics"),
        password=os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
        dbname=os.getenv("POSTGRES_DB", "ai_analytics"),
        connect_timeout=5,
    )


def _ensure_lineage_table() -> None:
    with _pg_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_document_lineage (
                    doc_path TEXT PRIMARY KEY,
                    source_file TEXT NOT NULL,
                    file_sha256 TEXT NOT NULL,
                    lang VARCHAR(8) NOT NULL,
                    doc_type TEXT NOT NULL,
                    acl_roles TEXT[] NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    ingested_at TIMESTAMPTZ DEFAULT NOW()
                )
                """
            )
        conn.commit()


def _upsert_lineage(
    doc_path: str,
    source_file: str,
    file_sha256: str,
    lang: str,
    doc_type: str,
    acl_roles: list[str],
    chunk_count: int,
) -> None:
    with _pg_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rag_document_lineage (
                    doc_path, source_file, file_sha256, lang, doc_type, acl_roles, chunk_count, ingested_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (doc_path) DO UPDATE SET
                    source_file = EXCLUDED.source_file,
                    file_sha256 = EXCLUDED.file_sha256,
                    lang = EXCLUDED.lang,
                    doc_type = EXCLUDED.doc_type,
                    acl_roles = EXCLUDED.acl_roles,
                    chunk_count = EXCLUDED.chunk_count,
                    ingested_at = NOW()
                """,
                (doc_path, source_file, file_sha256, lang, doc_type, acl_roles, int(chunk_count)),
            )
        conn.commit()


def _reconcile_deleted_lineage(active_doc_paths: set[str]) -> list[str]:
    deleted: list[str] = []
    with _pg_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT doc_path FROM rag_document_lineage")
            existing = {row[0] for row in cur.fetchall()}
            removed = sorted(existing - active_doc_paths)
            for doc_path in removed:
                cur.execute("DELETE FROM rag_document_lineage WHERE doc_path = %s", (doc_path,))
                deleted.append(doc_path)
        conn.commit()
    return deleted


def _deterministic_point_id(doc_path: str, chunk_index: int, content_hash: str) -> str:
    """Deterministic UUIDv5 point ID for idempotent Qdrant upserts."""
    namespace = "00000000-0000-0000-0000-00000000m300".replace("m", "a")
    seed = f"{doc_path}::{chunk_index}::{content_hash}"
    import uuid

    return str(uuid.uuid5(uuid.UUID(namespace), seed))


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class _RuntimeState:
    source_dir: Path
    collection_name: str
    metadata_registry: dict[str, dict[str, Any]]
    gateway: GeminiGateway
    report: SyncReport
    update_lineage: bool = True
    lock: threading.Lock = field(default_factory=threading.Lock)


# Module-level CocoIndex context keys
QDRANT_CLIENT_KEY = coco.ContextKey[QdrantClient]("m3_rag_qdrant_client")
RUNTIME_STATE_KEY = coco.ContextKey[_RuntimeState]("m3_rag_runtime_state")


@coco.lifespan
async def _rag_lifespan(builder: coco.EnvironmentBuilder) -> AsyncIterator[None]:
    state = getattr(_rag_lifespan, "_active_state", None)
    if state is None:
        raise RuntimeError("RAG runtime state not initialized before CocoIndex lifespan.")
    qdrant_url = f"http://{os.getenv('QDRANT_HOST', 'localhost')}:{os.getenv('QDRANT_PORT', '6333')}"
    client = coco_qdrant.create_client(qdrant_url, prefer_grpc=False)
    builder.provide(QDRANT_CLIENT_KEY, client)
    builder.provide(RUNTIME_STATE_KEY, state)
    yield


@coco.fn(memo=True)
async def _process_document(
    file: FileLike,
    target: coco_qdrant.CollectionTarget[coco.ResolvedS],
) -> None:
    """Incrementally parse, chunk, embed (via GeminiGateway), and declare Qdrant points."""
    state = coco.use_context(RUNTIME_STATE_KEY)
    raw_path = Path(file.file_path.path)
    abs_path = raw_path.resolve() if raw_path.is_absolute() else (state.source_dir / raw_path).resolve()
    try:
        rel_path = abs_path.relative_to(state.source_dir).as_posix()
    except ValueError:
        rel_path = abs_path.name

    if not abs_path.exists() or abs_path.name.lower() == "index.md":
        return

    logger.info("CocoIndex processing changed document: %s", rel_path)
    file_hash = _file_sha256(abs_path)

    chunks = await asyncio.to_thread(
        parse_and_chunk,
        abs_path,
        state.source_dir,
        state.metadata_registry,
    )
    if not chunks:
        return

    chunk_texts = [c.text for c in chunks]
    def _embed_serialized() -> Any:
        with state.lock:
            return state.gateway.embed_texts(
                chunk_texts,
                "RETRIEVAL_DOCUMENT",
                DENSE_DIM,
            )

    embed_resp = await asyncio.to_thread(_embed_serialized)
    ingested_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

    for chunk, dense_vec in zip(chunks, embed_resp.embeddings):
        sp_indices, sp_values = build_sparse_vector(chunk.text)
        vector_payload: dict[str, Any] = {
            DENSE_VECTOR_NAME: dense_vec,
        }
        if sp_indices:
            vector_payload[SPARSE_VECTOR_NAME] = models.SparseVector(
                indices=sp_indices,
                values=sp_values,
            )

        point = coco_qdrant.PointStruct(
            id=_deterministic_point_id(chunk.doc_path, chunk.chunk_index, chunk.content_hash),
            vector=vector_payload,
            payload={
                "source_file": chunk.source_file,
                "doc_path": chunk.doc_path,
                "chunk_index": chunk.chunk_index,
                "section_path": chunk.section_path,
                "page_number": chunk.page_number,
                "lang": chunk.lang,
                "acl_roles": chunk.acl_roles,
                "doc_type": chunk.doc_type,
                "effective_date": chunk.effective_date,
                "is_table": chunk.is_table,
                "content_hash": chunk.content_hash,
                "file_sha256": file_hash,
                "ingested_at": ingested_at,
                "text": chunk.text,
            },
        )
        target.declare_point(point)

    if state.update_lineage:
        await asyncio.to_thread(
            _upsert_lineage,
            rel_path,
            abs_path.name,
            file_hash,
            chunks[0].lang,
            chunks[0].doc_type,
            chunks[0].acl_roles,
            len(chunks),
        )

    with state.lock:
        state.report.files_processed.append(rel_path)
        state.report.chunks_upserted += len(chunks)
        state.report.embedding_api_calls += embed_resp.cloud_api_calls
        state.report.embedding_cache_hits += embed_resp.cache_hits
        state.report.embedding_calls_by_file[rel_path] = embed_resp.cloud_api_calls


def _make_app_main(live: bool = False) -> Any:
    @coco.fn
    async def _rag_app_main(sourcedir: Path, collection_name: str) -> None:
        schema = await coco_qdrant.CollectionSchema.create(
            vectors={
                DENSE_VECTOR_NAME: coco_qdrant.QdrantVectorDef(
                    schema=_FixedDenseVectorSchema(DENSE_DIM),
                    distance="cosine",
                ),
                SPARSE_VECTOR_NAME: coco_qdrant.QdrantSparseVectorDef(modifier="idf"),
            }
        )
        target_collection = await coco_qdrant.mount_collection_target(
            QDRANT_CLIENT_KEY,
            collection_name=collection_name,
            schema=schema,
            managed_by=coco_target.ManagedBy.USER,
        )
        files = localfs.walk_dir(
            sourcedir,
            recursive=True,
            live=live,
            path_matcher=PatternFilePathMatcher(
                included_patterns=["**/*.pdf", "**/*.docx", "**/*.pptx", "**/*.md"],
                excluded_patterns=["index.md", "**/index.md"],
            ),
        )
        await coco.mount_each(_process_document, files.items(), target_collection)

    return _rag_app_main


def _discover_source_files(source_dir: Path) -> set[str]:
    exts = {".pdf", ".docx", ".pptx", ".md"}
    found: set[str] = set()
    for p in source_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts and p.name.lower() != "index.md":
            found.add(p.relative_to(source_dir).as_posix())
    return found


def sync_documents(
    source_dir: Optional[Path] = None,
    collection_name: Optional[str] = None,
    state_dir: Optional[Path] = None,
    live: bool = False,
    gateway: Optional[GeminiGateway] = None,
    app_name: Optional[str] = None,
    update_lineage: bool = True,
) -> SyncReport:
    """Run incremental CocoIndex RAG sync from `docs/raw_assets` into Qdrant."""
    t0 = time.perf_counter()
    src = Path(source_dir or DEFAULT_ASSETS_DIR).resolve()
    admin = QdrantAdmin(docs_collection=collection_name)
    admin.ensure_collections()
    _ensure_lineage_table()

    col_name = admin.docs_collection
    st_dir = Path(state_dir or os.getenv("COCOINDEX_STATE_DIR", str(DEFAULT_STATE_DIR))).resolve()
    st_dir.mkdir(parents=True, exist_ok=True)

    discovered = _discover_source_files(src)
    report = SyncReport(
        source_dir=str(src),
        collection_name=col_name,
        files_discovered=len(discovered),
    )

    gw = gateway or GeminiGateway()
    runtime_state = _RuntimeState(
        source_dir=src,
        collection_name=col_name,
        metadata_registry=load_metadata_registry(src / "assets_metadata.yaml"),
        gateway=gw,
        report=report,
        update_lineage=update_lineage,
    )
    provider = coco.ContextProvider()
    qdrant_url = f"http://{os.getenv('QDRANT_HOST', 'localhost')}:{os.getenv('QDRANT_PORT', '6333')}"
    qdrant_client = coco_qdrant.create_client(qdrant_url, prefer_grpc=False)
    provider.provide(QDRANT_CLIENT_KEY, qdrant_client)
    provider.provide(RUNTIME_STATE_KEY, runtime_state)

    resolved_app_name = app_name or f"m3_rag_sync_{hashlib.sha256(f'{src}:{col_name}'.encode()).hexdigest()[:8]}"
    env = coco.Environment(
        settings=coco.Settings(db_path=st_dir),
        context_provider=provider,
    )
    app = coco.App(
        coco.AppConfig(name=resolved_app_name, environment=env),
        _make_app_main(live=live),
        sourcedir=src,
        collection_name=col_name,
    )

    try:
        app.update_blocking(live=live) if live else app.update_blocking()
    except TypeError:
        app.update_blocking()
    finally:
        try:
            env.close()
        except Exception:
            pass

    if update_lineage:
        deleted_docs = _reconcile_deleted_lineage(discovered)
        report.files_deleted = deleted_docs
    processed_set = set(report.files_processed)
    report.files_skipped = sorted(discovered - processed_set)
    report.total_qdrant_points = admin.get_collection_stats(col_name)["points_count"]
    report.elapsed_ms = int((time.perf_counter() - t0) * 1000)

    logger.info(
        "CocoIndex sync complete: discovered=%d processed=%d skipped=%d deleted=%d "
        "chunks_upserted=%d embed_api_calls=%d total_qdrant_points=%d elapsed_ms=%d",
        report.files_discovered,
        len(report.files_processed),
        len(report.files_skipped),
        len(report.files_deleted),
        report.chunks_upserted,
        report.embedding_api_calls,
        report.total_qdrant_points,
        report.elapsed_ms,
    )
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run CocoIndex incremental RAG sync into Qdrant.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument("--collection", type=str, default=None)
    parser.add_argument("--state-dir", type=Path, default=None)
    parser.add_argument("--live", action="store_true", help="Enable CocoIndex live watch mode.")
    args = parser.parse_args()

    report = sync_documents(
        source_dir=args.source_dir,
        collection_name=args.collection,
        state_dir=args.state_dir,
        live=args.live,
    )
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
