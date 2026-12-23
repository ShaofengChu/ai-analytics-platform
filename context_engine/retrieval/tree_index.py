"""Minimal Document Section Tree Index & Gemini Reasoning Retriever (EDD v2.1 - M6).

Reuses Docling-parsed structured section trees (from Qdrant `business_docs_ja_en`
payloads synced by CocoIndex, or directly via `rag_pipeline.docling_parser`).
Enforces STRICT pre-filter ACL before presenting any document title, heading, or
summary hint to the Gemini `fast` navigator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from agent.llm import GeminiGateway
from agent.observability import ObservabilityManager
from context_engine.retrieval.qdrant_hybrid import (
    HybridSearchResult,
    RetrievedChunk,
    _strip_json_fences,
)
from rag_pipeline.docling_parser import (
    DEFAULT_ASSETS_DIR,
    SUPPORTED_EXTENSIONS,
    load_metadata_registry,
    parse_and_chunk,
)
from rag_pipeline.qdrant_admin import QdrantAdmin
from rag_pipeline.tokenizer_ja_en import tokenize_ja_en

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_TREE_DIR = ROOT_DIR / "data" / "tree_index"
DEFAULT_TREE_INDEX_PATH = DEFAULT_TREE_DIR / "doc_tree.json"

_DOC_HEADER_RE = re.compile(r"^\[Document:[^\]]+\]\s*")

_TREE_NAV_SYSTEM_PROMPT = """You are a precise bilingual (Japanese / English) document tree navigator.
Given a user query and a compact hierarchical outline of authorized documents and sections,
select the Top-K section `node_id`s most likely to answer the query.
Support cross-lingual matching (Japanese query <-> English document and vice versa).
Return STRICT JSON only (no markdown fences):
{"selected_nodes": [{"node_id": "exact_node_id", "score": 0.95}, ...]}
Include ONLY valid `node_id` values copied verbatim from the outline, ordered from most relevant to least relevant."""


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _make_summary_hint(text: str, max_chars: int = 240) -> str:
    cleaned = _DOC_HEADER_RE.sub("", (text or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


@dataclass
class TreeBuildReport:
    source_dir: str
    index_path: str
    files_discovered: int = 0
    files_updated: list[str] = field(default_factory=list)
    files_skipped: list[str] = field(default_factory=list)
    files_deleted: list[str] = field(default_factory=list)
    total_nodes: int = 0
    elapsed_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_dir": self.source_dir,
            "index_path": self.index_path,
            "files_discovered": self.files_discovered,
            "files_updated": list(self.files_updated),
            "files_skipped": list(self.files_skipped),
            "files_deleted": list(self.files_deleted),
            "total_nodes": self.total_nodes,
            "elapsed_ms": self.elapsed_ms,
        }


def load_docling_docs_from_qdrant(
    source_dir: Path = DEFAULT_ASSETS_DIR,
    qdrant_admin: Optional[QdrantAdmin] = None,
) -> dict[str, dict[str, Any]]:
    """Scroll Docling-parsed chunks synced by CocoIndex into Qdrant `business_docs_ja_en`."""
    admin = qdrant_admin or QdrantAdmin()
    registry = load_metadata_registry(source_dir / "assets_metadata.yaml")
    grouped: dict[str, list[dict[str, Any]]] = {}
    offset = None
    while True:
        pts, next_offset = admin.client.scroll(
            collection_name=admin.docs_collection,
            limit=250,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for pt in pts:
            pl = dict(pt.payload or {})
            dp = str(pl.get("doc_path") or "").replace("\\", "/")
            if not dp or dp.lower().endswith("index.md"):
                continue
            grouped.setdefault(dp, []).append(pl)
        if next_offset is None or not pts:
            break
        offset = next_offset

    docs: dict[str, dict[str, Any]] = {}
    for dp in sorted(grouped.keys()):
        chunks = sorted(grouped[dp], key=lambda c: int(c.get("chunk_index", 0)))
        first = chunks[0]
        meta = registry.get(dp, {})
        title = str(meta.get("title") or first.get("source_file") or dp)
        file_sha = str(first.get("file_sha256") or "")
        if not file_sha:
            fp = source_dir / dp
            file_sha = _file_sha256(fp) if fp.exists() else ""
        nodes = [
            {
                "node_id": f"{dp}::{int(c.get('chunk_index', idx))}",
                "chunk_index": int(c.get("chunk_index", idx)),
                "section_path": str(c.get("section_path") or "Root"),
                "page_number": int(c.get("page_number") or 1),
                "is_table": bool(c.get("is_table", False)),
                "summary_hint": _make_summary_hint(str(c.get("text") or "")),
                "text": str(c.get("text") or ""),
            }
            for idx, c in enumerate(chunks)
        ]
        docs[dp] = {
            "doc_path": dp,
            "source_file": str(first.get("source_file") or Path(dp).name),
            "title": title,
            "lang": str(first.get("lang") or meta.get("lang") or "en"),
            "doc_type": str(first.get("doc_type") or meta.get("doc_type") or "general"),
            "acl_roles": [str(r).lower() for r in (first.get("acl_roles") or meta.get("acl_roles") or [])],
            "effective_date": str(first.get("effective_date") or meta.get("effective_date") or "2026-01-01"),
            "file_sha256": file_sha,
            "nodes": nodes,
        }
    return docs


class TreeIndexBuilder:
    """Incrementally builds/syncs `data/tree_index/doc_tree.json` from Docling outputs."""

    def __init__(self, index_path: Optional[Path | str] = None) -> None:
        self.index_path = Path(index_path or DEFAULT_TREE_INDEX_PATH)

    def build_or_sync(
        self,
        source_dir: Optional[Path | str] = None,
        index_path: Optional[Path | str] = None,
        from_qdrant: bool = True,
    ) -> TreeBuildReport:
        t0 = time.perf_counter()
        src = Path(source_dir or DEFAULT_ASSETS_DIR).resolve()
        out_path = Path(index_path or self.index_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        existing_docs: dict[str, dict[str, Any]] = {}
        if out_path.exists():
            try:
                existing_payload = json.loads(out_path.read_text(encoding="utf-8"))
                existing_docs = dict(existing_payload.get("documents") or {})
            except Exception:
                existing_docs = {}

        is_default_src = src == DEFAULT_ASSETS_DIR.resolve()
        report = TreeBuildReport(source_dir=str(src), index_path=str(out_path))
        new_docs: dict[str, dict[str, Any]] = {}

        qdrant_docs: dict[str, dict[str, Any]] = {}
        if from_qdrant and is_default_src:
            try:
                qdrant_docs = load_docling_docs_from_qdrant(source_dir=src)
            except Exception as exc:
                logger.warning("Qdrant scroll unavailable, falling back to Docling disk parse: %s", exc)
                qdrant_docs = {}

        if qdrant_docs:
            report.files_discovered = len(qdrant_docs)
            for dp, doc in sorted(qdrant_docs.items()):
                old = existing_docs.get(dp)
                if old and old.get("file_sha256") == doc["file_sha256"] and old.get("nodes"):
                    new_docs[dp] = old
                    report.files_skipped.append(dp)
                else:
                    new_docs[dp] = doc
                    report.files_updated.append(dp)
        else:
            registry = load_metadata_registry(src / "assets_metadata.yaml")
            files = sorted(
                p
                for p in src.rglob("*")
                if p.is_file()
                and p.suffix.lower() in SUPPORTED_EXTENSIONS
                and p.name.lower() != "index.md"
            )
            report.files_discovered = len(files)
            for fp in files:
                dp = fp.relative_to(src).as_posix()
                f_sha = _file_sha256(fp)
                old = existing_docs.get(dp)
                if old and old.get("file_sha256") == f_sha and old.get("nodes"):
                    new_docs[dp] = old
                    report.files_skipped.append(dp)
                    continue
                chunks = parse_and_chunk(fp, base_dir=src, metadata_registry=registry)
                if not chunks:
                    continue
                meta = registry.get(dp, {})
                first = chunks[0]
                nodes = [
                    {
                        "node_id": f"{dp}::{c.chunk_index}",
                        "chunk_index": c.chunk_index,
                        "section_path": c.section_path,
                        "page_number": c.page_number,
                        "is_table": c.is_table,
                        "summary_hint": _make_summary_hint(c.text),
                        "text": c.text,
                    }
                    for c in chunks
                ]
                new_docs[dp] = {
                    "doc_path": dp,
                    "source_file": first.source_file,
                    "title": str(meta.get("title") or first.source_file),
                    "lang": first.lang,
                    "doc_type": first.doc_type,
                    "acl_roles": list(first.acl_roles),
                    "effective_date": first.effective_date,
                    "file_sha256": f_sha,
                    "nodes": nodes,
                }
                report.files_updated.append(dp)

        report.files_deleted = sorted(set(existing_docs.keys()) - set(new_docs.keys()))
        report.total_nodes = sum(len(d.get("nodes") or []) for d in new_docs.values())

        payload = {
            "version": "m6_tree_index_v1",
            "source_dir": str(src),
            "document_count": len(new_docs),
            "total_nodes": report.total_nodes,
            "documents": {k: new_docs[k] for k in sorted(new_docs.keys())},
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        report.elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return report


class TreeIndexRetriever:
    """Navigates a Docling section tree using Gemini `fast` reasoning with pre-filter ACL."""

    def __init__(
        self,
        index_path: Optional[Path | str] = None,
        gateway: Optional[GeminiGateway] = None,
        observability: Optional[ObservabilityManager] = None,
        auto_build: bool = True,
    ) -> None:
        self.index_path = Path(index_path or DEFAULT_TREE_INDEX_PATH)
        self.observability = observability or ObservabilityManager()
        self.gateway = gateway or GeminiGateway(observability=self.observability)
        self.auto_build = auto_build
        self._cached_mtime: Optional[float] = None
        self._cached_docs: dict[str, dict[str, Any]] = {}

    def _load_docs(self) -> dict[str, dict[str, Any]]:
        if not self.index_path.exists():
            if not self.auto_build:
                raise FileNotFoundError(f"Tree index not found at {self.index_path}")
            TreeIndexBuilder(index_path=self.index_path).build_or_sync(from_qdrant=True)
        mtime = self.index_path.stat().st_mtime
        if self._cached_mtime != mtime or not self._cached_docs:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            self._cached_docs = dict(data.get("documents") or {})
            self._cached_mtime = mtime
        return self._cached_docs

    @staticmethod
    def _lexical_fallback(
        query: str,
        node_map: dict[str, tuple[dict[str, Any], dict[str, Any]]],
        top_k: int,
    ) -> list[tuple[str, float]]:
        q_tokens = set(tokenize_ja_en(query))
        scored: list[tuple[str, float]] = []
        for node_id, (doc, node) in node_map.items():
            hay = f"{doc.get('title', '')} {node.get('section_path', '')} {node.get('summary_hint', '')}"
            h_tokens = set(tokenize_ja_en(hay))
            overlap = len(q_tokens & h_tokens)
            score = (overlap / max(1, len(q_tokens))) if q_tokens else 0.0
            scored.append((node_id, round(score, 6)))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored[:top_k]

    def search(
        self,
        query: str,
        role: str,
        top_k: int = 5,
        lang_filter: Optional[str] = None,
        doc_type_filter: Optional[str] = None,
        use_rerank: bool = True,
    ) -> HybridSearchResult:
        if not query or not query.strip():
            raise ValueError("Search query must be non-empty.")
        norm_role = (role or "").strip().lower()
        if not norm_role:
            raise ValueError("A non-empty `role` is required for ACL-filtered tree retrieval.")

        docs = self._load_docs()
        allowed_outline: list[dict[str, Any]] = []
        node_map: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

        for dp in sorted(docs.keys()):
            doc = docs[dp]
            roles = [str(r).lower() for r in (doc.get("acl_roles") or [])]
            if norm_role not in roles:
                continue
            if lang_filter and str(doc.get("lang", "")).lower() != lang_filter.strip().lower():
                continue
            if doc_type_filter and str(doc.get("doc_type", "")).lower() != doc_type_filter.strip().lower():
                continue
            sec_outline = []
            for node in doc.get("nodes") or []:
                nid = str(node["node_id"])
                node_map[nid] = (doc, node)
                sec_outline.append(
                    {
                        "node_id": nid,
                        "section_path": node.get("section_path", "Root"),
                        "page_number": int(node.get("page_number", 1)),
                        "is_table": bool(node.get("is_table", False)),
                        "summary_hint": node.get("summary_hint", ""),
                    }
                )
            allowed_outline.append(
                {
                    "doc_path": dp,
                    "title": doc.get("title", dp),
                    "lang": doc.get("lang", ""),
                    "doc_type": doc.get("doc_type", ""),
                    "sections": sec_outline,
                }
            )

        with self.observability.tool_span(
            name="tree_index_search",
            input={
                "query": query,
                "role": norm_role,
                "top_k": top_k,
                "allowed_docs": len(allowed_outline),
                "allowed_nodes": len(node_map),
            },
        ) as span:
            if not node_map:
                return HybridSearchResult(
                    query=query,
                    role=norm_role,
                    strategy="tree_index",
                    chunks=[],
                    candidate_count=0,
                    rerank_applied=False,
                    rerank_cache_hit=True,
                    embed_cache_hit=True,
                    llm_tokens=0,
                )

            prompt = (
                f"Top-K to return: {top_k}\n"
                f"Query: {query}\n\n"
                f"Authorized Document Tree Outline:\n"
                f"{json.dumps(allowed_outline, ensure_ascii=False)}"
            )
            resp = self.gateway.generate(
                prompt=prompt,
                tier="fast",
                system_instruction=_TREE_NAV_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                trace_name="tree_index_navigate",
            )

            selected: list[tuple[str, float]] = []
            seen: set[str] = set()
            try:
                parsed = json.loads(_strip_json_fences(resp.text))
                for item in parsed.get("selected_nodes") or []:
                    if isinstance(item, dict):
                        nid = str(item.get("node_id") or "")
                        score = float(item.get("score") or 0.5)
                    else:
                        nid = str(item)
                        score = 0.5
                    if nid in node_map and nid not in seen:
                        seen.add(nid)
                        selected.append((nid, score))
            except Exception as exc:
                logger.warning("Tree index navigation JSON parse failed, using lexical fallback: %s", exc)

            if len(selected) < min(top_k, len(node_map)):
                for nid, score in self._lexical_fallback(query, node_map, top_k=len(node_map)):
                    if nid not in seen:
                        seen.add(nid)
                        selected.append((nid, score * 0.25))
                    if len(selected) >= top_k:
                        break

            final_chunks: list[RetrievedChunk] = []
            for rank_idx, (nid, score) in enumerate(selected[:top_k], start=1):
                doc, node = node_map[nid]
                final_chunks.append(
                    RetrievedChunk(
                        doc_path=str(doc["doc_path"]),
                        source_file=str(doc["source_file"]),
                        section_path=str(node.get("section_path", "Root")),
                        page_number=int(node.get("page_number", 1)),
                        lang=str(doc.get("lang", "")),
                        doc_type=str(doc.get("doc_type", "")),
                        acl_roles=[str(r) for r in (doc.get("acl_roles") or [])],
                        is_table=bool(node.get("is_table", False)),
                        rrf_score=round(float(score), 6),
                        rerank_rank=rank_idx,
                        text=str(node.get("text", "")),
                    )
                )

            if span is not None:
                span.update(
                    output={
                        "returned_count": len(final_chunks),
                        "citations": [
                            {
                                "doc_path": c.doc_path,
                                "section_path": c.section_path,
                                "page_number": c.page_number,
                                "score": c.rrf_score,
                            }
                            for c in final_chunks
                        ],
                    },
                    metadata={"cache_hit": resp.cache_hit, "llm_tokens": resp.total_tokens},
                )

            return HybridSearchResult(
                query=query,
                role=norm_role,
                strategy="tree_index",
                chunks=final_chunks,
                candidate_count=len(node_map),
                rerank_applied=False,
                rerank_cache_hit=resp.cache_hit,
                embed_cache_hit=True,
                llm_tokens=int(resp.total_tokens or 0),
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or query M6 Minimal Document Tree Index.")
    parser.add_argument("--build", action="store_true", help="Build/sync doc_tree.json.")
    parser.add_argument("--from-disk", action="store_true", help="Parse directly from disk via Docling.")
    parser.add_argument("--query", type=str, default=None, help="Run a test tree search query.")
    parser.add_argument("--role", type=str, default="analyst", help="Caller ACL role.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.build:
        rep = TreeIndexBuilder().build_or_sync(from_qdrant=not args.from_disk)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    elif args.query:
        res = TreeIndexRetriever().search(args.query, role=args.role, top_k=args.top_k)
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    else:
        rep = TreeIndexBuilder().build_or_sync(from_qdrant=not args.from_disk)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
