"""Karpathy LLM Wiki Incremental Compiler & Retriever (EDD v2.1 - M6).

Pre-compiles Docling-parsed JA/EN enterprise documents into structured Markdown
Wiki pages with YAML frontmatter, bilingual summaries, entity/topic cross-links
(`[[slug]]`), and verbatim source tables/excerpts for exact citation & numeric parity.

Artifacts:
- `data/llm_wiki/pages/<slug>.md`
- `data/llm_wiki/wiki_manifest.json`
- `data/llm_wiki/index.md`
- `docs/raw_assets/index.md` (EDD Section 4.1 global catalog entry; excluded from CocoIndex & linter)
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

import yaml

from agent.llm import GeminiGateway
from agent.observability import ObservabilityManager
from context_engine.retrieval.qdrant_hybrid import (
    HybridSearchResult,
    RetrievedChunk,
    _strip_json_fences,
)
from context_engine.retrieval.tree_index import load_docling_docs_from_qdrant
from rag_pipeline.docling_parser import (
    DEFAULT_ASSETS_DIR,
    SUPPORTED_EXTENSIONS,
    load_metadata_registry,
    parse_and_chunk,
)
from rag_pipeline.tokenizer_ja_en import tokenize_ja_en

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_WIKI_DIR = ROOT_DIR / "data" / "llm_wiki"
DEFAULT_GLOBAL_INDEX_PATH = DEFAULT_ASSETS_DIR / "index.md"

_WIKI_COMPILE_SYSTEM_PROMPT = """You are an enterprise bilingual (JA/EN) Knowledge Wiki compiler.
Given a parsed document (with tables and section headers), produce a concise, factual
structured Wiki summary in STRICT JSON only (no markdown fences):
{
  "summary_en": "2-3 sentence English summary preserving exact SKUs, metrics, thresholds, and dollar/yen figures.",
  "summary_ja": "2-3 sentence Japanese summary preserving exact SKUs, metrics, thresholds, and dollar/yen figures.",
  "key_entities": ["exact SKU", "metric_name", "location", "policy keyword"],
  "key_facts": ["short verifiable fact with exact number/unit", "..."],
  "related_topics": ["returns", "sizing", "logistics_sla", "pricing", "kpi_governance", "promotions", "executive_confidential", "postmortem", "sop"],
  "wiki_markdown": "Concise structured bullet notes summarizing rules and key takeaways."
}
Never fabricate numbers or omit key SKU/table values."""

_WIKI_NAV_SYSTEM_PROMPT = """You are a precise bilingual (JA/EN) LLM Wiki index navigator.
Given a user query and the catalog of authorized compiled Wiki pages (with bilingual summaries,
key entities, and cross-links), select the Top-K page `slug`s most relevant to the query.
Support cross-lingual matching (JA query <-> EN page and vice versa).
Return STRICT JSON only (no markdown fences):
{"selected_pages": [{"slug": "exact_slug", "score": 0.95}, ...]}
Include ONLY valid `slug` values copied verbatim from the input catalog."""


def _doc_slug(doc_path: str) -> str:
    stem = doc_path.replace("\\", "/").rsplit(".", 1)[0]
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower()
    return slug or "doc"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class WikiCompileReport:
    source_dir: str
    wiki_dir: str
    global_index_path: Optional[str] = None
    files_discovered: int = 0
    pages_compiled: list[str] = field(default_factory=list)
    pages_skipped: list[str] = field(default_factory=list)
    pages_deleted: list[str] = field(default_factory=list)
    llm_api_calls: int = 0
    llm_cache_hits: int = 0
    total_tokens: int = 0
    elapsed_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_dir": self.source_dir,
            "wiki_dir": self.wiki_dir,
            "global_index_path": self.global_index_path,
            "files_discovered": self.files_discovered,
            "pages_compiled": list(self.pages_compiled),
            "pages_skipped": list(self.pages_skipped),
            "pages_deleted": list(self.pages_deleted),
            "llm_api_calls": self.llm_api_calls,
            "llm_cache_hits": self.llm_cache_hits,
            "total_tokens": self.total_tokens,
            "elapsed_ms": self.elapsed_ms,
        }


def _render_wiki_page_md(
    entry: dict[str, Any],
    doc_nodes: list[dict[str, Any]],
) -> str:
    frontmatter = {
        "doc_path": entry["doc_path"],
        "slug": entry["slug"],
        "title": entry["title"],
        "lang": entry["lang"],
        "doc_type": entry["doc_type"],
        "acl_roles": entry["acl_roles"],
        "effective_date": entry["effective_date"],
        "file_sha256": entry["file_sha256"],
        "primary_section": entry["primary_section"],
        "primary_page": entry["primary_page"],
        "cross_links": entry.get("cross_links", []),
    }
    lines: list[str] = [
        "---",
        yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip(),
        "---",
        "",
        f"# {entry['title']}",
        "",
        "## Bilingual Summary",
        f"- **EN**: {entry.get('summary_en', '').strip()}",
        f"- **JA**: {entry.get('summary_ja', '').strip()}",
        "",
    ]
    if entry.get("key_entities"):
        lines.append("## Key Entities & Metrics")
        lines.append(", ".join(f"`{e}`" for e in entry["key_entities"]))
        lines.append("")
    if entry.get("key_facts"):
        lines.append("## Key Facts")
        for f in entry["key_facts"]:
            lines.append(f"- {f}")
        lines.append("")
    if entry.get("wiki_markdown"):
        lines.append("## Compiled Notes")
        lines.append(str(entry["wiki_markdown"]).strip())
        lines.append("")
    if entry.get("cross_links"):
        lines.append("## Related Wiki Pages")
        lines.append(" · ".join(f"[[{s}]]" for s in entry["cross_links"]))
        lines.append("")
    lines.append("## Verified Source Tables & Excerpts")
    for n in doc_nodes:
        lines.append(str(n.get("text", "")).strip())
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _render_index_md(entries: dict[str, dict[str, Any]], wiki_dir_rel: str = "data/llm_wiki/pages") -> str:
    lines = [
        "# AI-Ready Data Platform — LLM Wiki Global Catalog (M6)",
        "",
        "> Auto-generated by `context_engine/retrieval/wiki_compiler.py`.",
        "> Excluded from CocoIndex vector ingestion and `lint_context.py` raw asset checks.",
        "",
        "| Slug | Doc Path | Lang | Type | Effective Date | ACL Roles | Summary (EN) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for dp in sorted(entries.keys()):
        e = entries[dp]
        roles = ", ".join(e.get("acl_roles") or [])
        summary = str(e.get("summary_en") or "").replace("|", "/").replace("\n", " ")[:120]
        lines.append(
            f"| [`{e['slug']}`]({wiki_dir_rel}/{e['slug']}.md) | `{dp}` | `{e['lang']}` | "
            f"`{e['doc_type']}` | `{e['effective_date']}` | `{roles}` | {summary} |"
        )
    lines.append("")
    return "\n".join(lines)


class WikiCompiler:
    """Incrementally compiles Docling documents into a Karpathy-style LLM Wiki."""

    def __init__(
        self,
        wiki_dir: Optional[Path | str] = None,
        gateway: Optional[GeminiGateway] = None,
        observability: Optional[ObservabilityManager] = None,
    ) -> None:
        self.wiki_dir = Path(wiki_dir or DEFAULT_WIKI_DIR)
        self.observability = observability or ObservabilityManager()
        self.gateway = gateway or GeminiGateway(observability=self.observability)

    def _load_source_docs(self, source_dir: Path, from_qdrant: bool) -> dict[str, dict[str, Any]]:
        is_default_src = source_dir.resolve() == DEFAULT_ASSETS_DIR.resolve()
        if from_qdrant and is_default_src:
            try:
                q_docs = load_docling_docs_from_qdrant(source_dir=source_dir)
                if q_docs:
                    return q_docs
            except Exception as exc:
                logger.warning("Qdrant scroll unavailable, falling back to disk Docling parse: %s", exc)

        registry = load_metadata_registry(source_dir / "assets_metadata.yaml")
        docs: dict[str, dict[str, Any]] = {}
        files = sorted(
            p
            for p in source_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_EXTENSIONS
            and p.name.lower() != "index.md"
        )
        for fp in files:
            dp = fp.relative_to(source_dir).as_posix()
            f_sha = _file_sha256(fp)
            chunks = parse_and_chunk(fp, base_dir=source_dir, metadata_registry=registry)
            if not chunks:
                continue
            meta = registry.get(dp, {})
            first = chunks[0]
            docs[dp] = {
                "doc_path": dp,
                "source_file": first.source_file,
                "title": str(meta.get("title") or first.source_file),
                "lang": first.lang,
                "doc_type": first.doc_type,
                "acl_roles": list(first.acl_roles),
                "effective_date": first.effective_date,
                "file_sha256": f_sha,
                "nodes": [
                    {
                        "node_id": f"{dp}::{c.chunk_index}",
                        "chunk_index": c.chunk_index,
                        "section_path": c.section_path,
                        "page_number": c.page_number,
                        "is_table": c.is_table,
                        "text": c.text,
                    }
                    for c in chunks
                ],
            }
        return docs

    def compile_wiki(
        self,
        source_dir: Optional[Path | str] = None,
        wiki_dir: Optional[Path | str] = None,
        global_index_path: Optional[Path | str] = None,
        from_qdrant: bool = True,
    ) -> WikiCompileReport:
        t0 = time.perf_counter()
        src = Path(source_dir or DEFAULT_ASSETS_DIR).resolve()
        w_dir = Path(wiki_dir or self.wiki_dir).resolve()
        pages_dir = w_dir / "pages"
        manifest_path = w_dir / "wiki_manifest.json"
        pages_dir.mkdir(parents=True, exist_ok=True)

        is_default_src = src == DEFAULT_ASSETS_DIR.resolve()
        resolved_global_index: Optional[Path] = None
        if global_index_path is not None:
            resolved_global_index = Path(global_index_path).resolve()
        elif is_default_src:
            resolved_global_index = DEFAULT_GLOBAL_INDEX_PATH.resolve()

        existing_entries: dict[str, dict[str, Any]] = {}
        if manifest_path.exists():
            try:
                raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                existing_entries = dict(raw.get("pages") or {})
            except Exception:
                existing_entries = {}

        source_docs = self._load_source_docs(src, from_qdrant=from_qdrant)
        report = WikiCompileReport(
            source_dir=str(src),
            wiki_dir=str(w_dir),
            global_index_path=str(resolved_global_index) if resolved_global_index else None,
            files_discovered=len(source_docs),
        )

        new_entries: dict[str, dict[str, Any]] = {}
        nodes_by_doc: dict[str, list[dict[str, Any]]] = {}

        for dp in sorted(source_docs.keys()):
            doc = source_docs[dp]
            nodes = list(doc.get("nodes") or [])
            nodes_by_doc[dp] = nodes
            slug = _doc_slug(dp)
            page_path = pages_dir / f"{slug}.md"
            old = existing_entries.get(dp)

            if old and old.get("file_sha256") == doc["file_sha256"] and page_path.exists():
                new_entries[dp] = old
                report.pages_skipped.append(dp)
                continue

            combined_text = "\n\n".join(str(n.get("text") or "") for n in nodes)
            compile_prompt = (
                f"Document Path: {dp}\n"
                f"Title: {doc.get('title')}\n"
                f"Language: {doc.get('lang')}\n"
                f"Doc Type: {doc.get('doc_type')}\n\n"
                f"Parsed Content:\n{combined_text[:12000]}"
            )
            resp = self.gateway.generate(
                prompt=compile_prompt,
                tier="fast",
                system_instruction=_WIKI_COMPILE_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                trace_name="wiki_compile_page",
            )
            if resp.cloud_api_called:
                report.llm_api_calls += 1
            else:
                report.llm_cache_hits += 1
            report.total_tokens += int(resp.total_tokens or 0)

            try:
                parsed = json.loads(_strip_json_fences(resp.text))
            except Exception as exc:
                logger.warning("Wiki compile JSON parse failed for %s: %s", dp, exc)
                parsed = {
                    "summary_en": str(doc.get("title") or dp),
                    "summary_ja": str(doc.get("title") or dp),
                    "key_entities": [],
                    "key_facts": [],
                    "related_topics": [],
                    "wiki_markdown": combined_text[:800],
                }

            primary_node = nodes[0] if nodes else {}
            entry: dict[str, Any] = {
                "doc_path": dp,
                "source_file": doc.get("source_file", Path(dp).name),
                "slug": slug,
                "page_file": str(page_path),
                "title": str(doc.get("title") or dp),
                "lang": str(doc.get("lang") or "en"),
                "doc_type": str(doc.get("doc_type") or "general"),
                "acl_roles": [str(r).lower() for r in (doc.get("acl_roles") or [])],
                "effective_date": str(doc.get("effective_date") or "2026-01-01"),
                "file_sha256": str(doc.get("file_sha256") or ""),
                "primary_section": str(primary_node.get("section_path") or "Root"),
                "primary_page": int(primary_node.get("page_number") or 1),
                "is_table": any(bool(n.get("is_table")) for n in nodes),
                "summary_en": str(parsed.get("summary_en") or ""),
                "summary_ja": str(parsed.get("summary_ja") or ""),
                "key_entities": [str(x) for x in (parsed.get("key_entities") or [])][:16],
                "key_facts": [str(x) for x in (parsed.get("key_facts") or [])][:12],
                "related_topics": [str(x).lower() for x in (parsed.get("related_topics") or [])][:10],
                "wiki_markdown": str(parsed.get("wiki_markdown") or ""),
                "cross_links": [],
            }
            new_entries[dp] = entry
            report.pages_compiled.append(dp)

        # Cascade-delete orphan wiki pages whose source docs were removed
        removed_paths = sorted(set(existing_entries.keys()) - set(new_entries.keys()))
        for dp in removed_paths:
            old_slug = str(existing_entries[dp].get("slug") or _doc_slug(dp))
            old_page = pages_dir / f"{old_slug}.md"
            if old_page.exists():
                old_page.unlink()
            report.pages_deleted.append(dp)

        # Recompute topic/entity cross-links cleanly when pages changed or were deleted
        dirty = bool(report.pages_compiled or report.pages_deleted)
        if dirty:
            for dp, entry in new_entries.items():
                topics = set(entry.get("related_topics") or [])
                links: list[str] = []
                for other_dp in sorted(new_entries.keys()):
                    if other_dp == dp:
                        continue
                    other = new_entries[other_dp]
                    # Only link pages with compatible ACL (avoid leaking confidential slugs)
                    if not set(entry["acl_roles"]).issubset(set(other["acl_roles"])):
                        continue
                    if topics & set(other.get("related_topics") or []):
                        links.append(other["slug"])
                entry["cross_links"] = links[:5]

            for dp in report.pages_compiled:
                entry = new_entries[dp]
                page_md = _render_wiki_page_md(entry, nodes_by_doc.get(dp, []))
                Path(entry["page_file"]).write_text(page_md, encoding="utf-8")

        manifest_payload = {
            "version": "m6_llm_wiki_v1",
            "source_dir": str(src),
            "page_count": len(new_entries),
            "pages": {k: new_entries[k] for k in sorted(new_entries.keys())},
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        # Write local wiki index.md and optional global EDD docs/raw_assets/index.md
        local_idx_md = _render_index_md(new_entries, wiki_dir_rel="pages")
        (w_dir / "index.md").write_text(local_idx_md, encoding="utf-8")
        if resolved_global_index is not None:
            resolved_global_index.parent.mkdir(parents=True, exist_ok=True)
            global_md = _render_index_md(new_entries, wiki_dir_rel="../../data/llm_wiki/pages")
            resolved_global_index.write_text(global_md, encoding="utf-8")

        report.elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return report


class LLMWikiRetriever:
    """Retrieves pre-compiled LLM Wiki pages with mandatory pre-filter ACL."""

    def __init__(
        self,
        wiki_dir: Optional[Path | str] = None,
        gateway: Optional[GeminiGateway] = None,
        observability: Optional[ObservabilityManager] = None,
        auto_compile: bool = True,
    ) -> None:
        self.wiki_dir = Path(wiki_dir or DEFAULT_WIKI_DIR)
        self.manifest_path = self.wiki_dir / "wiki_manifest.json"
        self.observability = observability or ObservabilityManager()
        self.gateway = gateway or GeminiGateway(observability=self.observability)
        self.auto_compile = auto_compile
        self._cached_mtime: Optional[float] = None
        self._cached_pages: dict[str, dict[str, Any]] = {}

    def _load_manifest(self) -> dict[str, dict[str, Any]]:
        if not self.manifest_path.exists():
            if not self.auto_compile:
                raise FileNotFoundError(f"Wiki manifest not found at {self.manifest_path}")
            WikiCompiler(
                wiki_dir=self.wiki_dir,
                gateway=self.gateway,
                observability=self.observability,
            ).compile_wiki(from_qdrant=True)
        mtime = self.manifest_path.stat().st_mtime
        if self._cached_mtime != mtime or not self._cached_pages:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self._cached_pages = dict(raw.get("pages") or {})
            self._cached_mtime = mtime
        return self._cached_pages

    @staticmethod
    def _lexical_fallback(
        query: str,
        slug_map: dict[str, dict[str, Any]],
        top_k: int,
    ) -> list[tuple[str, float]]:
        q_tokens = set(tokenize_ja_en(query))
        scored: list[tuple[str, float]] = []
        for slug, entry in slug_map.items():
            hay = " ".join(
                [
                    str(entry.get("title") or ""),
                    str(entry.get("summary_en") or ""),
                    str(entry.get("summary_ja") or ""),
                    " ".join(entry.get("key_entities") or []),
                ]
            )
            h_tokens = set(tokenize_ja_en(hay))
            overlap = len(q_tokens & h_tokens)
            score = (overlap / max(1, len(q_tokens))) if q_tokens else 0.0
            scored.append((slug, round(score, 6)))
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
            raise ValueError("A non-empty `role` is required for ACL-filtered wiki retrieval.")

        pages = self._load_manifest()
        slug_map: dict[str, dict[str, Any]] = {}
        index_items: list[dict[str, Any]] = []

        for dp in sorted(pages.keys()):
            entry = pages[dp]
            roles = [str(r).lower() for r in (entry.get("acl_roles") or [])]
            if norm_role not in roles:
                continue
            if lang_filter and str(entry.get("lang", "")).lower() != lang_filter.strip().lower():
                continue
            if doc_type_filter and str(entry.get("doc_type", "")).lower() != doc_type_filter.strip().lower():
                continue
            slug = str(entry["slug"])
            slug_map[slug] = entry
            index_items.append(
                {
                    "slug": slug,
                    "doc_path": dp,
                    "title": entry.get("title", dp),
                    "lang": entry.get("lang", ""),
                    "doc_type": entry.get("doc_type", ""),
                    "summary_en": entry.get("summary_en", ""),
                    "summary_ja": entry.get("summary_ja", ""),
                    "key_entities": entry.get("key_entities", []),
                    "cross_links": entry.get("cross_links", []),
                }
            )

        with self.observability.tool_span(
            name="llm_wiki_search",
            input={"query": query, "role": norm_role, "top_k": top_k, "allowed_pages": len(slug_map)},
        ) as span:
            if not slug_map:
                return HybridSearchResult(
                    query=query,
                    role=norm_role,
                    strategy="llm_wiki",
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
                f"Authorized LLM Wiki Catalog:\n"
                f"{json.dumps(index_items, ensure_ascii=False)}"
            )
            resp = self.gateway.generate(
                prompt=prompt,
                tier="fast",
                system_instruction=_WIKI_NAV_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                trace_name="llm_wiki_navigate",
            )

            selected: list[tuple[str, float]] = []
            seen: set[str] = set()
            try:
                parsed = json.loads(_strip_json_fences(resp.text))
                for item in parsed.get("selected_pages") or []:
                    if isinstance(item, dict):
                        slug = str(item.get("slug") or "")
                        score = float(item.get("score") or 0.5)
                    else:
                        slug = str(item)
                        score = 0.5
                    if slug in slug_map and slug not in seen:
                        seen.add(slug)
                        selected.append((slug, score))
            except Exception as exc:
                logger.warning("LLM Wiki navigation JSON parse failed, using lexical fallback: %s", exc)

            if len(selected) < min(top_k, len(slug_map)):
                for slug, score in self._lexical_fallback(query, slug_map, top_k=len(slug_map)):
                    if slug not in seen:
                        seen.add(slug)
                        selected.append((slug, score * 0.25))
                    if len(selected) >= top_k:
                        break

            final_chunks: list[RetrievedChunk] = []
            for rank_idx, (slug, score) in enumerate(selected[:top_k], start=1):
                entry = slug_map[slug]
                page_path = Path(entry.get("page_file") or (self.wiki_dir / "pages" / f"{slug}.md"))
                text = page_path.read_text(encoding="utf-8") if page_path.exists() else str(entry.get("summary_en", ""))
                final_chunks.append(
                    RetrievedChunk(
                        doc_path=str(entry["doc_path"]),
                        source_file=str(entry.get("source_file", Path(entry["doc_path"]).name)),
                        section_path=str(entry.get("primary_section", "Root")),
                        page_number=int(entry.get("primary_page", 1)),
                        lang=str(entry.get("lang", "")),
                        doc_type=str(entry.get("doc_type", "")),
                        acl_roles=[str(r) for r in (entry.get("acl_roles") or [])],
                        is_table=bool(entry.get("is_table", False)),
                        rrf_score=round(float(score), 6),
                        rerank_rank=rank_idx,
                        text=text,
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
                strategy="llm_wiki",
                chunks=final_chunks,
                candidate_count=len(slug_map),
                rerank_applied=False,
                rerank_cache_hit=resp.cache_hit,
                embed_cache_hit=True,
                llm_tokens=int(resp.total_tokens or 0),
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile or query M6 Karpathy LLM Wiki.")
    parser.add_argument("--compile", action="store_true", help="Compile/sync LLM Wiki pages.")
    parser.add_argument("--from-disk", action="store_true", help="Parse directly from disk via Docling.")
    parser.add_argument("--query", type=str, default=None, help="Run a test wiki search query.")
    parser.add_argument("--role", type=str, default="analyst", help="Caller ACL role.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.compile:
        rep = WikiCompiler().compile_wiki(from_qdrant=not args.from_disk)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    elif args.query:
        res = LLMWikiRetriever().search(args.query, role=args.role, top_k=args.top_k)
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    else:
        rep = WikiCompiler().compile_wiki(from_qdrant=not args.from_disk)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
