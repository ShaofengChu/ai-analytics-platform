"""IBM Docling Multi-Format Document Parser & Section-Aware Chunker (EDD v2.1).

Supports PDF (layout + TableFormer + RapidOCR for JA/EN), DOCX, PPTX, HTML, and Markdown.
Preserves:
- Hierarchical heading breadcrumbs (`section_path`)
- Page / slide provenance (`page_number`)
- Intact Markdown tables (header repeated when splitting oversized tables)
- Document metadata & ACL roles from `docs/raw_assets/assets_metadata.yaml`
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ASSETS_DIR = ROOT_DIR / "docs" / "raw_assets"
DEFAULT_METADATA_PATH = DEFAULT_ASSETS_DIR / "assets_metadata.yaml"

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".md", ".html"}


@dataclass(frozen=True)
class ParsedChunk:
    doc_path: str
    source_file: str
    chunk_index: int
    section_path: str
    page_number: int
    text: str
    is_table: bool
    content_hash: str
    lang: str
    doc_type: str
    acl_roles: list[str]
    effective_date: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_path": self.doc_path,
            "source_file": self.source_file,
            "chunk_index": self.chunk_index,
            "section_path": self.section_path,
            "page_number": self.page_number,
            "text": self.text,
            "is_table": self.is_table,
            "content_hash": self.content_hash,
            "lang": self.lang,
            "doc_type": self.doc_type,
            "acl_roles": list(self.acl_roles),
            "effective_date": self.effective_date,
        }


def load_metadata_registry(metadata_path: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    path = Path(metadata_path or DEFAULT_METADATA_PATH)
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(k).replace("\\", "/"): dict(v) for k, v in data.items()}


def infer_metadata(doc_path: str, registry: Optional[dict[str, dict[str, Any]]] = None) -> dict[str, Any]:
    norm_path = doc_path.replace("\\", "/")
    if registry and norm_path in registry:
        entry = dict(registry[norm_path])
        entry.setdefault("lang", "ja" if "/ja/" in f"/{norm_path}" else "en")
        entry.setdefault("doc_type", "general")
        entry.setdefault("acl_roles", ["analyst", "ops", "exec"])
        entry.setdefault("effective_date", "2026-01-01")
        return entry

    lang = "ja" if norm_path.startswith("ja/") or "/ja/" in norm_path else "en"
    ext = Path(norm_path).suffix.lower()
    doc_type = "pdf_manual" if ext == ".pdf" else "policy"
    acl_roles = ["exec"] if "exec_" in norm_path or "confidential" in norm_path else ["analyst", "ops", "exec"]
    return {
        "lang": lang,
        "doc_type": doc_type,
        "acl_roles": acl_roles,
        "effective_date": "2026-01-01",
    }


def _estimate_tokens(text: str) -> int:
    # Conservative JA/EN token estimate (~1 token per 2 chars)
    return max(1, len(text) // 2)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_oversized_table(table_md: str, max_tokens: int) -> list[str]:
    lines = [ln for ln in table_md.splitlines() if ln.strip()]
    if len(lines) <= 3 or _estimate_tokens(table_md) <= max_tokens:
        return [table_md]
    header = lines[:2]
    body = lines[2:]
    chunks: list[str] = []
    cur: list[str] = list(header)
    for row_line in body:
        candidate = "\n".join(cur + [row_line])
        if _estimate_tokens(candidate) > max_tokens and len(cur) > len(header):
            chunks.append("\n".join(cur))
            cur = list(header) + [row_line]
        else:
            cur.append(row_line)
    if len(cur) > len(header):
        chunks.append("\n".join(cur))
    return chunks or [table_md]


def _prefix_chunk(source_file: str, section_path: str, page_number: int, body: str) -> str:
    header = f"[Document: {source_file} | Section: {section_path or 'Root'} | Page: {page_number}]"
    return f"{header}\n{body.strip()}"


_converter_cache: Optional[DocumentConverter] = None


def get_docling_converter(enable_ocr: bool = True) -> DocumentConverter:
    """Create/reuse a configured IBM Docling DocumentConverter with JA/EN RapidOCR."""
    global _converter_cache
    if _converter_cache is not None:
        return _converter_cache

    pdf_options = PdfPipelineOptions()
    pdf_options.do_table_structure = True
    pdf_options.do_ocr = enable_ocr
    if enable_ocr:
        try:
            pdf_options.ocr_options = RapidOcrOptions(lang=["japan", "en"])
        except Exception as exc:
            logger.warning("RapidOcrOptions(lang=['japan', 'en']) fallback to defaults: %s", exc)
            pdf_options.ocr_options = RapidOcrOptions()

    _converter_cache = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
        }
    )
    return _converter_cache


def _heading_level(item: Any, fallback_level: int) -> int:
    lvl = getattr(item, "level", None)
    if isinstance(lvl, int) and lvl >= 1:
        return lvl
    return max(1, fallback_level)


def _item_page_no(item: Any) -> int:
    prov = getattr(item, "prov", None)
    if prov and len(prov) > 0:
        page_no = getattr(prov[0], "page_no", None)
        if isinstance(page_no, int) and page_no >= 1:
            return page_no
    return 1


def _chunk_elements(
    elements: list[dict[str, Any]],
    doc_path: str,
    source_file: str,
    meta: dict[str, Any],
    target_tokens: int = 450,
    max_tokens: int = 600,
    overlap_tokens: int = 80,
) -> list[ParsedChunk]:
    chunks: list[ParsedChunk] = []
    buffer_texts: list[str] = []
    buffer_section = "Root"
    buffer_page = 1

    def _emit(body: str, section: str, page: int, is_table: bool) -> None:
        body = body.strip()
        if not body:
            return
        full_text = _prefix_chunk(source_file, section, page, body)
        chunks.append(
            ParsedChunk(
                doc_path=doc_path,
                source_file=source_file,
                chunk_index=len(chunks),
                section_path=section or "Root",
                page_number=page,
                text=full_text,
                is_table=is_table,
                content_hash=_sha256_text(full_text),
                lang=str(meta["lang"]),
                doc_type=str(meta["doc_type"]),
                acl_roles=[str(r).lower() for r in meta["acl_roles"]],
                effective_date=str(meta["effective_date"]),
            )
        )

    def _flush_buffer(keep_overlap: bool = False) -> None:
        nonlocal buffer_texts
        if not buffer_texts:
            return
        joined = "\n\n".join(buffer_texts).strip()
        if joined:
            _emit(joined, buffer_section, buffer_page, is_table=False)
        if keep_overlap and joined:
            overlap_chars = overlap_tokens * 2
            tail = joined[-overlap_chars:].strip()
            buffer_texts = [tail] if tail else []
        else:
            buffer_texts = []

    for el in elements:
        section = el["section_path"]
        page = el["page_number"]
        text = el["text"].strip()
        is_table = el["is_table"]
        if not text:
            continue

        if is_table:
            if _estimate_tokens("\n\n".join(buffer_texts + [text])) <= max_tokens and buffer_section == section:
                buffer_texts.append(text)
                if _estimate_tokens("\n\n".join(buffer_texts)) >= target_tokens:
                    _flush_buffer(keep_overlap=False)
            else:
                _flush_buffer(keep_overlap=False)
                for tbl_part in _split_oversized_table(text, max_tokens=max_tokens):
                    _emit(tbl_part, section, page, is_table=True)
            buffer_section = section
            buffer_page = page
            continue

        if buffer_texts and section != buffer_section:
            _flush_buffer(keep_overlap=False)

        if not buffer_texts:
            buffer_section = section
            buffer_page = page

        candidate = "\n\n".join(buffer_texts + [text])
        if buffer_texts and _estimate_tokens(candidate) > target_tokens:
            _flush_buffer(keep_overlap=True)
            buffer_section = section
            buffer_page = page

        buffer_texts.append(text)

    _flush_buffer(keep_overlap=False)
    return chunks


def _parse_markdown_direct(
    file_path: Path,
    doc_path: str,
    meta: dict[str, Any],
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
) -> list[ParsedChunk]:
    raw = file_path.read_text(encoding="utf-8")
    elements: list[dict[str, Any]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    in_table = False

    def _current_section() -> str:
        return " > ".join(h for _, h in heading_stack) or "Root"

    def _flush() -> None:
        nonlocal current_lines
        block = "\n".join(current_lines).strip()
        if block:
            elements.append(
                {
                    "section_path": _current_section(),
                    "page_number": 1,
                    "text": block,
                    "is_table": in_table,
                }
            )
        current_lines = []

    for line in raw.splitlines():
        hm = re.match(r"^(#{1,6})\s+(.*)$", line)
        if hm:
            _flush()
            in_table = False
            lvl = len(hm.group(1))
            title = hm.group(2).strip()
            heading_stack = [(l, t) for l, t in heading_stack if l < lvl]
            heading_stack.append((lvl, title))
            continue

        is_tbl_line = line.strip().startswith("|") and "|" in line.strip()[1:]
        if is_tbl_line != in_table:
            _flush()
            in_table = is_tbl_line
        if not line.strip():
            _flush()
            in_table = False
            continue
        current_lines.append(line)

    _flush()
    return _chunk_elements(
        elements,
        doc_path=doc_path,
        source_file=file_path.name,
        meta=meta,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )


def parse_and_chunk(
    file_path: Path,
    base_dir: Optional[Path] = None,
    metadata_registry: Optional[dict[str, dict[str, Any]]] = None,
    target_tokens: int = 450,
    max_tokens: int = 600,
    overlap_tokens: int = 80,
) -> list[ParsedChunk]:
    """Parse a multi-format document using IBM Docling and emit section-aware chunks."""
    file_path = Path(file_path).resolve()
    root = Path(base_dir or DEFAULT_ASSETS_DIR).resolve()
    try:
        rel_path = file_path.relative_to(root).as_posix()
    except ValueError:
        rel_path = file_path.name

    registry = metadata_registry if metadata_registry is not None else load_metadata_registry()
    meta = infer_metadata(rel_path, registry)

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document extension '{ext}' for {file_path}")

    if ext == ".md":
        return _parse_markdown_direct(
            file_path=file_path,
            doc_path=rel_path,
            meta=meta,
            target_tokens=target_tokens,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

    converter = get_docling_converter(enable_ocr=True)
    result = converter.convert(str(file_path))
    doc = result.document

    heading_stack: list[tuple[int, str]] = []
    elements: list[dict[str, Any]] = []

    def _cur_section() -> str:
        return " > ".join(h for _, h in heading_stack) or "Root"

    for item, level in doc.iterate_items():
        label_obj = getattr(item, "label", "")
        label = str(getattr(label_obj, "value", label_obj)).lower()
        page_no = _item_page_no(item)

        if label in ("title", "section_header"):
            txt = (getattr(item, "text", "") or "").strip()
            if txt:
                lvl = 1 if label == "title" else _heading_level(item, level)
                heading_stack = [(l, t) for l, t in heading_stack if l < lvl]
                heading_stack.append((lvl, txt))
            continue

        if label == "table" or hasattr(item, "export_to_markdown"):
            try:
                tbl_md = item.export_to_markdown(doc=doc).strip()
            except TypeError:
                tbl_md = item.export_to_markdown().strip()
            if tbl_md:
                elements.append(
                    {
                        "section_path": _cur_section(),
                        "page_number": page_no,
                        "text": tbl_md,
                        "is_table": True,
                    }
                )
            continue

        txt = (getattr(item, "text", "") or "").strip()
        if txt:
            elements.append(
                {
                    "section_path": _cur_section(),
                    "page_number": page_no,
                    "text": txt,
                    "is_table": False,
                }
            )

    if not elements:
        fallback_md = doc.export_to_markdown().strip()
        if fallback_md:
            elements.append(
                {
                    "section_path": "Root",
                    "page_number": 1,
                    "text": fallback_md,
                    "is_table": False,
                }
            )

    return _chunk_elements(
        elements,
        doc_path=rel_path,
        source_file=file_path.name,
        meta=meta,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )
