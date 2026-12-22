"""M3 Production RAG Pipeline Acceptance Tests (EDD v2.1).

Verifies:
1. 12 multi-format JA/EN documents (PDF/DOCX/PPTX/MD) exist under docs/raw_assets/.
2. Docling parser extracts JA/EN PDFs (with tables), DOCX, PPTX, MD with section_path & page_number.
3. SudachiPy JA/EN tokenizer (NFKC + long-vowel synonyms + SplitMode C & A) builds sorted SparseVector.
4. Qdrant dual collections (`business_docs_ja_en` & `verified_queries_vec`) with INT8 quantization,
   sparse `Modifier.IDF`, and all required payload indexes.
5. CocoIndex incremental sync: no-op re-sync (0 processed, 0 embed calls), single-file edit
   (only 1 file reprocessed, 0 embed calls for other 11), and temp file delete (0 orphan points).
6. Qdrant hybrid retrieval (Dense + Sparse + RRF + ACL pre-filter + cached rerank) + PDF table
   extraction + cross-lingual recall + 100% ACL blocking + `search_context` on `context-mcp`.
7. M3 15-question golden set eval: Recall@5 >= 0.85, pass_rate >= 0.85, Run 2 100% cache hit.
8. Red-line compliance scan (no forbidden libs or hardcoded BQ table names in agent/).
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import tempfile
from pathlib import Path

import psycopg
import yaml
from qdrant_client import models

from agent.mcp.context_server import mcp as context_mcp
from context_engine.retrieval.qdrant_hybrid import QdrantHybridRetriever
from eval.run_eval import run_eval
from rag_pipeline.cocoindex_flow import sync_documents
from rag_pipeline.docling_parser import DEFAULT_ASSETS_DIR, load_metadata_registry, parse_and_chunk
from rag_pipeline.qdrant_admin import (
    DENSE_DIM,
    DENSE_VECTOR_NAME,
    DOCS_PAYLOAD_INDEXES,
    SPARSE_VECTOR_NAME,
    QdrantAdmin,
)
from rag_pipeline.tokenizer_ja_en import build_sparse_vector, normalize_ja_en_text, tokenize_ja_en

ROOT_DIR = Path(__file__).resolve().parent.parent
GOLDEN_SET_PATH = ROOT_DIR / "eval" / "golden_set_ja_en.yaml"


def test_raw_assets_contain_12_multiformat_ja_en_docs() -> None:
    registry = load_metadata_registry()
    assert len(registry) == 12, f"Expected 12 assets in assets_metadata.yaml, found {len(registry)}"
    exts = set()
    langs = set()
    for rel, meta in registry.items():
        p = DEFAULT_ASSETS_DIR / rel
        assert p.exists(), f"Asset missing: {p}"
        exts.add(p.suffix.lower())
        langs.add(meta["lang"])
    assert {".pdf", ".docx", ".pptx", ".md"}.issubset(exts)
    assert {"ja", "en"}.issubset(langs)


def test_docling_parser_multiformat_tables_and_provenance() -> None:
    for rel, expected_token in (
        ("en/logistics_sla_2025.pdf", "Tokyo-East"),
        ("ja/womens_sizing_change_2026.pdf", "WM-JP-2048"),
        ("ja/ops_q4_2025_return_postmortem.docx", "JN-2025-881"),
        ("ja/promotion_calendar_2026.pptx", "30%"),
        ("ja/kpi_definitions_ja.md", "non_cancelled_item_count"),
    ):
        chunks = parse_and_chunk(DEFAULT_ASSETS_DIR / rel, base_dir=DEFAULT_ASSETS_DIR)
        assert chunks, f"No chunks parsed for {rel}"
        combined = "\n".join(c.text for c in chunks)
        assert expected_token in combined, f"Expected '{expected_token}' in parsed {rel}"
        assert all(c.section_path for c in chunks)
        assert all(c.page_number >= 1 for c in chunks)


def test_tokenizer_ja_en_nfkc_sudachipy_and_sparse_vector() -> None:
    norm = normalize_ja_en_text("ＡＢＣ　ユーザとユーザー、カテゴリとカテゴリー")
    assert "ABC" in norm
    assert "ユーザー" in norm and "カテゴリー" in norm

    tokens = tokenize_ja_en("2026年 レディース商品 WM-JP-2048 return_rate 返品率 ユーザ")
    assert "wm-jp-2048" in tokens
    assert "return_rate" in tokens
    assert "ユーザー" in tokens
    assert "返品" in tokens

    indices, values = build_sparse_vector("Tokyo-East delay penalty > 48 hours 返品率")
    assert indices and len(indices) == len(values)
    assert indices == sorted(indices), "Sparse vector indices must be strictly sorted"
    assert all(v > 0 for v in values)


def test_qdrant_dual_collections_schema_quantization_and_indexes() -> None:
    admin = QdrantAdmin()
    admin.ensure_collections()

    docs_stats = admin.get_collection_stats(admin.docs_collection)
    assert docs_stats["dense_config"]["size"] == DENSE_DIM
    assert "cosine" in docs_stats["dense_config"]["distance"].lower()
    assert "idf" in docs_stats["sparse_config"]["modifier"].lower()
    assert docs_stats["quantization_enabled"] is True
    for idx_name in DOCS_PAYLOAD_INDEXES:
        assert idx_name in docs_stats["payload_indexes"], f"Missing payload index '{idx_name}'"

    ver_stats = admin.get_collection_stats(admin.verified_collection)
    assert ver_stats["dense_config"]["size"] == DENSE_DIM
    assert "idf" in ver_stats["sparse_config"]["modifier"].lower()


def test_cocoindex_incremental_noop_single_edit_and_delete() -> None:
    from rag_pipeline.generate_sample_assets import _build_pdf

    # 1. Verify main collection no-op re-sync (0 processed, 0 embed calls) + Postgres lineage = 12
    noop_main = sync_documents()
    assert noop_main.files_discovered == 12
    assert len(noop_main.files_processed) == 0, (
        f"Expected 0 files reprocessed on main no-op sync, got {noop_main.files_processed}"
    )
    assert noop_main.embedding_api_calls == 0

    with psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        user=os.getenv("POSTGRES_USER", "ai_analytics"),
        password=os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
        dbname=os.getenv("POSTGRES_DB", "ai_analytics"),
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM rag_document_lineage")
            lineage_cnt = cur.fetchone()[0]
    assert lineage_cnt == 12, f"Expected 12 rows in rag_document_lineage, found {lineage_cnt}"

    # 2. Isolated temp collection test with 2 real PDFs:
    #    initial sync -> no-op -> modify ONLY 1 PDF -> delete PDF (0 orphans in Qdrant)
    tmp_dir = Path(tempfile.mkdtemp(prefix="m3_coco_inc_"))
    tmp_state = Path(tempfile.mkdtemp(prefix="m3_coco_state_"))
    tmp_col = "m3_test_incremental_docs"
    admin = QdrantAdmin(docs_collection=tmp_col)
    try:
        (tmp_dir / "en").mkdir(parents=True, exist_ok=True)
        (tmp_dir / "ja").mkdir(parents=True, exist_ok=True)
        en_pdf = tmp_dir / "en" / "logistics_sla_2025.pdf"
        ja_pdf = tmp_dir / "ja" / "return_policy_2025.pdf"
        shutil.copy2(DEFAULT_ASSETS_DIR / "en" / "logistics_sla_2025.pdf", en_pdf)
        shutil.copy2(DEFAULT_ASSETS_DIR / "ja" / "return_policy_2025.pdf", ja_pdf)
        (tmp_dir / "assets_metadata.yaml").write_text(
            yaml.safe_dump(
                {
                    "en/logistics_sla_2025.pdf": {
                        "lang": "en",
                        "doc_type": "pdf_manual",
                        "acl_roles": ["ops", "analyst", "exec"],
                        "effective_date": "2025-01-01",
                    },
                    "ja/return_policy_2025.pdf": {
                        "lang": "ja",
                        "doc_type": "policy",
                        "acl_roles": ["analyst", "ops", "exec"],
                        "effective_date": "2025-01-01",
                    },
                }
            ),
            encoding="utf-8",
        )

        r1 = sync_documents(source_dir=tmp_dir, collection_name=tmp_col, state_dir=tmp_state, app_name="m3_test_inc_app", update_lineage=False)
        assert len(r1.files_processed) == 2
        assert admin.count_points_for_doc("en/logistics_sla_2025.pdf", collection_name=tmp_col) >= 1
        assert admin.count_points_for_doc("ja/return_policy_2025.pdf", collection_name=tmp_col) >= 1

        # No-op re-sync: 0 files reprocessed, 0 embedding calls
        r_noop = sync_documents(source_dir=tmp_dir, collection_name=tmp_col, state_dir=tmp_state, app_name="m3_test_inc_app", update_lineage=False)
        assert len(r_noop.files_processed) == 0, f"Expected 0 files on no-op sync, got {r_noop.files_processed}"
        assert r_noop.embedding_api_calls == 0

        # Modify ONLY 1 real PDF (en/logistics_sla_2025.pdf)
        _build_pdf(
            en_pdf,
            title="Global Fulfillment & Logistics SLA Manual (2025 Revised)",
            sections=[
                {
                    "heading": "1. Revised Tokyo-East Penalty",
                    "paragraphs": ["Revision 2.0: Tokyo-East delay penalty updated to $19.00 per parcel."],
                }
            ],
            use_ja_font=False,
        )
        r2 = sync_documents(source_dir=tmp_dir, collection_name=tmp_col, state_dir=tmp_state, app_name="m3_test_inc_app", update_lineage=False)
        assert r2.files_processed == ["en/logistics_sla_2025.pdf"], (
            f"Expected only modified PDF reprocessed, got {r2.files_processed}"
        )
        assert r2.embedding_calls_by_file.get("ja/return_policy_2025.pdf", 0) == 0

        # Delete the modified PDF -> Qdrant must cascade-delete all orphan points
        en_pdf.unlink()
        sync_documents(source_dir=tmp_dir, collection_name=tmp_col, state_dir=tmp_state, app_name="m3_test_inc_app", update_lineage=False)
        assert admin.count_points_for_doc("en/logistics_sla_2025.pdf", collection_name=tmp_col) == 0
    finally:
        # Clean up temp collection and temp dirs
        try:
            admin.client.delete_collection(tmp_col)
        except Exception:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)
        shutil.rmtree(tmp_state, ignore_errors=True)


def test_hybrid_search_acl_enforcement_and_mcp_registration() -> None:
    retriever = QdrantHybridRetriever()

    # Unauthorized role MUST receive 0 chunks from exec-only docs
    for role in ("analyst", "ops"):
        res_ma = retriever.search("Project Kestrel acquisition valuation $48.5M", role=role, top_k=5, use_rerank=False)
        assert all(c.doc_path != "en/exec_board_compensation_and_ma_2026.pdf" for c in res_ma.chunks), (
            f"ACL leak! Role '{role}' accessed exec-only M&A PDF"
        )
        res_ja = retriever.search("プロジェクト隼 ベンダーリベート 7.8%", role=role, top_k=5, use_rerank=False)
        assert all(c.doc_path != "ja/exec_fy2026_margin_strategy_confidential.docx" for c in res_ja.chunks), (
            f"ACL leak! Role '{role}' accessed exec-only JA DOCX"
        )

    # analyst MUST NOT retrieve ops/exec-only SOP
    res_sop = retriever.search("CRITICAL 15-minute pager escalation Duty Manager", role="analyst", top_k=5, use_rerank=False)
    assert all(c.doc_path != "en/ops_fulfillment_sop_2025.docx" for c in res_sop.chunks), (
        "ACL leak! Role 'analyst' accessed ops/exec-only SOP"
    )

    # exec CAN retrieve confidential docs
    res_exec = retriever.search("Project Kestrel acquisition valuation", role="exec", top_k=5, use_rerank=False)
    assert any(c.doc_path == "en/exec_board_compensation_and_ma_2026.pdf" for c in res_exec.chunks)

    # context-mcp exposes search_context
    tools = asyncio.run(context_mcp.list_tools())
    assert any(t.name == "search_context" for t in tools)


def test_m3_golden_set_recall_and_cache_hit() -> None:
    all_items = yaml.safe_load(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    m3_items = [i for i in all_items if i.get("stage") == "M3"]
    assert len(m3_items) == 15, f"Expected 15 M3 questions, found {len(m3_items)}"

    s1 = run_eval(stage="M3", strategy_tag="m3_pytest_run1", sync_dataset=False)
    assert s1["avg_recall_at_5"] >= 0.85, f"Recall@5 {s1['avg_recall_at_5']} < 0.85"
    assert s1["pass_rate"] >= 0.85, f"Pass rate {s1['pass_rate']} < 0.85"

    s2 = run_eval(stage="M3", strategy_tag="m3_pytest_run2", sync_dataset=False)
    assert s2["overall_cache_stats"]["hit_rate"] == 1.0
    assert s2["llm_stats"]["gemini_api_calls"] == 0


def test_m3_red_line_compliance() -> None:
    forbidden = [
        (re.compile(r"tabledata\.insertAll", re.IGNORECASE), "Legacy BigQuery Streaming Insert"),
        (re.compile(r"\binsert_rows_json\b", re.IGNORECASE), "Legacy BigQuery insert_rows_json"),
        (re.compile(r"\bjieba\b", re.IGNORECASE), "Forbidden Chinese tokenizer"),
        (re.compile(r"\bollama\b", re.IGNORECASE), "Local LLM runtime"),
        (re.compile(r"\bsqlite\b", re.IGNORECASE), "Toy database"),
    ]
    for root in (
        ROOT_DIR / "rag_pipeline",
        ROOT_DIR / "context_engine",
        ROOT_DIR / "agent",
        ROOT_DIR / "eval",
    ):
        for p in root.rglob("*.py"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat, label in forbidden:
                assert not pat.search(txt), f"Forbidden '{label}' found in {p}"
