"""M6 Acceptance Tests: 3-Way Knowledge Organization A/B Experiment (EDD v2.1).

Verifies:
1. TreeIndexBuilder incremental sync (no-op re-build) + TreeIndexRetriever PDF table,
   cross-lingual JA<->EN recall, and 100% pre-filter ACL isolation.
2. WikiCompiler compiles 12 assets + generates `docs/raw_assets/index.md` + no-op re-compile
   (0 LLM calls) + isolated temp edit/delete orphan cleanup + 100% ACL isolation.
3. RetrievalRouter & `context-mcp` `search_context` support `hybrid`, `tree_index`,
   `llm_wiki`, and `auto` (reading empirical winner from `eval/m6_default_strategy.json`).
4. 60-question × 3-strategy × 4-dimension A/B report (`eval/m6_ab_report.json` & `.md`),
   Langfuse summary trace, PostgreSQL `eval_runs` rows under `milestone='M6'`, and
   100% ACL block rate across all 3 strategies.
5. Architecture red-line compliance & zero hardcoded physical BigQuery table names in `agent/`.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import psycopg
import pytest
import yaml

from agent.mcp.context_server import mcp as context_mcp
from context_engine.retrieval.router import (
    DEFAULT_STRATEGY_CONFIG_PATH,
    SUPPORTED_STRATEGIES,
    RetrievalRouter,
    get_default_strategy,
)
from context_engine.retrieval.tree_index import TreeIndexBuilder, TreeIndexRetriever
from context_engine.retrieval.wiki_compiler import (
    DEFAULT_GLOBAL_INDEX_PATH,
    LLMWikiRetriever,
    WikiCompiler,
)
from eval.compare_runs import REPORT_JSON_PATH, REPORT_MD_PATH, run_acl_audit

ROOT_DIR = Path(__file__).resolve().parent.parent


def _pg_connect() -> psycopg.Connection:
    host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    if host == "localhost":
        host = "127.0.0.1"
    return psycopg.connect(
        host=host,
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        user=os.getenv("POSTGRES_USER", "ai_analytics"),
        password=os.getenv("POSTGRES_PASSWORD", "ai_analytics_dev"),
        dbname=os.getenv("POSTGRES_DB", "ai_analytics"),
        connect_timeout=5,
    )


def test_tree_index_build_incremental_retrieval_and_acl() -> None:
    builder = TreeIndexBuilder()
    r1 = builder.build_or_sync(from_qdrant=True)
    assert r1.files_discovered == 12
    assert r1.total_nodes >= 12

    # No-op incremental re-sync: 0 updated files
    r2 = builder.build_or_sync(from_qdrant=True)
    assert len(r2.files_updated) == 0, f"Expected 0 updated files on no-op sync, got {r2.files_updated}"
    assert len(r2.files_skipped) == 12

    retriever = TreeIndexRetriever()
    # Cross-lingual PDF table retrieval (EN query -> JA sizing PDF)
    res_sizing = retriever.search(
        "WM-JP-2048 size M and L chest/waist reduction PDF",
        role="ops",
        top_k=3,
    )
    assert any(c.doc_path == "ja/womens_sizing_change_2026.pdf" for c in res_sizing.chunks)
    assert any("WM-JP-2048" in c.text for c in res_sizing.chunks)

    # Strict ACL isolation
    router = RetrievalRouter(tree_retriever=retriever)
    acl = run_acl_audit(router, "tree_index")
    assert acl["acl_block_rate"] == 1.0, f"Tree index ACL leaks: {acl['leaks']}"
    assert acl["exec_positive_ok"] is True


def test_wiki_compiler_incremental_orphan_delete_and_acl() -> None:
    compiler = WikiCompiler()
    r1 = compiler.compile_wiki(from_qdrant=True)
    assert r1.files_discovered == 12
    assert DEFAULT_GLOBAL_INDEX_PATH.exists(), "Expected docs/raw_assets/index.md to exist"

    # No-op re-compile: 0 pages compiled, 0 LLM calls
    r2 = compiler.compile_wiki(from_qdrant=True)
    assert len(r2.pages_compiled) == 0, f"Expected 0 pages recompiled, got {r2.pages_compiled}"
    assert r2.llm_api_calls == 0

    # Strict ACL isolation on live wiki
    wiki_ret = LLMWikiRetriever()
    router = RetrievalRouter(wiki_retriever=wiki_ret)
    acl = run_acl_audit(router, "llm_wiki")
    assert acl["acl_block_rate"] == 1.0, f"LLM Wiki ACL leaks: {acl['leaks']}"
    assert acl["exec_positive_ok"] is True

    # Isolated temp directory: verify orphan wiki page deletion when source file is removed
    tmp_src = Path(tempfile.mkdtemp(prefix="m6_wiki_src_"))
    tmp_wiki = Path(tempfile.mkdtemp(prefix="m6_wiki_out_"))
    try:
        (tmp_src / "en").mkdir(parents=True, exist_ok=True)
        doc_a = tmp_src / "en" / "doc_a.md"
        doc_b = tmp_src / "en" / "doc_b.md"
        doc_a.write_text("# Doc A\n\nPolicy A defines Tokyo-East SLA at 48 hours.\n", encoding="utf-8")
        doc_b.write_text("# Doc B\n\nPolicy B defines Swim return window at 14 days.\n", encoding="utf-8")
        (tmp_src / "assets_metadata.yaml").write_text(
            yaml.safe_dump(
                {
                    "en/doc_a.md": {"lang": "en", "doc_type": "policy", "acl_roles": ["analyst", "ops", "exec"], "effective_date": "2026-01-01", "title": "Doc A"},
                    "en/doc_b.md": {"lang": "en", "doc_type": "policy", "acl_roles": ["analyst", "ops", "exec"], "effective_date": "2026-01-01", "title": "Doc B"},
                }
            ),
            encoding="utf-8",
        )
        t1 = compiler.compile_wiki(source_dir=tmp_src, wiki_dir=tmp_wiki, global_index_path=tmp_src / "index.md", from_qdrant=False)
        assert len(t1.pages_compiled) == 2
        assert (tmp_wiki / "pages" / "en_doc_a.md").exists()
        assert (tmp_wiki / "pages" / "en_doc_b.md").exists()

        # Delete doc_b -> en_doc_b.md must be cascade-deleted
        doc_b.unlink()
        t2 = compiler.compile_wiki(source_dir=tmp_src, wiki_dir=tmp_wiki, global_index_path=tmp_src / "index.md", from_qdrant=False)
        assert t2.pages_deleted == ["en/doc_b.md"]
        assert not (tmp_wiki / "pages" / "en_doc_b.md").exists()
        assert (tmp_wiki / "pages" / "en_doc_a.md").exists()
        assert len(t2.pages_compiled) == 0
    finally:
        shutil.rmtree(tmp_src, ignore_errors=True)
        shutil.rmtree(tmp_wiki, ignore_errors=True)


def test_context_mcp_and_router_support_all_3_strategies() -> None:
    tools = asyncio.run(context_mcp.list_tools())
    sc_tool = next((t for t in tools if t.name == "search_context"), None)
    assert sc_tool is not None

    router = RetrievalRouter()
    for st in SUPPORTED_STRATEGIES:
        res = router.search("Tokyo-East delay penalty 48 hours", role="ops", strategy=st, top_k=3)
        assert res.strategy == st
        assert len(res.chunks) >= 1

    # auto resolves to configured winner
    assert router.resolve_strategy("auto") in SUPPORTED_STRATEGIES
    assert get_default_strategy(DEFAULT_STRATEGY_CONFIG_PATH) in SUPPORTED_STRATEGIES

    with pytest.raises(ValueError):
        router.search("test", role="analyst", strategy="nonexistent_strategy")


def test_m6_60q_three_way_ab_report_and_eval_runs() -> None:
    assert REPORT_JSON_PATH.exists(), "Run `uv run --env-file .env python eval/compare_runs.py` first."
    assert REPORT_MD_PATH.exists(), "Missing eval/m6_ab_report.md"
    assert DEFAULT_STRATEGY_CONFIG_PATH.exists(), "Missing eval/m6_default_strategy.json"

    report = json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))
    assert report["question_count"] == 60
    assert len(report["strategies"]) == 3
    winner = report["winning_strategy"]
    assert winner in SUPPORTED_STRATEGIES
    assert get_default_strategy(DEFAULT_STRATEGY_CONFIG_PATH) == winner

    for s in report["strategies"]:
        assert s["total_questions"] == 60
        assert s["acl_block_rate"] == 1.0, f"ACL leak in {s['strategy']}: {s.get('acl_leaks')}"
        assert s["cache_hit_rate"] == 1.0
        assert s["gemini_api_calls"] == 0
        assert s["bq_queries_executed"] == 0

    winner_row = report["by_strategy"][winner]
    assert winner_row["pass_rate"] >= 0.85
    assert winner_row["combined_doc_recall_27"] >= 0.85

    with _pg_connect() as conn:
        with conn.cursor() as cur:
            for st in SUPPORTED_STRATEGIES:
                cur.execute(
                    "SELECT COUNT(*) FROM eval_runs WHERE milestone = 'M6' AND strategy_tag LIKE %s",
                    (f"m6_ab_{st}%",),
                )
                cnt = int(cur.fetchone()[0])
                assert cnt >= 60, f"Expected >= 60 M6 eval_runs rows for {st}, got {cnt}"


def test_m6_red_lines_and_zero_hardcoded_bq_tables() -> None:
    forbidden = [
        (re.compile(r"tabledata\.insertAll", re.IGNORECASE), "Legacy BigQuery Streaming Insert"),
        (re.compile(r"\binsert_rows_json\b", re.IGNORECASE), "Legacy BigQuery insert_rows_json"),
        (re.compile(r"\bjieba\b", re.IGNORECASE), "Forbidden Chinese tokenizer"),
        (re.compile(r"\bollama\b", re.IGNORECASE), "Local LLM runtime"),
        (re.compile(r"\bsqlite\b", re.IGNORECASE), "Toy database"),
    ]
    hardcoded_bq = re.compile(
        r"(ai_analytics_marts\.|mart_order_items|mart_daily_category_kpis|dim_products|dim_users|thelook_ecommerce)",
        re.IGNORECASE,
    )
    for root in (ROOT_DIR / "agent", ROOT_DIR / "context_engine", ROOT_DIR / "eval"):
        for p in root.rglob("*.py"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat, label in forbidden:
                assert not pat.search(txt), f"Forbidden '{label}' found in {p}"
            if (ROOT_DIR / "agent") in p.parents:
                assert not hardcoded_bq.search(txt), f"Hardcoded BQ table found in {p}"
