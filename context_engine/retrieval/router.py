"""Unified Retrieval Router for M6 3-Way Strategy Selection (EDD v2.1).

Dispatches `search_context(strategy=...)` across:
- `hybrid`: Qdrant Dense + Sparse BM25 + RRF + ACL + cached listwise rerank (M3)
- `tree_index`: Minimal Docling section tree + Gemini `fast` navigator + ACL (M6)
- `llm_wiki`: Pre-compiled Karpathy LLM Wiki + Gemini `fast` catalog nav + ACL (M6)
- `auto`: Loads empirical winner from `eval/m6_default_strategy.json` (or env override)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from agent.llm import GeminiGateway
from agent.observability import ObservabilityManager
from context_engine.retrieval.qdrant_hybrid import HybridSearchResult, QdrantHybridRetriever
from context_engine.retrieval.tree_index import TreeIndexRetriever
from context_engine.retrieval.wiki_compiler import LLMWikiRetriever

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SUPPORTED_STRATEGIES = ("hybrid", "tree_index", "llm_wiki")
DEFAULT_STRATEGY_CONFIG_PATH = ROOT_DIR / "eval" / "m6_default_strategy.json"


def get_default_strategy(config_path: Path = DEFAULT_STRATEGY_CONFIG_PATH) -> str:
    env_override = (os.getenv("DEFAULT_RETRIEVAL_STRATEGY") or "").strip().lower()
    if env_override in SUPPORTED_STRATEGIES:
        return env_override
    cfg = Path(config_path)
    if cfg.exists():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            val = str(data.get("default_strategy") or "").strip().lower()
            if val in SUPPORTED_STRATEGIES:
                return val
        except Exception:
            pass
    return "hybrid"


def save_default_strategy(
    strategy: str,
    metadata: Optional[dict[str, Any]] = None,
    config_path: Path = DEFAULT_STRATEGY_CONFIG_PATH,
) -> Path:
    norm = (strategy or "").strip().lower()
    if norm not in SUPPORTED_STRATEGIES:
        raise ValueError(f"Unsupported strategy '{strategy}'. Expected one of {SUPPORTED_STRATEGIES}.")
    payload = {
        "default_strategy": norm,
        "metadata": dict(metadata or {}),
    }
    cfg = Path(config_path)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg


class RetrievalRouter:
    """Lazy dispatcher across `hybrid`, `tree_index`, and `llm_wiki` strategies."""

    def __init__(
        self,
        gateway: Optional[GeminiGateway] = None,
        observability: Optional[ObservabilityManager] = None,
        hybrid_retriever: Optional[QdrantHybridRetriever] = None,
        tree_retriever: Optional[TreeIndexRetriever] = None,
        wiki_retriever: Optional[LLMWikiRetriever] = None,
        default_config_path: Path = DEFAULT_STRATEGY_CONFIG_PATH,
    ) -> None:
        self.observability = observability or ObservabilityManager()
        self.gateway = gateway or GeminiGateway(observability=self.observability)
        self.default_config_path = Path(default_config_path)
        self._hybrid = hybrid_retriever
        self._tree = tree_retriever
        self._wiki = wiki_retriever

    @property
    def hybrid_retriever(self) -> QdrantHybridRetriever:
        if self._hybrid is None:
            self._hybrid = QdrantHybridRetriever(gateway=self.gateway, observability=self.observability)
        return self._hybrid

    @property
    def tree_retriever(self) -> TreeIndexRetriever:
        if self._tree is None:
            self._tree = TreeIndexRetriever(gateway=self.gateway, observability=self.observability)
        return self._tree

    @property
    def wiki_retriever(self) -> LLMWikiRetriever:
        if self._wiki is None:
            self._wiki = LLMWikiRetriever(gateway=self.gateway, observability=self.observability)
        return self._wiki

    def resolve_strategy(self, strategy: Optional[str]) -> str:
        raw = (strategy or "auto").strip().lower()
        if raw in ("", "auto"):
            return get_default_strategy(self.default_config_path)
        if raw not in SUPPORTED_STRATEGIES:
            raise ValueError(
                f"Unsupported retrieval strategy '{strategy}'. Expected one of {SUPPORTED_STRATEGIES + ('auto',)}."
            )
        return raw

    def search(
        self,
        query: str,
        role: str,
        strategy: Optional[str] = "auto",
        top_k: int = 5,
        lang_filter: Optional[str] = None,
        doc_type_filter: Optional[str] = None,
        use_rerank: bool = True,
    ) -> HybridSearchResult:
        resolved = self.resolve_strategy(strategy)
        if resolved == "hybrid":
            return self.hybrid_retriever.search(
                query=query,
                role=role,
                top_k=top_k,
                lang_filter=lang_filter,
                doc_type_filter=doc_type_filter,
                use_rerank=use_rerank,
            )
        if resolved == "tree_index":
            return self.tree_retriever.search(
                query=query,
                role=role,
                top_k=top_k,
                lang_filter=lang_filter,
                doc_type_filter=doc_type_filter,
                use_rerank=use_rerank,
            )
        return self.wiki_retriever.search(
            query=query,
            role=role,
            top_k=top_k,
            lang_filter=lang_filter,
            doc_type_filter=doc_type_filter,
            use_rerank=use_rerank,
        )
