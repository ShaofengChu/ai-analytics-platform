"""Retrieval strategies for Context Engineering (M3 Hybrid RAG, M6 Tree/Wiki)."""

from context_engine.retrieval.router import (
    DEFAULT_STRATEGY_CONFIG_PATH,
    SUPPORTED_STRATEGIES,
    RetrievalRouter,
    get_default_strategy,
    save_default_strategy,
)

__all__ = [
    "DEFAULT_STRATEGY_CONFIG_PATH",
    "SUPPORTED_STRATEGIES",
    "RetrievalRouter",
    "get_default_strategy",
    "save_default_strategy",
]
