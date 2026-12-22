"""Bilingual JA/EN Text Normalization, SudachiPy Tokenizer & Sparse Vector Builder (EDD v2.1).

Strictly Japanese + English first-class design:
- NFKC normalization (full-width/half-width ASCII & katakana unification).
- Japanese katakana long-vowel synonym canonicalization (e.g., ユーザ/ユーザー, カテゴリ/カテゴリー).
- SudachiPy morphological analysis combining SplitMode.C (compound/proper nouns) and
  SplitMode.A (short sub-word units) using content-word `normalized_form()` lemmas.
- English lowercase alphanumeric/SKU/snake_case extraction with stopword filtering.
- Deterministic CRC32-hashed sublinear TF sparse vector formatted for Qdrant `Modifier.IDF`.
"""

from __future__ import annotations

import math
import re
import unicodedata
import zlib
from collections import Counter
from typing import Optional

from sudachipy import Dictionary, Tokenizer

# Katakana long-vowel / spelling variant canonicalization map
_JA_SYNONYM_MAP: dict[str, str] = {
    "ユーザ": "ユーザー",
    "カテゴリ": "カテゴリー",
    "ポリシ": "ポリシー",
    "レポト": "レポート",
    "レポ-ト": "レポート",
    "オペレション": "オペレーション",
    "プロモション": "プロモーション",
    "マスタ": "マスター",
    "マネジャ": "マネージャー",
    "メニュ": "メニュー",
    "データベス": "データベース",
    "サバ": "サーバー",
    "ベンダーリベイト": "ベンダーリベート",
    "サイズ変更": "サイズ改定",
}

_CONTENT_POS_PREFIXES = ("名詞", "動詞", "形容詞", "形状詞", "副詞")

_EN_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "else",
        "when",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "in",
        "out",
        "on",
        "off",
        "over",
        "under",
        "of",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "as",
        "not",
        "no",
        "what",
        "which",
        "who",
        "whom",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
    }
)

_EN_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-.%$¥]*")
_JA_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_PUNCT_TRIM = ".,;:!?()[]{}'\"`"

_sudachi_tokenizer: Optional[Tokenizer] = None


def _get_tokenizer() -> Tokenizer:
    global _sudachi_tokenizer
    if _sudachi_tokenizer is None:
        dictionary = Dictionary(dict="core")
        if hasattr(dictionary, "tokenizer"):
            _sudachi_tokenizer = dictionary.tokenizer()
        else:
            _sudachi_tokenizer = dictionary.create()
    return _sudachi_tokenizer


def normalize_ja_en_text(text: str) -> str:
    """Apply NFKC normalization and Japanese katakana long-vowel canonicalization."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text)
    # Normalize common dash characters between Japanese/alphanumeric tokens
    norm = norm.replace("−", "-").replace("‐", "-").replace("–", "-")
    for variant, canonical in _JA_SYNONYM_MAP.items():
        if variant in norm:
            norm = norm.replace(variant, canonical)
    return norm


def _simple_en_stem(token: str) -> str:
    """Lightweight English suffix normalization without altering codes/SKUs."""
    if any(ch.isdigit() for ch in token) or "_" in token or "-" in token:
        return token
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("es") and not token.endswith("ss"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _extract_ja_tokens(text: str) -> list[str]:
    tokenizer = _get_tokenizer()
    tokens: list[str] = []
    # Keep chunks well within SudachiPy's max input byte size (~49KB)
    for start in range(0, len(text), 4000):
        segment = text[start : start + 4000]
        if not segment.strip():
            continue
        for mode in (Tokenizer.SplitMode.C, Tokenizer.SplitMode.A):
            for morph in tokenizer.tokenize(segment, mode):
                pos = morph.part_of_speech()
                if not pos or not pos[0].startswith(_CONTENT_POS_PREFIXES):
                    continue
                if pos[0] == "名詞" and len(pos) > 1 and pos[1] == "数詞":
                    lemma = morph.surface().strip().lower()
                else:
                    lemma = (morph.normalized_form() or morph.surface()).strip().lower()
                lemma = lemma.strip(_PUNCT_TRIM)
                if not lemma or len(lemma) == 0:
                    continue
                # Skip single hiragana particles/fillers
                if len(lemma) == 1 and "\u3040" <= lemma <= "\u309f":
                    continue
                lemma = _JA_SYNONYM_MAP.get(lemma, lemma)
                tokens.append(lemma)
    return tokens


def tokenize_ja_en(text: str) -> list[str]:
    """Tokenize mixed JA/EN text into normalized lexical terms for sparse BM25."""
    norm = normalize_ja_en_text(text)
    if not norm.strip():
        return []

    tokens: list[str] = []
    lower_norm = norm.lower()

    # 1. Extract English / SKU / SQL identifier / numeric tokens
    for match in _EN_TOKEN_RE.findall(lower_norm):
        tok = match.strip(_PUNCT_TRIM)
        if not tok or tok in _EN_STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        tokens.append(tok)
        stemmed = _simple_en_stem(tok)
        if stemmed != tok and len(stemmed) >= 2:
            tokens.append(stemmed)
        # Also emit individual sub-tokens for hyphenated/underscored SKUs & identifiers
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]+", tok):
                part = part.strip(_PUNCT_TRIM)
                if len(part) >= 2 and part not in _EN_STOPWORDS:
                    tokens.append(part)

    # 2. Extract Japanese morphological lemmas (SplitMode.C + SplitMode.A)
    if _JA_CHAR_RE.search(norm):
        tokens.extend(_extract_ja_tokens(norm))

    return tokens


def term_to_index(term: str) -> int:
    """Deterministic non-negative 31-bit integer index for a lexical term."""
    return zlib.crc32(term.encode("utf-8")) & 0x7FFFFFFF


def build_sparse_vector(text: str) -> tuple[list[int], list[float]]:
    """Build sorted `(indices, values)` sublinear-TF sparse vector for Qdrant `Modifier.IDF`."""
    tokens = tokenize_ja_en(text)
    if not tokens:
        return [], []

    counts: Counter[int] = Counter()
    for tok in tokens:
        counts[term_to_index(tok)] += 1

    sorted_items = sorted(counts.items(), key=lambda kv: kv[0])
    indices = [idx for idx, _ in sorted_items]
    values = [round(1.0 + math.log(tf), 6) for _, tf in sorted_items]
    return indices, values
