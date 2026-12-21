"""Pure Gemini API Free Tier Gateway (EDD v2.1).

Strictly Gemini API only (no local LLM runtimes).
All Gemini generate and embedding requests pass through this gateway with:
- Model tiering (`fast` vs `reasoning` vs `embedding`) with safe fallbacks.
- Deterministic PostgreSQL SHA-256 content-addressed cache (`execution_cache`).
- Thread-safe token-bucket rate limiting (RPM + TPM) applied ONLY on cache miss.
- Exponential backoff with full jitter on transient 429/503/504 errors.
- Langfuse v4 (OTel) generation observation & token tracking.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from google import genai
from google.genai import types

from agent.cache import PostgresExecutionCache
from agent.observability import ObservabilityManager

logger = logging.getLogger(__name__)


class TokenBucketRateLimiter:
    """Thread-safe dual token bucket enforcing RPM and TPM limits."""

    def __init__(self, rpm: float = 12.0, tpm: float = 200_000.0) -> None:
        self.rpm = max(float(rpm), 1.0)
        self.tpm = max(float(tpm), 100.0)
        self._req_tokens = self.rpm
        self._tok_tokens = self.tpm
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_refill)
        self._last_refill = now
        self._req_tokens = min(self.rpm, self._req_tokens + elapsed * (self.rpm / 60.0))
        self._tok_tokens = min(self.tpm, self._tok_tokens + elapsed * (self.tpm / 60.0))

    def acquire(self, estimated_tokens: int = 256) -> float:
        """Block until 1 request permit and estimated_tokens are available. Returns waited seconds."""
        needed_tokens = max(1.0, min(float(estimated_tokens), self.tpm))
        total_wait = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                self._refill(now)
                if self._req_tokens >= 1.0 and self._tok_tokens >= needed_tokens:
                    self._req_tokens -= 1.0
                    self._tok_tokens -= needed_tokens
                    return total_wait

                req_deficit = max(0.0, 1.0 - self._req_tokens)
                tok_deficit = max(0.0, needed_tokens - self._tok_tokens)
                wait_req = req_deficit / (self.rpm / 60.0)
                wait_tok = tok_deficit / (self.tpm / 60.0)
                sleep_for = max(0.05, min(max(wait_req, wait_tok), 30.0))

            time.sleep(sleep_for)
            total_wait += sleep_for


def _estimate_tokens(text: str) -> int:
    # Conservative estimate for JA/EN mixed text (~1 token per 2 chars)
    return max(1, len(text) // 2 + 16)


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        marker in msg
        for marker in (
            "429",
            "RESOURCE_EXHAUSTED",
            "503",
            "UNAVAILABLE",
            "504",
            "DEADLINE_EXCEEDED",
            "TIMEOUT",
            "TIMED OUT",
            "CONNECTION",
        )
    )


def _is_model_unavailable_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return "404" in msg or "NOT_FOUND" in msg or "NO LONGER AVAILABLE" in msg


@dataclass
class LLMResponse:
    text: str
    model: str
    tier: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cache_hit: bool
    cloud_api_called: bool
    cloud_tokens_consumed: int
    tokens_saved: int
    latency_ms: int
    cache_key: str


@dataclass
class EmbedResponse:
    embeddings: list[list[float]]
    model: str
    dimensions: int
    cache_hits: int
    cache_misses: int
    cloud_api_calls: int
    cache_hit_rate: float


@dataclass
class GatewayStats:
    total_generate_calls: int = 0
    generate_cache_hits: int = 0
    generate_cache_misses: int = 0
    total_embed_items: int = 0
    embed_cache_hits: int = 0
    embed_cache_misses: int = 0
    gemini_api_calls: int = 0
    gemini_cloud_tokens: int = 0
    tokens_saved: int = 0

    def to_dict(self) -> dict[str, Any]:
        total_ops = self.total_generate_calls + self.total_embed_items
        total_hits = self.generate_cache_hits + self.embed_cache_hits
        return {
            "total_generate_calls": self.total_generate_calls,
            "generate_cache_hits": self.generate_cache_hits,
            "generate_cache_misses": self.generate_cache_misses,
            "total_embed_items": self.total_embed_items,
            "embed_cache_hits": self.embed_cache_hits,
            "embed_cache_misses": self.embed_cache_misses,
            "cache_hit_rate": round((total_hits / total_ops) if total_ops else 0.0, 6),
            "gemini_api_calls": self.gemini_api_calls,
            "gemini_cloud_tokens": self.gemini_cloud_tokens,
            "tokens_saved": self.tokens_saved,
        }


class GeminiGateway:
    """Unified gateway for all Gemini API Free Tier LLM and Embedding calls."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache: Optional[PostgresExecutionCache] = None,
        observability: Optional[ObservabilityManager] = None,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        client: Optional[genai.Client] = None,
        max_retries: int = 2,
        base_backoff_s: float = 0.8,
        max_backoff_s: float = 5.0,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.cache = cache or PostgresExecutionCache()
        self.observability = observability or ObservabilityManager()
        rpm = float(os.getenv("GEMINI_RPM_LIMIT", "12"))
        tpm = float(os.getenv("GEMINI_TPM_LIMIT", "200000"))
        self.rate_limiter = rate_limiter or TokenBucketRateLimiter(rpm=rpm, tpm=tpm)
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s
        self.max_backoff_s = max_backoff_s

        fast_primary = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
        reasoning_primary = os.getenv("GEMINI_REASONING_MODEL", "gemini-2.5-flash")
        self.embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

        self.tier_models: dict[str, list[str]] = {
            "fast": [fast_primary, *[m for m in ("gemini-2.5-flash",) if m != fast_primary]],
            "reasoning": [reasoning_primary, *[m for m in ("gemini-3.5-flash-lite",) if m != reasoning_primary]],
        }

        self._client = client
        self._lock = threading.Lock()
        self._stats = GatewayStats()

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY is not set.")
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=30_000),
            )
        return self._client

    def _backoff_sleep(self, attempt: int) -> None:
        cap = min(self.max_backoff_s, self.base_backoff_s * (2 ** attempt))
        delay = random.uniform(0.25 * cap, cap)
        time.sleep(delay)

    def generate(
        self,
        prompt: str,
        tier: str = "fast",
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        response_mime_type: Optional[str] = None,
        trace_name: str = "gemini_generate",
    ) -> LLMResponse:
        if tier not in self.tier_models:
            raise ValueError(f"Unsupported Gemini tier '{tier}'. Expected one of {list(self.tier_models)}.")

        models = self.tier_models[tier]
        primary_model = models[0]
        cache_payload = {
            "tier": tier,
            "primary_model": primary_model,
            "system_instruction": system_instruction or "",
            "prompt": prompt,
            "temperature": round(float(temperature), 4),
            "response_mime_type": response_mime_type or "",
        }
        cache_key = PostgresExecutionCache.compute_key("llm_generate", cache_payload)

        t0 = time.perf_counter()
        cached = self.cache.get("llm_generate", cache_key)
        if cached is not None:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            in_tok = int(cached.get("input_tokens", 0))
            out_tok = int(cached.get("output_tokens", 0))
            tot_tok = int(cached.get("total_tokens", in_tok + out_tok))
            used_model = str(cached.get("model", primary_model))

            with self._lock:
                self._stats.total_generate_calls += 1
                self._stats.generate_cache_hits += 1
                self._stats.tokens_saved += tot_tok

            with self.observability.generation_span(
                name=trace_name,
                model=used_model,
                input=prompt,
                metadata={"tier": tier, "cache_hit": True, "cache_key": cache_key},
            ) as gen:
                if gen is not None:
                    gen.update(
                        output=cached["text"],
                        usage_details={"input": in_tok, "output": out_tok, "total": tot_tok},
                        metadata={"tier": tier, "cache_hit": True, "cloud_tokens_consumed": 0},
                    )

            return LLMResponse(
                text=cached["text"],
                model=used_model,
                tier=tier,
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
                cache_hit=True,
                cloud_api_called=False,
                cloud_tokens_consumed=0,
                tokens_saved=tot_tok,
                latency_ms=elapsed_ms,
                cache_key=cache_key,
            )

        # Cache miss: invoke Gemini with token-bucket rate limiting and exponential backoff
        est_tokens = _estimate_tokens((system_instruction or "") + prompt)
        cfg_kwargs: dict[str, Any] = {"temperature": float(temperature)}
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction
        if response_mime_type:
            cfg_kwargs["response_mime_type"] = response_mime_type
        gen_config = types.GenerateContentConfig(**cfg_kwargs)

        last_err: Optional[Exception] = None
        response = None
        used_model = primary_model

        for model_name in models:
            used_model = model_name
            for attempt in range(self.max_retries + 1):
                self.rate_limiter.acquire(est_tokens)
                try:
                    with self._lock:
                        self._stats.gemini_api_calls += 1
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=gen_config,
                    )
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    if _is_model_unavailable_error(exc):
                        logger.warning("Gemini model %s unavailable, trying fallback: %s", model_name, exc)
                        break
                    if _is_retryable_error(exc) and attempt < self.max_retries:
                        logger.warning(
                            "Gemini call failed on %s (attempt %d/%d), backing off: %s",
                            model_name,
                            attempt + 1,
                            self.max_retries + 1,
                            exc,
                        )
                        self._backoff_sleep(attempt)
                        continue
                    logger.warning("Gemini model %s failed non-retryably or exhausted retries: %s", model_name, exc)
                    break
            if response is not None:
                break

        if response is None:
            raise RuntimeError(f"All Gemini models for tier '{tier}' failed. Last error: {last_err}")

        text = (response.text or "").strip()
        usage = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        tot_tok = int(getattr(usage, "total_token_count", 0) or (in_tok + out_tok))
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        with self._lock:
            self._stats.total_generate_calls += 1
            self._stats.generate_cache_misses += 1
            self._stats.gemini_cloud_tokens += tot_tok

        self.cache.set(
            namespace="llm_generate",
            cache_key=cache_key,
            model_or_target=used_model,
            response_json={
                "text": text,
                "model": used_model,
                "tier": tier,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": tot_tok,
            },
            tokens_saved=0,
        )

        with self.observability.generation_span(
            name=trace_name,
            model=used_model,
            input=prompt,
            metadata={"tier": tier, "cache_hit": False, "cache_key": cache_key},
        ) as gen:
            if gen is not None:
                gen.update(
                    output=text,
                    usage_details={"input": in_tok, "output": out_tok, "total": tot_tok},
                    metadata={"tier": tier, "cache_hit": False, "cloud_tokens_consumed": tot_tok},
                )

        return LLMResponse(
            text=text,
            model=used_model,
            tier=tier,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            cache_hit=False,
            cloud_api_called=True,
            cloud_tokens_consumed=tot_tok,
            tokens_saved=0,
            latency_ms=elapsed_ms,
            cache_key=cache_key,
        )

    def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int = 1536,
    ) -> EmbedResponse:
        if not texts:
            return EmbedResponse(
                embeddings=[],
                model=self.embedding_model,
                dimensions=output_dimensionality,
                cache_hits=0,
                cache_misses=0,
                cloud_api_calls=0,
                cache_hit_rate=1.0,
            )

        results: list[Optional[list[float]]] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_keys: list[str] = []
        hits = 0
        misses = 0
        api_calls = 0

        for idx, text in enumerate(texts):
            key = PostgresExecutionCache.compute_key(
                "llm_embed",
                {
                    "model": self.embedding_model,
                    "task_type": task_type,
                    "output_dimensionality": output_dimensionality,
                    "text": text,
                },
            )
            cached = self.cache.get("llm_embed", key)
            if cached is not None and "embedding" in cached:
                results[idx] = [float(x) for x in cached["embedding"]]
                hits += 1
            else:
                missing_indices.append(idx)
                missing_keys.append(key)
                misses += 1

        if missing_indices:
            missing_texts = [texts[i] for i in missing_indices]
            est_tokens = sum(_estimate_tokens(t) for t in missing_texts)
            embed_config = types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=output_dimensionality,
            )

            last_err: Optional[Exception] = None
            resp = None
            for attempt in range(self.max_retries + 1):
                self.rate_limiter.acquire(est_tokens)
                try:
                    api_calls += 1
                    with self._lock:
                        self._stats.gemini_api_calls += 1
                    resp = self.client.models.embed_content(
                        model=self.embedding_model,
                        contents=missing_texts,
                        config=embed_config,
                    )
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    if _is_retryable_error(exc) and attempt < self.max_retries:
                        self._backoff_sleep(attempt)
                        continue
                    raise

            if resp is None:
                raise RuntimeError(f"Gemini embedding failed: {last_err}")

            for pos, orig_idx in enumerate(missing_indices):
                vec = [float(x) for x in resp.embeddings[pos].values]
                results[orig_idx] = vec
                self.cache.set(
                    namespace="llm_embed",
                    cache_key=missing_keys[pos],
                    model_or_target=self.embedding_model,
                    response_json={
                        "embedding": vec,
                        "model": self.embedding_model,
                        "dimensions": len(vec),
                        "task_type": task_type,
                    },
                )

        with self._lock:
            self._stats.total_embed_items += len(texts)
            self._stats.embed_cache_hits += hits
            self._stats.embed_cache_misses += misses

        total = hits + misses
        return EmbedResponse(
            embeddings=[vec for vec in results if vec is not None],
            model=self.embedding_model,
            dimensions=output_dimensionality,
            cache_hits=hits,
            cache_misses=misses,
            cloud_api_calls=api_calls,
            cache_hit_rate=round((hits / total) if total else 1.0, 6),
        )

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return self._stats.to_dict()

    def reset_stats(self) -> None:
        with self._lock:
            self._stats = GatewayStats()
