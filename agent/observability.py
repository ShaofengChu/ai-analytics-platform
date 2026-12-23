"""Langfuse v3 / OpenTelemetry Observability Baseline (EDD v2.1).

Uses Langfuse Python SDK v4 (OTel-based) which is compatible with
self-hosted Langfuse Server v3.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import httpx
from langfuse import Langfuse

logger = logging.getLogger(__name__)


class ObservabilityManager:
    """Thin wrapper over Langfuse v4 SDK for traces, generations, datasets, and scores."""

    def __init__(
        self,
        public_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        host: Optional[str] = None,
        enabled: bool = True,
    ) -> None:
        self.public_key = public_key or os.getenv("LANGFUSE_PUBLIC_KEY", "")
        self.secret_key = secret_key or os.getenv("LANGFUSE_SECRET_KEY", "")
        self.host = (
            host
            or os.getenv("LANGFUSE_BASE_URL")
            or os.getenv("LANGFUSE_HOST")
            or "http://127.0.0.1:3000"
        ).rstrip("/").replace("://localhost:", "://127.0.0.1:")
        self.enabled = bool(enabled and self.public_key and self.secret_key)
        self._client: Optional[Langfuse] = None

        if self.enabled:
            self._client = Langfuse(
                public_key=self.public_key,
                secret_key=self.secret_key,
                host=self.host,
            )

    @property
    def client(self) -> Optional[Langfuse]:
        return self._client

    def auth_check(self) -> bool:
        if not self._client:
            return False
        try:
            return bool(self._client.auth_check())
        except Exception as exc:
            logger.warning("Langfuse auth_check failed: %s", exc)
            return False

    def get_current_trace_id(self) -> Optional[str]:
        if not self._client:
            return None
        try:
            return self._client.get_current_trace_id()
        except Exception:
            return None

    @contextmanager
    def trace_span(
        self,
        name: str,
        input: Any = None,
        metadata: Optional[dict[str, Any]] = None,
        user_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> Iterator[Any]:
        if not self._client:
            yield None
            return
        with self._client.start_as_current_observation(
            as_type="span",
            name=name,
            input=input,
            metadata=metadata or {},
        ) as span:
            if user_id or tags:
                try:
                    self._client.update_current_trace(
                        user_id=user_id,
                        tags=tags,
                        metadata=metadata or {},
                    )
                except Exception as exc:
                    logger.debug("update_current_trace skipped: %s", exc)
            yield span

    @contextmanager
    def tool_span(
        self,
        name: str,
        input: Any = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Iterator[Any]:
        if not self._client:
            yield None
            return
        with self._client.start_as_current_observation(
            as_type="tool",
            name=name,
            input=input,
            metadata=metadata or {},
        ) as span:
            yield span

    @contextmanager
    def generation_span(
        self,
        name: str,
        model: str,
        input: Any = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Iterator[Any]:
        if not self._client:
            yield None
            return
        with self._client.start_as_current_observation(
            as_type="generation",
            name=name,
            model=model,
            input=input,
            metadata=metadata or {},
        ) as generation:
            yield generation

    def score_trace(
        self,
        trace_id: str,
        name: str,
        value: float,
        comment: str = "",
        data_type: str = "NUMERIC",
    ) -> None:
        if not self._client or not trace_id:
            return
        try:
            self._client.create_score(
                trace_id=trace_id,
                name=name,
                value=value,
                comment=comment,
                data_type=data_type,
            )
        except Exception as exc:
            logger.warning("Failed to record Langfuse score '%s' on trace %s: %s", name, trace_id, exc)

    def upsert_dataset(self, name: str, description: str = "", metadata: Optional[dict[str, Any]] = None) -> None:
        if not self._client:
            return
        try:
            self._client.create_dataset(
                name=name,
                description=description,
                metadata=metadata or {},
            )
        except Exception as exc:
            logger.debug("Dataset '%s' upsert returned: %s", name, exc)

    def upsert_dataset_item(
        self,
        dataset_name: str,
        item_id: str,
        input: dict[str, Any],
        expected_output: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self._client:
            return
        try:
            self._client.create_dataset_item(
                id=item_id,
                dataset_name=dataset_name,
                input=input,
                expected_output=expected_output,
                metadata=metadata or {},
            )
        except Exception as exc:
            logger.warning("Failed to upsert Langfuse dataset item '%s': %s", item_id, exc)

    def flush(self) -> None:
        if not self._client:
            return
        try:
            self._client.flush()
        except Exception as exc:
            logger.warning("Langfuse flush failed: %s", exc)

    def fetch_recent_traces(self, limit: int = 50, name: Optional[str] = None) -> list[dict[str, Any]]:
        """Fetch recent traces from Langfuse Public API for verification tests."""
        if not self.enabled:
            return []
        params: dict[str, Any] = {"limit": limit}
        if name:
            params["name"] = name
        resp = httpx.get(
            f"{self.host}/api/public/traces",
            params=params,
            auth=(self.public_key, self.secret_key),
            timeout=10.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        return payload.get("data", []) if isinstance(payload, dict) else []
