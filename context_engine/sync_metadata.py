"""OpenMetadata Unified Catalog & Cross-Tool Lineage Sync (EDD v2.1 - M8).

Idempotently registers and links all 4 AI-Ready Data Platform layers into
OpenMetadata 1.6.4 via its REST API:
1. Kafka KRaft MessagingService (`ai_analytics_kafka`) + 4 topics with JSON schemas.
2. Streaming PipelineService (`ai_analytics_flink_pipelines`) + Flink SQL & BQ Storage Write API sink.
3. BigQuery + dbt DatabaseService (`ai_analytics_bigquery`) + Governance tags & column-level lineage.
4. PostgreSQL Real-Time & Governance DatabaseService (`ai_analytics_postgres`).
5. Power BI Dual Dashboards (`ai_analytics_powerbi`): `business_dashboard` & `agent_monitor`.

Usage:
    uv run --env-file .env python -m context_engine.sync_metadata --sync
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

import httpx
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from context_engine.graph_neo4j import (
    _extract_column_lineage_from_sql,
    _extract_powerbi_tables,
    _extract_streaming_topology,
)

load_dotenv(ROOT_DIR / ".env")
logger = logging.getLogger(__name__)

DEFAULT_MANIFEST_PATH = ROOT_DIR / "dbt" / "target" / "manifest.json"
DEFAULT_POWERBI_DIR = ROOT_DIR / "powerbi"
DEFAULT_SYNC_REPORT_PATH = ROOT_DIR / "eval" / "m8_openmetadata_sync_report.json"

_KAFKA_SERVICE = "ai_analytics_kafka"
_PIPELINE_SERVICE = "ai_analytics_flink_pipelines"
_BQ_SERVICE = "ai_analytics_bigquery"
_PG_SERVICE = "ai_analytics_postgres"
_PBI_SERVICE = "ai_analytics_powerbi"
_GOV_CLASSIFICATION = "DataGovernance"

_TOPIC_SCHEMAS: dict[str, dict[str, Any]] = {
    "ecom.orders.events": {
        "schemaText": json.dumps(
            {
                "type": "object",
                "properties": {
                    "event_id": {"type": "string"},
                    "event_time": {"type": "string"},
                    "order_item_id": {"type": "integer"},
                    "order_id": {"type": "integer"},
                    "product_category": {"type": "string"},
                    "sale_price": {"type": "number"},
                },
            }
        ),
        "schemaType": "JSON",
    },
    "ecom.returns.events": {
        "schemaText": json.dumps(
            {
                "type": "object",
                "properties": {
                    "event_id": {"type": "string"},
                    "event_time": {"type": "string"},
                    "order_item_id": {"type": "integer"},
                    "product_category": {"type": "string"},
                    "return_reason": {"type": "string"},
                    "refund_amount_usd": {"type": "number"},
                },
            }
        ),
        "schemaType": "JSON",
    },
    "ecom.clickstream.events": {
        "schemaText": json.dumps(
            {
                "type": "object",
                "properties": {
                    "event_id": {"type": "string"},
                    "event_time": {"type": "string"},
                    "session_id": {"type": "string"},
                    "event_type": {"type": "string"},
                },
            }
        ),
        "schemaType": "JSON",
    },
    "ecom.alerts.anomalies": {
        "schemaText": json.dumps(
            {
                "type": "object",
                "properties": {
                    "alert_id": {"type": "string"},
                    "detected_at": {"type": "string"},
                    "metric_name": {"type": "string"},
                    "dimension_key": {"type": "string"},
                    "severity": {"type": "string"},
                },
            }
        ),
        "schemaType": "JSON",
    },
}

_POSTGRES_TABLES: dict[str, list[tuple[str, str]]] = {
    "rt_window_metrics": [
        ("window_start", "TIMESTAMPZ"),
        ("window_end", "TIMESTAMPZ"),
        ("product_category", "TEXT"),
        ("order_count", "INT"),
        ("return_count", "INT"),
        ("gmv_usd", "NUMERIC"),
        ("return_rate", "NUMERIC"),
    ],
    "rt_anomaly_alerts": [
        ("alert_id", "UUID"),
        ("detected_at", "TIMESTAMPZ"),
        ("metric_name", "TEXT"),
        ("dimension_key", "TEXT"),
        ("current_value", "NUMERIC"),
        ("baseline_value", "NUMERIC"),
        ("severity", "VARCHAR"),
        ("status", "VARCHAR"),
        ("agent_trace_id", "TEXT"),
    ],
    "eval_runs": [
        ("run_id", "TEXT"),
        ("milestone", "VARCHAR"),
        ("strategy_tag", "TEXT"),
        ("question_id", "TEXT"),
        ("lang", "VARCHAR"),
        ("passed", "BOOLEAN"),
        ("faithfulness_score", "DOUBLE"),
        ("bq_bytes_scanned", "BIGINT"),
        ("cache_hit", "BOOLEAN"),
        ("total_tokens", "INT"),
        ("latency_ms", "INT"),
        ("langfuse_trace_id", "TEXT"),
    ],
    "verified_queries": [
        ("query_id", "UUID"),
        ("question", "TEXT"),
        ("lang", "VARCHAR"),
        ("intent_type", "VARCHAR"),
        ("canonical_sql", "TEXT"),
        ("verified_by", "TEXT"),
    ],
    "user_memory": [
        ("memory_id", "UUID"),
        ("user_id", "TEXT"),
        ("memory_type", "VARCHAR"),
        ("content", "TEXT"),
    ],
    "execution_cache": [
        ("cache_key", "TEXT"),
        ("namespace", "TEXT"),
        ("model_or_target", "TEXT"),
        ("bytes_billed", "BIGINT"),
        ("tokens_saved", "INT"),
    ],
}


def _build_om_column(name: str, data_type: str, description: str = "") -> dict[str, Any]:
    col: dict[str, Any] = {"name": _sanitize_name(name), "dataType": data_type}
    if description:
        col["description"] = description
    if data_type in ("CHAR", "VARCHAR", "BINARY", "VARBINARY"):
        col["dataLength"] = 255
    return col


def _map_om_column_type(raw_type: str) -> str:
    t = (raw_type or "").strip().upper()
    if any(k in t for k in ("INT64", "BIGINT", "LONG")):
        return "BIGINT"
    if any(k in t for k in ("INT", "SMALLINT", "INTEGER")):
        return "INT"
    if any(k in t for k in ("FLOAT", "DOUBLE", "REAL")):
        return "DOUBLE"
    if any(k in t for k in ("NUMERIC", "DECIMAL", "BIGNUMERIC")):
        return "NUMERIC"
    if "BOOL" in t:
        return "BOOLEAN"
    if "TIMESTAMP" in t:
        return "TIMESTAMPZ" if "Z" in t else "TIMESTAMP"
    if "DATE" in t:
        return "DATE"
    if "UUID" in t:
        return "UUID"
    if "JSON" in t:
        return "JSON"
    if "VARCHAR" in t:
        return "VARCHAR"
    return "STRING"


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", name.strip())


class OpenMetadataSyncClient:
    """Idempotent REST client syncing Kafka, Flink, BigQuery/dbt, Postgres, and Power BI into OpenMetadata."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        admin_email: Optional[str] = None,
        admin_password: Optional[str] = None,
        jwt_token: Optional[str] = None,
        timeout: float = 15.0,
    ) -> None:
        raw_url = (base_url or os.getenv("OPENMETADATA_URL") or "http://127.0.0.1:8585/api/v1").rstrip("/")
        raw_url = raw_url.replace("://localhost:", "://127.0.0.1:")
        if not raw_url.endswith("/api/v1"):
            raw_url = f"{raw_url}/api/v1"
        self.base_url = raw_url
        self.admin_email = admin_email or os.getenv("OPENMETADATA_ADMIN_EMAIL") or "admin@open-metadata.org"
        self.admin_password = admin_password or os.getenv("OPENMETADATA_ADMIN_PASSWORD") or "admin"
        self.jwt_token = (jwt_token or os.getenv("OPENMETADATA_JWT_TOKEN") or "").strip()
        self.timeout = timeout
        self._http = httpx.Client(timeout=self.timeout)
        self._entity_id_cache: dict[tuple[str, str], str] = {}

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "OpenMetadataSyncClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.jwt_token:
            h["Authorization"] = f"Bearer {self.jwt_token}"
        return h

    def check_version(self) -> dict[str, Any]:
        resp = self._http.get(f"{self.base_url}/system/version", headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    def authenticate(self) -> str:
        if self.jwt_token:
            return self.jwt_token
        encoded_pw = base64.b64encode(self.admin_password.encode("utf-8")).decode("ascii")
        resp = self._http.post(
            f"{self.base_url}/users/login",
            json={"email": self.admin_email, "password": encoded_pw},
        )
        resp.raise_for_status()
        token = resp.json().get("accessToken") or ""
        if not token:
            raise RuntimeError("OpenMetadata login succeeded but returned no accessToken.")
        self.jwt_token = token
        return token

    def _put(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self._http.put(f"{self.base_url}/{path.lstrip('/')}", json=payload, headers=self._headers())
        if resp.status_code >= 400:
            raise RuntimeError(f"OpenMetadata PUT {path} failed ({resp.status_code}): {resp.text[:500]}")
        return resp.json() if resp.text.strip() else {}

    def _get(self, path: str) -> dict[str, Any]:
        resp = self._http.get(f"{self.base_url}/{path.lstrip('/')}", headers=self._headers())
        if resp.status_code >= 400:
            raise RuntimeError(f"OpenMetadata GET {path} failed ({resp.status_code}): {resp.text[:500]}")
        return resp.json()

    def _remember_entity(self, entity_type: str, fqn: str, entity_obj: dict[str, Any]) -> str:
        eid = str(entity_obj["id"])
        self._entity_id_cache[(entity_type, fqn)] = eid
        return eid

    def get_entity_id(self, entity_type: str, fqn: str) -> Optional[str]:
        return self._entity_id_cache.get((entity_type, fqn))

    def get_lineage(self, entity_type: str, fqn: str, upstream_depth: int = 3, downstream_depth: int = 3) -> dict[str, Any]:
        return self._get(
            f"lineage/{entity_type}/name/{fqn}?upstreamDepth={upstream_depth}&downstreamDepth={downstream_depth}"
        )

    # --------------------------------------------------------------------------
    # Governance Classifications & Tags
    # --------------------------------------------------------------------------
    def _ensure_governance_tags(self) -> int:
        self._put(
            "classifications",
            {
                "name": _GOV_CLASSIFICATION,
                "description": "AI-Ready Data Platform governance and certification tags (EDD v2.1).",
            },
        )
        tags = [
            ("Certified", "Certified dbt mart exposed to the Analytics Agent."),
            ("Tier1", "Mission-critical Tier-1 e-commerce metric or fact mart."),
            ("Staging", "Uncertified staging/view layer blocked from direct Agent SQL."),
            ("Streaming", "Real-time Kafka/Flink or BigQuery Storage Write API asset."),
        ]
        for t_name, t_desc in tags:
            self._put(
                "tags",
                {
                    "name": t_name,
                    "classification": _GOV_CLASSIFICATION,
                    "description": t_desc,
                },
            )
        return len(tags)

    # --------------------------------------------------------------------------
    # Services & Entities
    # --------------------------------------------------------------------------
    def _sync_kafka(self, topo: dict[str, Any]) -> dict[str, str]:
        self._put(
            "services/messagingServices",
            {
                "name": _KAFKA_SERVICE,
                "serviceType": "Kafka",
                "description": "Apache Kafka KRaft streaming event bus (M1.5).",
                "connection": {
                    "config": {
                        "type": "Kafka",
                        "bootstrapServers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092"),
                    }
                },
            },
        )
        topic_ids: dict[str, str] = {}
        for t_name in topo["topics"]:
            msg_schema = _TOPIC_SCHEMAS.get(t_name, {"schemaText": "{}", "schemaType": "JSON"})
            res = self._put(
                "topics",
                {
                    "name": _sanitize_name(t_name),
                    "service": _KAFKA_SERVICE,
                    "partitions": 1,
                    "replicationFactor": 1,
                    "description": f"Kafka KRaft topic '{t_name}' for e-commerce streaming pipeline.",
                    "messageSchema": msg_schema,
                    "tags": [{"tagFQN": f"{_GOV_CLASSIFICATION}.Streaming", "source": "Classification"}],
                },
            )
            fqn = res.get("fullyQualifiedName") or f"{_KAFKA_SERVICE}.{_sanitize_name(t_name)}"
            topic_ids[t_name] = self._remember_entity("topic", fqn, res)
        return topic_ids

    def _sync_pipelines(self) -> dict[str, str]:
        try:
            self._put(
                "services/pipelineServices",
                {
                    "name": _PIPELINE_SERVICE,
                    "serviceType": "Flink",
                    "description": "Apache Flink 1.20 SQL & BigQuery Storage Write API streaming pipelines.",
                    "connection": {
                        "config": {
                            "type": "Flink",
                            "hostPort": os.getenv("FLINK_REST_URL", "http://flink-jobmanager:8081"),
                        }
                    },
                },
            )
        except Exception as exc:
            logger.info("Flink serviceType not accepted (%s); falling back to CustomPipeline.", exc)
            self._put(
                "services/pipelineServices",
                {
                    "name": _PIPELINE_SERVICE,
                    "serviceType": "CustomPipeline",
                    "description": "Apache Flink 1.20 SQL & BigQuery Storage Write API streaming pipelines.",
                    "connection": {"config": {"type": "CustomPipeline"}},
                },
            )

        pipeline_ids: dict[str, str] = {}
        defs = [
            (
                "flink_realtime_metrics",
                "Flink SQL job computing 5m/15m sliding windows and CRITICAL return-rate anomaly alerts.",
                [{"name": "window_agg_and_alert", "displayName": "Flink 5m/15m Window Aggregation & Alerting"}],
            ),
            (
                "bq_storage_write_api_sink",
                "Kafka consumer writing real-time orders/returns to BigQuery via Storage Write API (no insertAll).",
                [{"name": "storage_write_append", "displayName": "BigQuery Storage Write API Append"}],
            ),
        ]
        for p_name, p_desc, tasks in defs:
            res = self._put(
                "pipelines",
                {
                    "name": p_name,
                    "service": _PIPELINE_SERVICE,
                    "description": p_desc,
                    "tasks": tasks,
                    "tags": [{"tagFQN": f"{_GOV_CLASSIFICATION}.Streaming", "source": "Classification"}],
                },
            )
            fqn = res.get("fullyQualifiedName") or f"{_PIPELINE_SERVICE}.{p_name}"
            pipeline_ids[p_name] = self._remember_entity("pipeline", fqn, res)
        return pipeline_ids

    def _ensure_db_service_and_schema(
        self,
        service_name: str,
        service_type: str,
        conn_config: dict[str, Any],
        db_name: str,
        schema_name: str,
        description: str = "",
    ) -> str:
        self._put(
            "services/databaseServices",
            {
                "name": service_name,
                "serviceType": service_type,
                "description": description,
                "connection": {"config": conn_config},
            },
        )
        db_res = self._put(
            "databases",
            {
                "name": db_name,
                "service": service_name,
                "description": f"Database '{db_name}' under {service_name}.",
            },
        )
        db_fqn = db_res.get("fullyQualifiedName") or f"{service_name}.{db_name}"
        sc_res = self._put(
            "databaseSchemas",
            {
                "name": schema_name,
                "database": db_fqn,
                "description": f"Schema '{schema_name}' under {db_fqn}.",
            },
        )
        return sc_res.get("fullyQualifiedName") or f"{db_fqn}.{schema_name}"

    def _sync_bigquery_dbt(
        self,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
    ) -> tuple[dict[str, str], dict[str, str], list[tuple[str, str]], list[tuple[str, str, str, str, str]]]:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        nodes = manifest.get("nodes") or {}
        sources = manifest.get("sources") or {}

        bq_project = os.getenv("BQ_PROJECT_ID", "ai_analytics_project")
        bq_db = _sanitize_name(bq_project)
        conn_cfg = {
            "type": "BigQuery",
            "scheme": "bigquery",
            "credentials": {"gcsConfig": {"projectId": bq_project}},
        }
        try:
            self._put(
                "services/databaseServices",
                {
                    "name": _BQ_SERVICE,
                    "serviceType": "BigQuery",
                    "description": "BigQuery Always-Free warehouse modeled by dbt Core (EDD v2.1).",
                    "connection": {"config": conn_cfg},
                },
            )
        except Exception as exc:
            logger.info("BigQuery connection schema adjustment (%s); using CustomDatabase.", exc)
            self._put(
                "services/databaseServices",
                {
                    "name": _BQ_SERVICE,
                    "serviceType": "CustomDatabase",
                    "description": "BigQuery Always-Free warehouse modeled by dbt Core (EDD v2.1).",
                    "connection": {"config": {"type": "CustomDatabase"}},
                },
            )

        schema_fqns: dict[str, str] = {}
        table_fqns: dict[str, str] = {}  # dbt name -> OpenMetadata table FQN
        table_ids: dict[str, str] = {}  # dbt name -> OpenMetadata table id
        table_cols: dict[str, set[str]] = {}  # dbt name -> set of synced column names
        relation_to_name: dict[str, str] = {}
        dbt_edges: list[tuple[str, str]] = []
        col_edges: list[tuple[str, str, str, str, str]] = []

        def _get_schema_fqn(sc_name: str) -> str:
            sc_clean = _sanitize_name(sc_name or "default")
            if sc_clean not in schema_fqns:
                db_res = self._put("databases", {"name": bq_db, "service": _BQ_SERVICE})
                db_fqn = db_res.get("fullyQualifiedName") or f"{_BQ_SERVICE}.{bq_db}"
                sc_res = self._put("databaseSchemas", {"name": sc_clean, "database": db_fqn})
                schema_fqns[sc_clean] = sc_res.get("fullyQualifiedName") or f"{db_fqn}.{sc_clean}"
            return schema_fqns[sc_clean]

        # Sources
        uid_to_name: dict[str, str] = {}
        for uid, src in sources.items():
            s_name = str(src["name"])
            uid_to_name[uid] = s_name
            sc_fqn = _get_schema_fqn(str(src.get("schema") or "raw"))
            cols = [
                _build_om_column(
                    c_name,
                    _map_om_column_type(str(c_def.get("data_type") or "STRING")),
                    str(c_def.get("description") or ""),
                )
                for c_name, c_def in (src.get("columns") or {}).items()
            ]
            if not cols:
                cols = [{"name": "event_id", "dataType": "STRING"}]
            tags = []
            if "stream" in s_name.lower():
                tags.append({"tagFQN": f"{_GOV_CLASSIFICATION}.Streaming", "source": "Classification"})
            res = self._put(
                "tables",
                {
                    "name": _sanitize_name(s_name),
                    "databaseSchema": sc_fqn,
                    "tableType": "External" if "thelook" in str(src.get("database", "")).lower() else "Regular",
                    "description": str(src.get("description") or f"dbt source {src.get('source_name')}.{s_name}"),
                    "columns": cols,
                    "tags": tags,
                },
            )
            fqn = res.get("fullyQualifiedName") or f"{sc_fqn}.{_sanitize_name(s_name)}"
            table_fqns[s_name] = fqn
            table_ids[s_name] = self._remember_entity("table", fqn, res)
            table_cols[s_name] = {c["name"].lower() for c in cols}
            rel_full = str(src.get("relation_name") or "").lower().replace("`", "")
            if rel_full:
                relation_to_name[rel_full] = s_name
            relation_to_name[s_name.lower()] = s_name

        # Models & Snapshots
        for uid, node in nodes.items():
            r_type = node.get("resource_type")
            if r_type not in ("model", "snapshot"):
                continue
            m_name = str(node["name"])
            uid_to_name[uid] = m_name
            sc_fqn = _get_schema_fqn(str(node.get("schema") or "ai_analytics"))
            cfg_meta = (node.get("config") or {}).get("meta") or {}
            top_meta = node.get("meta") or {}
            meta = {**top_meta, **cfg_meta}

            tags = []
            if meta.get("certified") is True:
                tags.append({"tagFQN": f"{_GOV_CLASSIFICATION}.Certified", "source": "Classification"})
            if str(meta.get("tier") or "") == "Tier1":
                tags.append({"tagFQN": f"{_GOV_CLASSIFICATION}.Tier1", "source": "Classification"})
            if m_name.startswith("stg_"):
                tags.append({"tagFQN": f"{_GOV_CLASSIFICATION}.Staging", "source": "Classification"})
            if "stream" in m_name.lower():
                tags.append({"tagFQN": f"{_GOV_CLASSIFICATION}.Streaming", "source": "Classification"})

            cols = [
                _build_om_column(
                    c_name,
                    _map_om_column_type(str(c_def.get("data_type") or "STRING")),
                    str(c_def.get("description") or ""),
                )
                for c_name, c_def in (node.get("columns") or {}).items()
            ]
            if not cols:
                cols = [{"name": "record_key", "dataType": "STRING"}]

            mat = str((node.get("config") or {}).get("materialized") or "").lower()
            tbl_type = "View" if mat == "view" else "Regular"
            res = self._put(
                "tables",
                {
                    "name": _sanitize_name(m_name),
                    "databaseSchema": sc_fqn,
                    "tableType": tbl_type,
                    "description": str(node.get("description") or f"dbt {r_type}: {m_name}"),
                    "columns": cols,
                    "tags": tags,
                },
            )
            fqn = res.get("fullyQualifiedName") or f"{sc_fqn}.{_sanitize_name(m_name)}"
            table_fqns[m_name] = fqn
            table_ids[m_name] = self._remember_entity("table", fqn, res)
            table_cols[m_name] = {c["name"].lower() for c in cols}
            rel_full = str(node.get("relation_name") or "").lower().replace("`", "")
            if rel_full:
                relation_to_name[rel_full] = m_name
            relation_to_name[m_name.lower()] = m_name

        # Table & column lineage edges
        for uid, node in nodes.items():
            if node.get("resource_type") not in ("model", "snapshot"):
                continue
            dst_name = str(node["name"])
            for dep_uid in (node.get("depends_on") or {}).get("nodes") or []:
                src_name = uid_to_name.get(dep_uid)
                if src_name and src_name != dst_name:
                    dbt_edges.append((src_name, dst_name))

            compiled_sql = str(node.get("compiled_code") or node.get("raw_code") or "")
            if compiled_sql:
                col_edges.extend(_extract_column_lineage_from_sql(dst_name, compiled_sql, relation_to_name))

        return table_fqns, table_ids, table_cols, dbt_edges, col_edges

    def _sync_postgres(self) -> tuple[dict[str, str], dict[str, str]]:
        sc_fqn = self._ensure_db_service_and_schema(
            service_name=_PG_SERVICE,
            service_type="Postgres",
            conn_config={
                "type": "Postgres",
                "username": os.getenv("POSTGRES_USER", "ai_analytics"),
                "hostPort": f"{os.getenv('POSTGRES_HOST', 'postgres')}:{os.getenv('POSTGRES_PORT', '5432')}",
                "database": os.getenv("POSTGRES_DB", "ai_analytics"),
            },
            db_name=os.getenv("POSTGRES_DB", "ai_analytics"),
            schema_name="public",
            description="PostgreSQL 16 operational store for Flink RT metrics, eval_runs, memory, and cache.",
        )
        pg_fqns: dict[str, str] = {}
        pg_ids: dict[str, str] = {}
        for t_name, col_defs in _POSTGRES_TABLES.items():
            cols = [_build_om_column(c_n, c_t) for c_n, c_t in col_defs]
            tags = []
            if t_name.startswith("rt_"):
                tags.append({"tagFQN": f"{_GOV_CLASSIFICATION}.Streaming", "source": "Classification"})
            res = self._put(
                "tables",
                {
                    "name": t_name,
                    "databaseSchema": sc_fqn,
                    "tableType": "Regular",
                    "description": f"PostgreSQL table '{t_name}' (EDD v2.1).",
                    "columns": cols,
                    "tags": tags,
                },
            )
            fqn = res.get("fullyQualifiedName") or f"{sc_fqn}.{t_name}"
            pg_fqns[t_name] = fqn
            pg_ids[t_name] = self._remember_entity("table", fqn, res)
        return pg_fqns, pg_ids

    def _sync_powerbi_dashboards(self) -> dict[str, tuple[str, str]]:
        try:
            self._put(
                "services/dashboardServices",
                {
                    "name": _PBI_SERVICE,
                    "serviceType": "PowerBI",
                    "description": "Dual Power BI PBIP/TMDL dashboards (Business KPIs & Agent Monitor).",
                    "connection": {
                        "config": {
                            "type": "PowerBI",
                            "clientId": "local-pbip-tmdl",
                            "clientSecret": "local-pbip-tmdl",
                            "tenantId": "local-pbip-tmdl",
                        }
                    },
                },
            )
        except Exception as exc:
            logger.info("PowerBI connection schema adjustment (%s); using CustomDashboard.", exc)
            self._put(
                "services/dashboardServices",
                {
                    "name": _PBI_SERVICE,
                    "serviceType": "CustomDashboard",
                    "description": "Dual Power BI PBIP/TMDL dashboards (Business KPIs & Agent Monitor).",
                    "connection": {"config": {"type": "CustomDashboard"}},
                },
            )

        dashboards: dict[str, tuple[str, str]] = {}
        pbip_defs = [
            (
                "business_dashboard",
                "Certified E-Commerce Executive Business Dashboard (PBIP/TMDL ground-truth baseline).",
                DEFAULT_POWERBI_DIR / "business_dashboard.pbip",
            ),
            (
                "agent_monitor",
                "AI Analytics Agent Operations Monitor (M2->M8 eval_runs Parquet, cache savings & quota).",
                DEFAULT_POWERBI_DIR / "agent_monitor.pbip",
            ),
        ]
        for d_name, d_desc, d_path in pbip_defs:
            tmdl_tables = _extract_powerbi_tables(d_path) if d_path.exists() else []
            res = self._put(
                "dashboards",
                {
                    "name": d_name,
                    "displayName": d_name.replace("_", " ").title(),
                    "service": _PBI_SERVICE,
                    "description": f"{d_desc} Tables: {', '.join(tmdl_tables) or 'N/A'}",
                },
            )
            fqn = res.get("fullyQualifiedName") or f"{_PBI_SERVICE}.{d_name}"
            eid = self._remember_entity("dashboard", fqn, res)
            dashboards[d_name] = (fqn, eid)
        return dashboards

    # --------------------------------------------------------------------------
    # Unified Cross-Tool Lineage
    # --------------------------------------------------------------------------
    def _put_lineage_edge(
        self,
        from_type: str,
        from_id: str,
        to_type: str,
        to_id: str,
        description: str = "",
        columns_lineage: Optional[list[dict[str, Any]]] = None,
    ) -> bool:
        edge: dict[str, Any] = {
            "fromEntity": {"id": from_id, "type": from_type},
            "toEntity": {"id": to_id, "type": to_type},
        }
        details: dict[str, Any] = {}
        if description:
            details["description"] = description
        if columns_lineage:
            details["columnsLineage"] = columns_lineage
        if details:
            edge["lineageDetails"] = details
        self._put("lineage", {"edge": edge})
        return True

    def sync_all(
        self,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        report_path: Optional[Path] = DEFAULT_SYNC_REPORT_PATH,
    ) -> dict[str, Any]:
        version_info = self.check_version()
        self.authenticate()

        topo = _extract_streaming_topology()
        tag_count = self._ensure_governance_tags()
        topic_ids = self._sync_kafka(topo)
        pipeline_ids = self._sync_pipelines()
        bq_fqns, bq_ids, bq_cols, dbt_edges, col_edges = self._sync_bigquery_dbt(manifest_path=manifest_path)
        pg_fqns, pg_ids = self._sync_postgres()
        dashboards = self._sync_powerbi_dashboards()

        # Group column lineage by (src_model, dst_model) using only synced columns
        col_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for src_m, src_c, dst_m, dst_c, _ in col_edges:
            sc_clean = _sanitize_name(src_c)
            dc_clean = _sanitize_name(dst_c)
            if (
                src_m in bq_fqns
                and dst_m in bq_fqns
                and sc_clean.lower() in bq_cols.get(src_m, set())
                and dc_clean.lower() in bq_cols.get(dst_m, set())
            ):
                col_map.setdefault((src_m, dst_m), []).append(
                    {
                        "fromColumns": [f"{bq_fqns[src_m]}.{sc_clean}"],
                        "toColumn": f"{bq_fqns[dst_m]}.{dc_clean}",
                    }
                )

        lineage_count = 0
        # 1. dbt lineage (with column-level lineage where extracted)
        for src_name, dst_name in sorted(set(dbt_edges)):
            if src_name in bq_ids and dst_name in bq_ids:
                self._put_lineage_edge(
                    "table",
                    bq_ids[src_name],
                    "table",
                    bq_ids[dst_name],
                    description="dbt dependency lineage",
                    columns_lineage=col_map.get((src_name, dst_name)),
                )
                lineage_count += 1

        # 2. Kafka -> BigQuery raw_stream_* (via Storage Write API)
        for topic_name, bq_src in topo["bq_sink_pairs"]:
            if topic_name in topic_ids and bq_src in bq_ids:
                self._put_lineage_edge(
                    "topic",
                    topic_ids[topic_name],
                    "table",
                    bq_ids[bq_src],
                    description="BigQuery Storage Write API (bq_storage_write_api_sink)",
                )
                lineage_count += 1

        # 3. Kafka -> Postgres RT tables & alerts topic (via Flink SQL)
        for topic_name in topo["flink_sources"]:
            if topic_name not in topic_ids:
                continue
            for pg_tbl in topo["flink_pg_sinks"]:
                if pg_tbl in pg_ids:
                    self._put_lineage_edge(
                        "topic",
                        topic_ids[topic_name],
                        "table",
                        pg_ids[pg_tbl],
                        description="Apache Flink SQL JDBC Sink (flink_realtime_metrics)",
                    )
                    lineage_count += 1
            for alert_topic in topo["flink_kafka_sinks"]:
                if alert_topic in topic_ids:
                    self._put_lineage_edge(
                        "topic",
                        topic_ids[topic_name],
                        "topic",
                        topic_ids[alert_topic],
                        description="Apache Flink SQL anomaly alert emission",
                    )
                    lineage_count += 1

        # 4. dbt certified marts -> Power BI business_dashboard
        if "business_dashboard" in dashboards:
            _, b_id = dashboards["business_dashboard"]
            biz_tables = _extract_powerbi_tables(DEFAULT_POWERBI_DIR / "business_dashboard.pbip")
            for t_name in biz_tables:
                if t_name in bq_ids:
                    self._put_lineage_edge(
                        "table",
                        bq_ids[t_name],
                        "dashboard",
                        b_id,
                        description="Power BI PBIP/TMDL certified mart connection",
                    )
                    lineage_count += 1

        # 5. Postgres eval_runs & execution_cache -> Power BI agent_monitor
        if "agent_monitor" in dashboards:
            _, m_id = dashboards["agent_monitor"]
            for pg_tbl in ("eval_runs", "execution_cache"):
                if pg_tbl in pg_ids:
                    self._put_lineage_edge(
                        "table",
                        pg_ids[pg_tbl],
                        "dashboard",
                        m_id,
                        description="Parquet export feeding Power BI agent_monitor",
                    )
                    lineage_count += 1

        # Verify lineage reads back
        verified_lineage: dict[str, Any] = {}
        if "business_dashboard" in dashboards:
            b_fqn, _ = dashboards["business_dashboard"]
            b_lin = self.get_lineage("dashboard", b_fqn, upstream_depth=3, downstream_depth=1)
            verified_lineage["business_dashboard_upstream_edges"] = len(b_lin.get("upstreamEdges") or [])
        if "agent_monitor" in dashboards:
            m_fqn, _ = dashboards["agent_monitor"]
            m_lin = self.get_lineage("dashboard", m_fqn, upstream_depth=3, downstream_depth=1)
            verified_lineage["agent_monitor_upstream_edges"] = len(m_lin.get("upstreamEdges") or [])

        report = {
            "openmetadata_url": self.base_url,
            "openmetadata_version": version_info.get("version"),
            "governance_tags_synced": tag_count,
            "kafka_topics_synced": len(topic_ids),
            "pipelines_synced": len(pipeline_ids),
            "bigquery_dbt_tables_synced": len(bq_ids),
            "postgres_tables_synced": len(pg_ids),
            "powerbi_dashboards_synced": len(dashboards),
            "lineage_edges_synced": lineage_count,
            "column_lineage_groups": len(col_map),
            "verified_lineage": verified_lineage,
            "dashboard_fqns": {k: v[0] for k, v in dashboards.items()},
            "postgres_fqns": pg_fqns,
            "bigquery_fqns_sample": dict(list(sorted(bq_fqns.items()))[:10]),
        }
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync platform metadata & lineage to OpenMetadata (M8).")
    parser.add_argument("--sync", action="store_true", help="Run idempotent full metadata & lineage sync.")
    parser.add_argument("--include-neo4j", action="store_true", help="Also refresh Neo4j CE lineage graph.")
    args = parser.parse_args()

    if args.include_neo4j:
        from context_engine.graph_neo4j import Neo4jLineageGraph

        with Neo4jLineageGraph() as g:
            g.sync_all(clear=False)

    if args.sync or not args.include_neo4j:
        with OpenMetadataSyncClient() as client:
            report = client.sync_all()
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
