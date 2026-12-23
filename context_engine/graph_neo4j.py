"""Neo4j CE Business Ontology & Multi-Hop dbt/Kafka Lineage Graph (EDD v2.1 - M7).

Automatically ingests 4 unified layers into Neo4j Community Edition:
1. dbt batch & semantic lineage (`dbt/target/manifest.json`): sources, models,
   snapshots, semantic models, metrics, columns, and SQLGlot column-level lineage.
2. Streaming pipeline lineage (`streaming/topics_init.sh`, `realtime_metrics.sql`,
   `bq_storage_sink.py`): Kafka KRaft topics -> Flink SQL -> Postgres real-time tables
   AND Kafka -> BigQuery Storage Write API -> `raw_stream_*` dbt sources.
3. BI exposure lineage (`powerbi/business_dashboard.pbip/**/*.tmdl`).
4. Bilingual business ontology (`context_engine/ontology.yml`): entities, relationships,
   metric decomposition trees, causal factors, and ACL-protected `:PolicyDoc` links.
"""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import os
import re
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import sqlglot
import yaml
from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase
from sqlglot import exp

from agent.cache import PostgresExecutionCache
from agent.observability import ObservabilityManager
from rag_pipeline.docling_parser import load_metadata_registry

load_dotenv()
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = ROOT_DIR / "dbt" / "target" / "manifest.json"
DEFAULT_ONTOLOGY_PATH = ROOT_DIR / "context_engine" / "ontology.yml"
DEFAULT_ASSETS_METADATA_PATH = ROOT_DIR / "docs" / "raw_assets" / "assets_metadata.yaml"
DEFAULT_TMDL_DIR = ROOT_DIR / "powerbi"
DEFAULT_TOPICS_SCRIPT = ROOT_DIR / "streaming" / "topics_init.sh"
DEFAULT_FLINK_SQL_PATH = ROOT_DIR / "streaming" / "flink_jobs" / "realtime_metrics.sql"
DEFAULT_BQ_SINK_PATH = ROOT_DIR / "streaming" / "flink_jobs" / "bq_storage_sink.py"


def _resolve_neo4j_config(
    uri: Optional[str] = None,
    auth: Optional[tuple[str, str]] = None,
) -> tuple[str, tuple[str, str]]:
    raw_uri = uri or os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
    raw_uri = raw_uri.replace("://localhost:", "://127.0.0.1:")
    if auth is not None:
        return raw_uri, auth
    raw_auth = os.getenv("NEO4J_AUTH", "neo4j/ai_analytics_neo4j")
    if "/" in raw_auth:
        user, pwd = raw_auth.split("/", 1)
    else:
        user, pwd = "neo4j", raw_auth
    return raw_uri, (user, pwd)


@dataclass
class GraphSyncReport:
    neo4j_uri: str
    nodes_total: int = 0
    edges_total: int = 0
    nodes_by_label: dict[str, int] = field(default_factory=dict)
    edges_by_type: dict[str, int] = field(default_factory=dict)
    column_lineage_edges: int = 0
    streaming_edges: int = 0
    ontology_edges: int = 0
    elapsed_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "neo4j_uri": self.neo4j_uri,
            "nodes_total": self.nodes_total,
            "edges_total": self.edges_total,
            "nodes_by_label": dict(self.nodes_by_label),
            "edges_by_type": dict(self.edges_by_type),
            "column_lineage_edges": self.column_lineage_edges,
            "streaming_edges": self.streaming_edges,
            "ontology_edges": self.ontology_edges,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass
class LineageQueryResult:
    entity: str
    resolved_node_id: Optional[str]
    resolved_label: Optional[str]
    hops: int
    direction: str
    role: str
    upstream_paths: list[str] = field(default_factory=list)
    downstream_paths: list[str] = field(default_factory=list)
    ontology_paths: list[str] = field(default_factory=list)
    column_lineage_paths: list[str] = field(default_factory=list)
    nodes: list[dict[str, Any]] = field(default_factory=list)
    cypher_queries: list[str] = field(default_factory=list)
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity": self.entity,
            "resolved_node_id": self.resolved_node_id,
            "resolved_label": self.resolved_label,
            "hops": self.hops,
            "direction": self.direction,
            "role": self.role,
            "upstream_paths": list(self.upstream_paths),
            "downstream_paths": list(self.downstream_paths),
            "ontology_paths": list(self.ontology_paths),
            "column_lineage_paths": list(self.column_lineage_paths),
            "nodes": list(self.nodes),
            "cypher_queries": list(self.cypher_queries),
            "cache_hit": self.cache_hit,
        }


# ==============================================================================
# Static Lineage Extractors (SQLGlot column-level + Streaming topology + TMDL)
# ==============================================================================
def _extract_column_lineage_from_sql(
    model_name: str,
    compiled_sql: str,
    relation_to_upstream: dict[str, str],
) -> list[tuple[str, str, str, str, str]]:
    """Trace output columns of a dbt model back to upstream `(src_model, src_col)` pairs."""
    if not compiled_sql or not compiled_sql.strip():
        return []
    try:
        tree = sqlglot.parse_one(compiled_sql, read="bigquery")
    except Exception as exc:
        logger.debug("SQLGlot column lineage parse skipped for %s: %s", model_name, exc)
        return []

    def _resolve_table_name(tbl_node: exp.Table) -> Optional[str]:
        parts = [p for p in (tbl_node.catalog, tbl_node.db, tbl_node.name) if p]
        raw_full = ".".join(parts).lower().replace("`", "")
        raw_name = (tbl_node.name or "").lower().replace("`", "")
        if raw_full in relation_to_upstream:
            return relation_to_upstream[raw_full]
        if raw_name in relation_to_upstream:
            return relation_to_upstream[raw_name]
        return None

    def _collect_select_lineage(
        select_expr: exp.Expression,
        cte_lineage: dict[str, dict[str, set[tuple[str, str]]]],
    ) -> dict[str, set[tuple[str, str]]]:
        if isinstance(select_expr, exp.Union):
            merged: dict[str, set[tuple[str, str]]] = {}
            for branch in (select_expr.this, select_expr.expression):
                if branch is None:
                    continue
                sub = _collect_select_lineage(branch, cte_lineage)
                for col, srcs in sub.items():
                    merged.setdefault(col, set()).update(srcs)
            return merged
        if not isinstance(select_expr, exp.Select):
            return {}

        alias_map: dict[str, tuple[str, str]] = {}  # alias_or_name -> ("cte"|"model", target_name)
        for tbl in select_expr.find_all(exp.Table):
            # Ignore tables nested inside subqueries that belong to another select
            parent_sel = tbl.find_ancestor(exp.Select)
            if parent_sel is not select_expr:
                continue
            t_name = (tbl.name or "").lower()
            t_alias = (tbl.alias_or_name or t_name).lower()
            if not tbl.catalog and not tbl.db and t_name in cte_lineage:
                alias_map[t_alias] = ("cte", t_name)
                alias_map.setdefault(t_name, ("cte", t_name))
            else:
                up_model = _resolve_table_name(tbl)
                if up_model:
                    alias_map[t_alias] = ("model", up_model)
                    alias_map.setdefault(t_name, ("model", up_model))

        out_map: dict[str, set[tuple[str, str]]] = {}
        for proj in select_expr.expressions:
            if isinstance(proj, exp.Star):
                continue
            dst_col = (proj.alias_or_name or "").lower()
            if not dst_col:
                continue
            srcs: set[tuple[str, str]] = set()
            for col in proj.find_all(exp.Column):
                c_name = (col.name or "").lower()
                if not c_name:
                    continue
                c_tbl = (col.table or "").lower()
                if c_tbl and c_tbl in alias_map:
                    kind, tgt = alias_map[c_tbl]
                    if kind == "cte":
                        srcs.update(cte_lineage.get(tgt, {}).get(c_name, set()))
                    else:
                        srcs.add((tgt, c_name))
                elif not c_tbl:
                    if len(alias_map) == 1:
                        kind, tgt = next(iter(alias_map.values()))
                        if kind == "cte":
                            srcs.update(cte_lineage.get(tgt, {}).get(c_name, set()))
                        else:
                            srcs.add((tgt, c_name))
                    else:
                        for kind, tgt in set(alias_map.values()):
                            if kind == "cte" and c_name in cte_lineage.get(tgt, {}):
                                srcs.update(cte_lineage[tgt][c_name])
            if srcs:
                out_map[dst_col] = srcs
        return out_map

    cte_lineage: dict[str, dict[str, set[tuple[str, str]]]] = {}
    for cte in tree.find_all(exp.CTE):
        c_name = (cte.alias_or_name or "").lower()
        if c_name and cte.this is not None:
            cte_lineage[c_name] = _collect_select_lineage(cte.this, cte_lineage)

    final_map = _collect_select_lineage(tree, cte_lineage)
    edges: list[tuple[str, str, str, str, str]] = []
    for dst_col, srcs in sorted(final_map.items()):
        for src_model, src_col in sorted(srcs):
            if src_model == model_name and src_col == dst_col:
                continue
            edges.append((src_model, src_col, model_name, dst_col, "sqlglot_ast"))
    return edges


def _extract_streaming_topology() -> dict[str, Any]:
    """Parse Kafka topics, Flink SQL pipeline, and BigQuery Storage Write API sink from repo files."""
    topics: list[str] = []
    if DEFAULT_TOPICS_SCRIPT.exists():
        txt = DEFAULT_TOPICS_SCRIPT.read_text(encoding="utf-8")
        for match in re.findall(r"ecom\.[a-z0-9_.]+", txt):
            if match not in topics:
                topics.append(match)
    for fallback_t in (
        "ecom.orders.events",
        "ecom.returns.events",
        "ecom.clickstream.events",
        "ecom.alerts.anomalies",
    ):
        if fallback_t not in topics:
            topics.append(fallback_t)

    flink_sources: list[str] = []
    flink_pg_sinks: list[str] = []
    flink_kafka_sinks: list[str] = []
    if DEFAULT_FLINK_SQL_PATH.exists():
        sql_txt = DEFAULT_FLINK_SQL_PATH.read_text(encoding="utf-8")
        for t in re.findall(r"'topic'\s*=\s*'(ecom\.[a-z0-9_.]+)'", sql_txt):
            if "alerts" in t:
                if t not in flink_kafka_sinks:
                    flink_kafka_sinks.append(t)
            elif t not in flink_sources:
                flink_sources.append(t)
        for tbl in re.findall(r"'table-name'\s*=\s*'([a-z0-9_]+)'", sql_txt):
            if tbl not in flink_pg_sinks:
                flink_pg_sinks.append(tbl)

    bq_sink_pairs: list[tuple[str, str]] = []
    if DEFAULT_BQ_SINK_PATH.exists():
        py_txt = DEFAULT_BQ_SINK_PATH.read_text(encoding="utf-8")
        if "ecom.orders.events" in py_txt and "raw_stream_orders" in py_txt:
            bq_sink_pairs.append(("ecom.orders.events", "raw_stream_orders"))
        if "ecom.returns.events" in py_txt and "raw_stream_returns" in py_txt:
            bq_sink_pairs.append(("ecom.returns.events", "raw_stream_returns"))

    return {
        "topics": topics,
        "flink_sources": flink_sources or ["ecom.orders.events", "ecom.returns.events"],
        "flink_pg_sinks": flink_pg_sinks or ["rt_window_metrics", "rt_anomaly_alerts"],
        "flink_kafka_sinks": flink_kafka_sinks or ["ecom.alerts.anomalies"],
        "bq_sink_pairs": bq_sink_pairs
        or [
            ("ecom.orders.events", "raw_stream_orders"),
            ("ecom.returns.events", "raw_stream_returns"),
        ],
    }


def _extract_powerbi_tables(tmdl_dir: Path = DEFAULT_TMDL_DIR) -> list[str]:
    tables: list[str] = []
    if not tmdl_dir.exists():
        return tables
    for path in sorted(tmdl_dir.rglob("*.tmdl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*table\s+(?:'([^']+)'|([A-Za-z_][A-Za-z0-9_]*))", line)
            if m:
                tbl = (m.group(1) or m.group(2) or "").strip().lower()
                if tbl and tbl not in tables:
                    tables.append(tbl)
    return tables


# ==============================================================================
# Neo4jLineageGraph Client & Sync / Query Engine
# ==============================================================================
class Neo4jLineageGraph:
    """Manages Neo4j CE ontology + dbt/Kafka/Flink/column lineage graph."""

    def __init__(
        self,
        uri: Optional[str] = None,
        auth: Optional[tuple[str, str]] = None,
        cache: Optional[PostgresExecutionCache] = None,
        observability: Optional[ObservabilityManager] = None,
        manifest_path: Optional[Path | str] = None,
        ontology_path: Optional[Path | str] = None,
        assets_metadata_path: Optional[Path | str] = None,
    ) -> None:
        self.uri, self._auth = _resolve_neo4j_config(uri=uri, auth=auth)
        self.cache = cache or PostgresExecutionCache()
        self.observability = observability or ObservabilityManager()
        self.manifest_path = Path(manifest_path or DEFAULT_MANIFEST_PATH)
        self.ontology_path = Path(ontology_path or DEFAULT_ONTOLOGY_PATH)
        self.assets_metadata_path = Path(assets_metadata_path or DEFAULT_ASSETS_METADATA_PATH)
        self._driver: Optional[Driver] = None
        self._driver_lock = threading.Lock()
        self._synonyms_cache: Optional[dict[str, str]] = None

        _self_ref = weakref.ref(self)

        def _cleanup() -> None:
            inst = _self_ref()
            if inst is not None:
                inst.close()

        atexit.register(_cleanup)

    @property
    def driver(self) -> Driver:
        if self._driver is None:
            with self._driver_lock:
                if self._driver is None:
                    self._driver = GraphDatabase.driver(self.uri, auth=self._auth)
        return self._driver

    def close(self) -> None:
        with self._driver_lock:
            if self._driver is not None:
                try:
                    self._driver.close()
                except Exception:
                    pass
                self._driver = None

    def __enter__(self) -> "Neo4jLineageGraph":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def verify_connectivity(self) -> bool:
        self.driver.verify_connectivity()
        return True

    def check_apoc(self) -> bool:
        with self.driver.session() as session:
            rec = session.run("RETURN apoc.version() AS v").single()
            return bool(rec and rec["v"])

    def _ensure_constraints(self) -> None:
        with self.driver.session() as session:
            session.run(
                "CREATE CONSTRAINT graph_node_id_unique IF NOT EXISTS "
                "FOR (n:GraphNode) REQUIRE n.node_id IS UNIQUE"
            )
            session.run("CREATE INDEX graph_node_name_idx IF NOT EXISTS FOR (n:GraphNode) ON (n.name)")
            session.run("CREATE INDEX graph_node_kind_idx IF NOT EXISTS FOR (n:GraphNode) ON (n.kind)")

    def _load_ontology(self) -> dict[str, Any]:
        if not self.ontology_path.exists():
            return {}
        return yaml.safe_load(self.ontology_path.read_text(encoding="utf-8")) or {}

    def _get_synonyms(self) -> dict[str, str]:
        if self._synonyms_cache is None:
            ont = self._load_ontology()
            self._synonyms_cache = {
                str(k).strip().lower(): str(v).strip()
                for k, v in (ont.get("synonyms") or {}).items()
            }
        return self._synonyms_cache

    def _build_aliases_by_target(self, ontology: dict[str, Any]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for alias, target in (ontology.get("synonyms") or {}).items():
            out.setdefault(str(target).strip(), []).append(str(alias).strip())
        return out

    def sync_all(self, clear: bool = True) -> GraphSyncReport:
        t0 = time.perf_counter()
        self.verify_connectivity()
        self._ensure_constraints()

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        ontology = self._load_ontology()
        assets_meta = load_metadata_registry(self.assets_metadata_path)
        streaming = _extract_streaming_topology()
        pbi_tables = _extract_powerbi_tables()
        aliases_by_target = self._build_aliases_by_target(ontology)

        col_edges_count = 0
        stream_edges_count = 0
        ont_edges_count = 0

        with self.driver.session() as session:
            if clear:
                session.run("MATCH (n:GraphNode) DETACH DELETE n")

            def _upsert_node(
                node_id: str,
                label: str,
                name: str,
                kind: str,
                props: Optional[dict[str, Any]] = None,
            ) -> None:
                p = dict(props or {})
                p.setdefault("name", name)
                p.setdefault("kind", kind)
                p.setdefault("aliases", aliases_by_target.get(name, aliases_by_target.get(node_id, [])))
                session.run(
                    f"MERGE (n:GraphNode:{label} {{node_id: $node_id}}) SET n += $props",
                    node_id=node_id,
                    props=p,
                )

            def _upsert_edge(
                src_id: str,
                rel_type: str,
                dst_id: str,
                props: Optional[dict[str, Any]] = None,
            ) -> None:
                p = dict(props or {})
                session.run(
                    f"MATCH (a:GraphNode {{node_id: $src}}), (b:GraphNode {{node_id: $dst}}) "
                    f"MERGE (a)-[r:{rel_type}]->(b) SET r += $props",
                    src=src_id,
                    dst=dst_id,
                    props=p,
                )

            # ------------------------------------------------------------------
            # 1. dbt Sources, Models, Snapshots, Semantic Models, Metrics & Columns
            # ------------------------------------------------------------------
            uid_to_node_id: dict[str, str] = {}
            uid_to_name: dict[str, str] = {}
            rel_to_name: dict[str, str] = {}

            for uid, src in sorted((manifest.get("sources") or {}).items()):
                name = str(src["name"])
                nid = name
                uid_to_node_id[uid] = nid
                uid_to_name[uid] = name
                rel_name = str(src.get("relation_name") or "").replace("`", "").lower()
                if rel_name:
                    rel_to_name[rel_name] = name
                rel_to_name[name.lower()] = name
                _upsert_node(
                    nid,
                    "DataSource",
                    name,
                    "data_source",
                    {
                        "source_name": str(src.get("source_name") or ""),
                        "relation_name": str(src.get("relation_name") or ""),
                        "description": str(src.get("description") or ""),
                    },
                )

            dbt_nodes = manifest.get("nodes") or {}
            model_names: set[str] = set()
            for uid, node in sorted(dbt_nodes.items()):
                rtype = node.get("resource_type")
                if rtype not in ("model", "snapshot"):
                    continue
                name = str(node["name"])
                model_names.add(name)
                nid = name
                uid_to_node_id[uid] = nid
                uid_to_name[uid] = name
                rel_name = str(node.get("relation_name") or "").replace("`", "").lower()
                if rel_name:
                    rel_to_name[rel_name] = name
                rel_to_name[name.lower()] = name
                meta = {**(node.get("meta") or {}), **((node.get("config") or {}).get("meta") or {})}
                label = "DbtSnapshot" if rtype == "snapshot" else "DbtModel"
                _upsert_node(
                    nid,
                    label,
                    name,
                    rtype,
                    {
                        "unique_id": uid,
                        "layer": "marts" if "marts" in (node.get("fqn") or []) else (
                            "staging" if "staging" in (node.get("fqn") or []) else rtype
                        ),
                        "materialized": str((node.get("config") or {}).get("materialized") or rtype),
                        "certified": bool(meta.get("certified") is True),
                        "allowed_roles": [str(r).lower() for r in (meta.get("allowed_roles") or [])],
                        "description": str(node.get("description") or ""),
                    },
                )
                for col_name, col_def in (node.get("columns") or {}).items():
                    c_low = str(col_name).lower()
                    col_id = f"{name}.{c_low}"
                    _upsert_node(
                        col_id,
                        "Column",
                        col_id,
                        "column",
                        {
                            "model_name": name,
                            "column_name": c_low,
                            "data_type": str(col_def.get("data_type") or ""),
                            "description": str(col_def.get("description") or ""),
                        },
                    )
                    _upsert_edge(nid, "HAS_COLUMN", col_id)

            # Model/snapshot FEEDS edges + SQLGlot column-level lineage
            for uid, node in sorted(dbt_nodes.items()):
                if node.get("resource_type") not in ("model", "snapshot"):
                    continue
                dst_id = uid_to_node_id[uid]
                dst_name = uid_to_name[uid]
                for dep_uid in (node.get("depends_on") or {}).get("nodes") or []:
                    if dep_uid in uid_to_node_id:
                        _upsert_edge(uid_to_node_id[dep_uid], "FEEDS", dst_id, {"layer": "dbt"})

                compiled_sql = str(node.get("compiled_code") or "")
                if compiled_sql:
                    col_edges = _extract_column_lineage_from_sql(dst_name, compiled_sql, rel_to_name)
                    for src_m, src_c, dst_m, dst_c, method in col_edges:
                        src_col_id = f"{src_m}.{src_c}"
                        dst_col_id = f"{dst_m}.{dst_c}"
                        _upsert_node(src_col_id, "Column", src_col_id, "column", {"model_name": src_m, "column_name": src_c})
                        _upsert_node(dst_col_id, "Column", dst_col_id, "column", {"model_name": dst_m, "column_name": dst_c})
                        _upsert_edge(src_m, "HAS_COLUMN", src_col_id)
                        _upsert_edge(dst_m, "HAS_COLUMN", dst_col_id)
                        _upsert_edge(src_col_id, "DERIVES_COLUMN", dst_col_id, {"method": method})
                        col_edges_count += 1

            # Semantic Models & Metrics
            for uid, sm in sorted((manifest.get("semantic_models") or {}).items()):
                name = str(sm["name"])
                uid_to_node_id[uid] = name
                _upsert_node(
                    name,
                    "SemanticModel",
                    name,
                    "semantic_model",
                    {"description": str(sm.get("description") or "")},
                )
                for dep_uid in (sm.get("depends_on") or {}).get("nodes") or []:
                    if dep_uid in uid_to_node_id:
                        _upsert_edge(uid_to_node_id[dep_uid], "FEEDS", name, {"layer": "semantic"})

            for uid, mt in sorted((manifest.get("metrics") or {}).items()):
                name = str(mt["name"])
                uid_to_node_id[uid] = name
                meta = {**(mt.get("meta") or {}), **((mt.get("config") or {}).get("meta") or {})}
                _upsert_node(
                    name,
                    "Metric",
                    name,
                    "metric",
                    {
                        "metric_type": str(mt.get("type") or ""),
                        "certified": bool(meta.get("certified", True)),
                        "metric_tier": str(meta.get("metric_tier") or "core"),
                        "description": str(mt.get("description") or ""),
                    },
                )
                for dep_uid in (mt.get("depends_on") or {}).get("nodes") or []:
                    if dep_uid in uid_to_node_id:
                        _upsert_edge(uid_to_node_id[dep_uid], "MEASURED_BY", name, {"layer": "metricflow"})

            # ------------------------------------------------------------------
            # 2. Streaming Lineage (Producer -> Kafka -> Flink / Storage Write API)
            # ------------------------------------------------------------------
            _upsert_node(
                "event_producer",
                "StreamingJob",
                "event_producer",
                "streaming_job",
                {"engine": "python_confluent_kafka", "description": "Simulated e-commerce event producer."},
            )
            _upsert_node(
                "flink_realtime_metrics",
                "StreamingJob",
                "flink_realtime_metrics",
                "streaming_job",
                {"engine": "apache_flink_sql", "description": "5m TUMBLE & 15m HOP sliding window + anomaly detection."},
            )
            _upsert_node(
                "bq_storage_sink",
                "StreamingJob",
                "bq_storage_sink",
                "streaming_job",
                {"engine": "bigquery_storage_write_api", "description": "Zero-cost Storage Write API _default stream sink."},
            )

            for topic in streaming["topics"]:
                _upsert_node(topic, "KafkaTopic", topic, "kafka_topic", {"broker": "kafka_kraft"})
                if "alerts" not in topic:
                    _upsert_edge("event_producer", "FEEDS", topic, {"layer": "streaming"})
                    stream_edges_count += 1

            for src_topic in streaming["flink_sources"]:
                _upsert_edge(src_topic, "FEEDS", "flink_realtime_metrics", {"layer": "streaming"})
                stream_edges_count += 1

            for rt_tbl in streaming["flink_pg_sinks"]:
                _upsert_node(rt_tbl, "RealtimeTable", rt_tbl, "realtime_table", {"store": "postgresql"})
                _upsert_edge("flink_realtime_metrics", "FEEDS", rt_tbl, {"layer": "streaming_jdbc"})
                stream_edges_count += 1

            for alert_topic in streaming["flink_kafka_sinks"]:
                _upsert_edge("flink_realtime_metrics", "FEEDS", alert_topic, {"layer": "streaming_alert"})
                stream_edges_count += 1

            for kafka_topic, bq_raw_tbl in streaming["bq_sink_pairs"]:
                _upsert_edge(kafka_topic, "FEEDS", "bq_storage_sink", {"layer": "streaming"})
                _upsert_edge("bq_storage_sink", "FEEDS", bq_raw_tbl, {"layer": "storage_write_api"})
                stream_edges_count += 2

            # ------------------------------------------------------------------
            # 3. Power BI TMDL Exposure Lineage
            # ------------------------------------------------------------------
            for pbi_tbl in pbi_tables:
                pbi_id = f"pbi:{pbi_tbl}"
                _upsert_node(pbi_id, "PowerBITable", pbi_tbl, "powerbi_table", {"tool": "powerbi_pbip"})
                if pbi_tbl in model_names:
                    _upsert_edge(pbi_tbl, "EXPOSED_IN_BI", pbi_id, {"layer": "bi"})

            # ------------------------------------------------------------------
            # 4. Business Ontology (Entities, Metric Decomposition, Factors, Docs)
            # ------------------------------------------------------------------
            for ent_id, ent in sorted((ontology.get("entities") or {}).items()):
                _upsert_node(
                    ent_id,
                    "BusinessEntity",
                    ent_id,
                    "business_entity",
                    {
                        "name_en": str(ent.get("name_en") or ent_id),
                        "name_ja": str(ent.get("name_ja") or ent_id),
                        "description_en": str(ent.get("description_en") or ""),
                        "description_ja": str(ent.get("description_ja") or ""),
                        "primary_key": str(ent.get("primary_key") or ""),
                    },
                )
                for m_name in ent.get("backed_by_models") or []:
                    if m_name in model_names:
                        _upsert_edge(ent_id, "BACKED_BY", m_name, {"layer": "ontology"})
                        ont_edges_count += 1

            for er in ontology.get("entity_relationships") or []:
                _upsert_edge(
                    str(er["from"]),
                    "RELATES_TO",
                    str(er["to"]),
                    {"relation": str(er["rel"]), "description": str(er.get("description") or "")},
                )
                ont_edges_count += 1

            for f_id, fac in sorted((ontology.get("causal_factors") or {}).items()):
                _upsert_node(
                    f_id,
                    "CausalFactor",
                    f_id,
                    "causal_factor",
                    {
                        "name_en": str(fac.get("name_en") or f_id),
                        "name_ja": str(fac.get("name_ja") or f_id),
                        "description_en": str(fac.get("description_en") or ""),
                        "description_ja": str(fac.get("description_ja") or ""),
                        "related_skus": list(fac.get("related_skus") or []),
                    },
                )
                for doc_path in fac.get("documented_in") or []:
                    norm_dp = str(doc_path).replace("\\", "/")
                    d_meta = assets_meta.get(norm_dp, {})
                    _upsert_node(
                        f"doc:{norm_dp}",
                        "PolicyDoc",
                        norm_dp,
                        "policy_doc",
                        {
                            "doc_path": norm_dp,
                            "title": str(d_meta.get("title") or norm_dp),
                            "lang": str(d_meta.get("lang") or "en"),
                            "acl_roles": [str(r).lower() for r in (d_meta.get("acl_roles") or ["exec"])],
                        },
                    )
                    _upsert_edge(f_id, "DOCUMENTED_IN", f"doc:{norm_dp}", {"layer": "ontology"})
                    ont_edges_count += 1

            for m_id, decomp in sorted((ontology.get("metric_decomposition") or {}).items()):
                # Ensure virtual component metric `cogs` exists in graph
                if m_id not in uid_to_node_id.values():
                    _upsert_node(
                        m_id,
                        "Metric",
                        m_id,
                        "metric",
                        {
                            "metric_type": "component",
                            "formula": str(decomp.get("formula") or ""),
                            "certified": True,
                        },
                    )
                else:
                    session.run(
                        "MATCH (n:GraphNode {node_id: $nid}) SET n.formula = $formula",
                        nid=m_id,
                        formula=str(decomp.get("formula") or ""),
                    )

                for comp in decomp.get("components") or []:
                    t_id = str(comp["target"])
                    if t_id not in uid_to_node_id.values():
                        _upsert_node(t_id, "Metric", t_id, "metric", {"metric_type": "component", "certified": True})
                    _upsert_edge(
                        m_id,
                        "DECOMPOSED_INTO",
                        t_id,
                        {"operator": str(comp.get("operator") or ""), "role": str(comp.get("role") or "")},
                    )
                    ont_edges_count += 1

                for rt_name in decomp.get("monitored_by_realtime") or []:
                    _upsert_edge(m_id, "MONITORED_BY_REALTIME", str(rt_name), {"layer": "ontology"})
                    ont_edges_count += 1

                for fac_id in decomp.get("causal_factors") or []:
                    _upsert_edge(m_id, "DRIVEN_BY_FACTOR", str(fac_id), {"layer": "ontology"})
                    ont_edges_count += 1

        stats = self.get_stats()
        return GraphSyncReport(
            neo4j_uri=self.uri,
            nodes_total=stats["nodes_total"],
            edges_total=stats["edges_total"],
            nodes_by_label=stats["nodes_by_label"],
            edges_by_type=stats["edges_by_type"],
            column_lineage_edges=col_edges_count,
            streaming_edges=stream_edges_count,
            ontology_edges=ont_edges_count,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )

    def get_stats(self) -> dict[str, Any]:
        with self.driver.session() as session:
            n_tot = int(session.run("MATCH (n:GraphNode) RETURN count(n) AS c").single()["c"])
            e_tot = int(session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"])
            lbl_rows = session.run(
                "MATCH (n:GraphNode) UNWIND labels(n) AS lbl "
                "WITH lbl WHERE lbl <> 'GraphNode' "
                "RETURN lbl, count(*) AS c ORDER BY lbl"
            ).data()
            rel_rows = session.run(
                "MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS c ORDER BY t"
            ).data()
        return {
            "nodes_total": n_tot,
            "edges_total": e_tot,
            "nodes_by_label": {r["lbl"]: int(r["c"]) for r in lbl_rows},
            "edges_by_type": {r["t"]: int(r["c"]) for r in rel_rows},
        }

    def _resolve_entity_node(self, entity: str) -> Optional[dict[str, Any]]:
        raw = (entity or "").strip()
        if not raw:
            return None
        low = raw.lower()
        synonyms = self._get_synonyms()
        candidates = [raw, low]
        if low in synonyms:
            candidates.insert(0, synonyms[low])
        if raw in synonyms:
            candidates.insert(0, synonyms[raw])

        with self.driver.session() as session:
            for cand in candidates:
                rec = session.run(
                    """
                    MATCH (n:GraphNode)
                    WHERE toLower(n.node_id) = toLower($cand)
                       OR toLower(n.name) = toLower($cand)
                       OR toLower(coalesce(n.name_ja, '')) = toLower($cand)
                       OR toLower(coalesce(n.name_en, '')) = toLower($cand)
                       OR any(a IN coalesce(n.aliases, []) WHERE toLower(a) = toLower($cand))
                    RETURN n.node_id AS node_id, labels(n) AS labels, n.name AS name,
                           coalesce(n.kind, '') AS kind, coalesce(n.description, '') AS description
                    LIMIT 1
                    """,
                    cand=cand,
                ).single()
                if rec:
                    return dict(rec)

            # Fallback partial contains match
            rec = session.run(
                """
                MATCH (n:GraphNode)
                WHERE toLower(n.node_id) CONTAINS toLower($q)
                   OR toLower(n.name) CONTAINS toLower($q)
                   OR toLower(coalesce(n.name_ja, '')) CONTAINS toLower($q)
                   OR toLower(coalesce(n.name_en, '')) CONTAINS toLower($q)
                RETURN n.node_id AS node_id, labels(n) AS labels, n.name AS name,
                       coalesce(n.kind, '') AS kind, coalesce(n.description, '') AS description
                ORDER BY size(n.node_id) ASC
                LIMIT 1
                """,
                q=raw,
            ).single()
            return dict(rec) if rec else None

    @staticmethod
    def _path_is_allowed_for_role(path_nodes: list[Any], norm_role: str) -> bool:
        for node in path_nodes:
            labels = set(node.labels)
            if "PolicyDoc" in labels:
                roles = [str(r).lower() for r in (node.get("acl_roles") or [])]
                if norm_role not in roles:
                    return False
        return True

    @staticmethod
    def _format_path(path_obj: Any) -> str:
        parts: list[str] = []
        nodes = list(path_obj.nodes)
        rels = list(path_obj.relationships)
        for idx, n in enumerate(nodes):
            parts.append(str(n.get("name") or n.get("node_id")))
            if idx < len(rels):
                r_type = rels[idx].type
                op = rels[idx].get("operator") or rels[idx].get("relation") or ""
                if op:
                    parts.append(f"-[{r_type}:{op}]->")
                else:
                    parts.append(f"-[{r_type}]->")
        return " ".join(parts)

    def query_lineage_graph(
        self,
        entity: str,
        hops: int = 4,
        direction: str = "both",
        include_columns: bool = False,
        role: str = "analyst",
    ) -> LineageQueryResult:
        clamped_hops = max(1, min(int(hops), 8))
        norm_dir = (direction or "both").strip().lower()
        norm_role = (role or "analyst").strip().lower()
        if norm_dir not in ("upstream", "downstream", "both", "ontology"):
            norm_dir = "both"

        cache_key = PostgresExecutionCache.compute_key(
            "neo4j_lineage",
            {
                "entity": (entity or "").strip().lower(),
                "hops": clamped_hops,
                "direction": norm_dir,
                "include_columns": bool(include_columns),
                "role": norm_role,
            },
        )
        cached = self.cache.get("neo4j_lineage", cache_key)
        if cached is not None:
            return LineageQueryResult(
                entity=cached["entity"],
                resolved_node_id=cached.get("resolved_node_id"),
                resolved_label=cached.get("resolved_label"),
                hops=int(cached["hops"]),
                direction=str(cached["direction"]),
                role=str(cached["role"]),
                upstream_paths=list(cached.get("upstream_paths") or []),
                downstream_paths=list(cached.get("downstream_paths") or []),
                ontology_paths=list(cached.get("ontology_paths") or []),
                column_lineage_paths=list(cached.get("column_lineage_paths") or []),
                nodes=list(cached.get("nodes") or []),
                cypher_queries=list(cached.get("cypher_queries") or []),
                cache_hit=True,
            )

        with self.observability.tool_span(
            name="query_lineage_graph",
            input={
                "entity": entity,
                "hops": clamped_hops,
                "direction": norm_dir,
                "include_columns": include_columns,
                "role": norm_role,
            },
        ) as span:
            resolved = self._resolve_entity_node(entity)
            if resolved is None:
                res = LineageQueryResult(
                    entity=entity,
                    resolved_node_id=None,
                    resolved_label=None,
                    hops=clamped_hops,
                    direction=norm_dir,
                    role=norm_role,
                    cache_hit=False,
                )
                return res

            node_id = str(resolved["node_id"])
            labels = [lbl for lbl in (resolved.get("labels") or []) if lbl != "GraphNode"]
            primary_label = labels[0] if labels else "GraphNode"

            upstream_paths: set[str] = set()
            downstream_paths: set[str] = set()
            ontology_paths: set[str] = set()
            column_paths: set[str] = set()
            node_summaries: dict[str, dict[str, Any]] = {
                node_id: {
                    "node_id": node_id,
                    "label": primary_label,
                    "name": resolved.get("name"),
                    "kind": resolved.get("kind"),
                }
            }
            cyphers: list[str] = []

            def _record_nodes(p_nodes: list[Any]) -> None:
                for n in p_nodes:
                    nid = str(n.get("node_id") or "")
                    if not nid or nid in node_summaries:
                        continue
                    n_lbls = [l for l in n.labels if l != "GraphNode"]
                    node_summaries[nid] = {
                        "node_id": nid,
                        "label": n_lbls[0] if n_lbls else "GraphNode",
                        "name": n.get("name"),
                        "kind": n.get("kind"),
                    }

            with self.driver.session() as session:
                if norm_dir in ("upstream", "both"):
                    q_up = (
                        f"MATCH p = (src:GraphNode)-[:FEEDS|DERIVES_COLUMN*1..{clamped_hops}]->"
                        f"(t:GraphNode {{node_id: $nid}}) "
                        f"WHERE NOT src:Column OR t:Column "
                        f"RETURN p LIMIT 60"
                    )
                    cyphers.append(q_up)
                    for rec in session.run(q_up, nid=node_id):
                        p = rec["p"]
                        if self._path_is_allowed_for_role(p.nodes, norm_role):
                            upstream_paths.add(self._format_path(p))
                            _record_nodes(p.nodes)

                if norm_dir in ("downstream", "both"):
                    q_down = (
                        f"MATCH p = (s:GraphNode {{node_id: $nid}})-"
                        f"[:FEEDS|DERIVES_COLUMN|MEASURED_BY|EXPOSED_IN_BI*1..{clamped_hops}]->(dst:GraphNode) "
                        f"WHERE NOT dst:Column OR s:Column "
                        f"RETURN p LIMIT 60"
                    )
                    cyphers.append(q_down)
                    for rec in session.run(q_down, nid=node_id):
                        p = rec["p"]
                        if self._path_is_allowed_for_role(p.nodes, norm_role):
                            downstream_paths.add(self._format_path(p))
                            _record_nodes(p.nodes)

                if norm_dir in ("ontology", "both"):
                    q_ont = (
                        f"MATCH p = (m:GraphNode {{node_id: $nid}})-"
                        f"[:DECOMPOSED_INTO|DRIVEN_BY_FACTOR|MONITORED_BY_REALTIME|DOCUMENTED_IN|BACKED_BY|RELATES_TO*1..{clamped_hops}]->"
                        f"(f:GraphNode) "
                        f"RETURN p LIMIT 60"
                    )
                    cyphers.append(q_ont)
                    for rec in session.run(q_ont, nid=node_id):
                        p = rec["p"]
                        if self._path_is_allowed_for_role(p.nodes, norm_role):
                            ontology_paths.add(self._format_path(p))
                            _record_nodes(p.nodes)

                if include_columns or primary_label == "Column":
                    if primary_label == "Column":
                        q_col = (
                            f"MATCH p = (c1:Column)-[:DERIVES_COLUMN*1..{clamped_hops}]->"
                            f"(c2:Column {{node_id: $nid}}) RETURN p LIMIT 40"
                        )
                        cyphers.append(q_col)
                        for rec in session.run(q_col, nid=node_id):
                            p = rec["p"]
                            column_paths.add(self._format_path(p))
                            _record_nodes(p.nodes)
                        q_col_d = (
                            f"MATCH p = (c1:Column {{node_id: $nid}})-[:DERIVES_COLUMN*1..{clamped_hops}]->"
                            f"(c2:Column) RETURN p LIMIT 40"
                        )
                        cyphers.append(q_col_d)
                        for rec in session.run(q_col_d, nid=node_id):
                            p = rec["p"]
                            column_paths.add(self._format_path(p))
                            _record_nodes(p.nodes)
                    elif primary_label == "DbtModel":
                        q_col_m = (
                            f"MATCH (m:GraphNode {{node_id: $nid}})-[:HAS_COLUMN]->(c:Column) "
                            f"MATCH p = (src:Column)-[:DERIVES_COLUMN*1..{min(clamped_hops, 3)}]->(c) "
                            f"RETURN p LIMIT 40"
                        )
                        cyphers.append(q_col_m)
                        for rec in session.run(q_col_m, nid=node_id):
                            p = rec["p"]
                            column_paths.add(self._format_path(p))
                            _record_nodes(p.nodes)

            res = LineageQueryResult(
                entity=entity,
                resolved_node_id=node_id,
                resolved_label=primary_label,
                hops=clamped_hops,
                direction=norm_dir,
                role=norm_role,
                upstream_paths=sorted(upstream_paths)[:30],
                downstream_paths=sorted(downstream_paths)[:30],
                ontology_paths=sorted(ontology_paths)[:30],
                column_lineage_paths=sorted(column_paths)[:30],
                nodes=sorted(node_summaries.values(), key=lambda x: str(x["node_id"]))[:40],
                cypher_queries=cyphers,
                cache_hit=False,
            )

            self.cache.set(
                namespace="neo4j_lineage",
                cache_key=cache_key,
                model_or_target=self.uri,
                response_json=res.to_dict(),
            )
            if span is not None:
                span.update(
                    output={
                        "resolved_node_id": node_id,
                        "upstream_count": len(res.upstream_paths),
                        "downstream_count": len(res.downstream_paths),
                        "ontology_count": len(res.ontology_paths),
                        "column_count": len(res.column_lineage_paths),
                    }
                )
            return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Neo4j CE Ontology & dbt/Kafka Lineage Graph (M7).")
    parser.add_argument("--sync", action="store_true", help="Sync dbt manifest, streaming, TMDL, and ontology into Neo4j.")
    parser.add_argument("--stats", action="store_true", help="Show Neo4j graph counts.")
    parser.add_argument("--query", type=str, default=None, help="Run multi-hop Cypher lineage query.")
    parser.add_argument("--hops", type=int, default=5)
    parser.add_argument("--direction", type=str, default="both")
    parser.add_argument("--include-columns", action="store_true")
    parser.add_argument("--role", type=str, default="analyst")
    args = parser.parse_args()

    graph = Neo4jLineageGraph()
    try:
        if args.sync:
            rep = graph.sync_all(clear=True)
            print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        elif args.query:
            res = graph.query_lineage_graph(
                entity=args.query,
                hops=args.hops,
                direction=args.direction,
                include_columns=args.include_columns,
                role=args.role,
            )
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(json.dumps(graph.get_stats(), indent=2, ensure_ascii=False))
    finally:
        graph.close()


if __name__ == "__main__":
    main()
