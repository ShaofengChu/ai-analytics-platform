"""Local Open-Source MetricFlow Semantic Layer Service (EDD v2.1).

Loads `dbt/target/semantic_manifest.json`, compiles queries via `MetricFlowEngine`,
validates compiled SQL through `agent/guards.py` (SQLGlot AST + certified allowlist
+ RBAC + dry_run < 500MB), and caches results in PostgreSQL `execution_cache`.
"""

from __future__ import annotations

import datetime
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from metricflow.data_table.mf_table import MetricFlowDataTable
from metricflow.engine.metricflow_engine import MetricFlowEngine, MetricFlowQueryRequest
from metricflow.protocols.sql_client import SqlClient, SqlEngine
from metricflow.sql.render.big_query import BigQuerySqlPlanRenderer
from metricflow.sql.render.duckdb_renderer import DuckDbSqlPlanRenderer
from metricflow.sql.render.sql_plan_renderer import SqlPlanRenderer
from metricflow_semantics.model.dbt_manifest_parser import parse_manifest_from_dbt_generated_manifest
from metricflow_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from metricflow_semantics.sql.sql_bind_parameters import SqlBindParameterSet

from agent.cache import PostgresExecutionCache
from agent.guards import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SEMANTIC_MANIFEST_PATH,
    MAX_BYTES_BILLED_CAP,
    CertifiedCatalog,
    SafeBigQueryExecutor,
)


class _CompileOnlySqlClient(SqlClient):
    """Minimal SqlClient used by MetricFlowEngine for SQL compilation and explain."""

    def __init__(self, engine_type: SqlEngine = SqlEngine.BIGQUERY) -> None:
        self._engine_type = engine_type
        self._renderer: SqlPlanRenderer = (
            DuckDbSqlPlanRenderer() if engine_type == SqlEngine.DUCKDB else BigQuerySqlPlanRenderer()
        )

    @property
    def sql_engine_type(self) -> SqlEngine:
        return self._engine_type

    @property
    def sql_plan_renderer(self) -> SqlPlanRenderer:
        return self._renderer

    def query(
        self,
        stmt: str,
        sql_bind_parameter_set: SqlBindParameterSet = SqlBindParameterSet(),
    ) -> MetricFlowDataTable:
        raise NotImplementedError("Use MetricFlowService.run_metric() for guarded execution.")

    def execute(
        self,
        stmt: str,
        sql_bind_parameter_set: SqlBindParameterSet = SqlBindParameterSet(),
    ) -> None:
        raise NotImplementedError("Write/execute operations are disabled on semantic layer.")

    def dry_run(
        self,
        stmt: str,
        sql_bind_parameter_set: SqlBindParameterSet = SqlBindParameterSet(),
    ) -> None:
        return None

    def close(self) -> None:
        return None

    def render_bind_parameter_key(self, bind_parameter_key: str) -> str:
        return f"@{bind_parameter_key}"


@dataclass
class MetricQueryResult:
    metrics: list[str]
    group_by: list[str]
    where: list[str]
    columns: list[str]
    rows: list[dict[str, Any]]
    compiled_sql: str
    bytes_processed_estimate: int
    bytes_billed: int
    cache_hit: bool
    cloud_executed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "group_by": self.group_by,
            "where": self.where,
            "columns": self.columns,
            "rows": self.rows,
            "row_count": len(self.rows),
            "compiled_sql": self.compiled_sql,
            "bytes_processed_estimate": self.bytes_processed_estimate,
            "bytes_billed": self.bytes_billed,
            "cache_hit": self.cache_hit,
            "cloud_executed": self.cloud_executed,
        }


_TIME_GRAINS = {"day", "week", "month", "quarter", "year"}
_SIMPLE_PREDICATE_RE = re.compile(
    r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*(=|!=|<>|>=|<=|>|<|IN|in|NOT IN|not in)\s*(.+?)\s*$"
)


def _parse_iso_datetime(value: Optional[str]) -> Optional[datetime.datetime]:
    if not value:
        return None
    s = value.strip()
    if len(s) == 10:
        return datetime.datetime.fromisoformat(s)
    dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return dt.replace(tzinfo=None)


class MetricFlowService:
    """Compiles semantic queries with MetricFlow and executes them through guarded BigQuery."""

    def __init__(
        self,
        manifest_path: Optional[Path | str] = None,
        semantic_manifest_path: Optional[Path | str] = None,
        catalog: Optional[CertifiedCatalog] = None,
        cache: Optional[PostgresExecutionCache] = None,
        executor: Optional[SafeBigQueryExecutor] = None,
        use_local_lakehouse: Optional[bool] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path or DEFAULT_MANIFEST_PATH)
        self.semantic_manifest_path = Path(semantic_manifest_path or DEFAULT_SEMANTIC_MANIFEST_PATH)
        if not self.semantic_manifest_path.exists():
            raise FileNotFoundError(
                f"MetricFlow semantic_manifest.json not found at {self.semantic_manifest_path}. "
                "Run `dbt parse` or `dbt build` first."
            )

        self.cache = cache or PostgresExecutionCache()
        self.catalog = catalog or CertifiedCatalog.from_dbt_artifacts(
            manifest_path=self.manifest_path,
            semantic_manifest_path=self.semantic_manifest_path,
        )
        self.executor = executor or SafeBigQueryExecutor(
            catalog=self.catalog,
            cache=self.cache,
            max_bytes=MAX_BYTES_BILLED_CAP,
        )

        if use_local_lakehouse is None:
            use_local_lakehouse = os.getenv("USE_LOCAL_LAKEHOUSE", "false").lower() == "true"
        self.use_local_lakehouse = use_local_lakehouse
        self._engine_type = SqlEngine.DUCKDB if use_local_lakehouse else SqlEngine.BIGQUERY

        raw_manifest = self.semantic_manifest_path.read_text(encoding="utf-8")
        self._manifest_json = json.loads(raw_manifest)
        self._pydantic_manifest = parse_manifest_from_dbt_generated_manifest(raw_manifest)
        self._manifest_lookup = SemanticManifestLookup(self._pydantic_manifest)
        self._mf_engine = MetricFlowEngine(
            semantic_manifest_lookup=self._manifest_lookup,
            sql_client=_CompileOnlySqlClient(self._engine_type),
        )

        self._dim_alias_map, self._time_dim_names = self._build_dimension_maps()

    def _build_dimension_maps(self) -> tuple[dict[str, str], set[str]]:
        alias_map: dict[str, str] = {}
        time_dims: set[str] = {"metric_time"}
        for g in _TIME_GRAINS:
            alias_map[g] = f"metric_time__{g}"
            alias_map[f"metric_time__{g}"] = f"metric_time__{g}"
        alias_map["metric_time"] = "metric_time__day"

        for dim in self._mf_engine.list_dimensions():
            dunder = dim.dunder_name
            short = dim.name
            is_time = str(dim.type).lower().endswith("time")
            if is_time:
                time_dims.add(short)
                time_dims.add(dunder)
                if dunder not in alias_map:
                    alias_map[dunder] = f"{dunder}__day"
                if short not in alias_map:
                    alias_map[short] = f"{dunder}__day"
                for g in _TIME_GRAINS:
                    alias_map[f"{dunder}__{g}"] = f"{dunder}__{g}"
                    alias_map.setdefault(f"{short}__{g}", f"{dunder}__{g}")
            else:
                alias_map[dunder] = dunder
                alias_map.setdefault(short, dunder)

        return alias_map, time_dims

    def resolve_group_by(self, item: str) -> str:
        key = item.strip()
        if key in self._dim_alias_map:
            return self._dim_alias_map[key]
        low = key.lower()
        for k, v in self._dim_alias_map.items():
            if k.lower() == low:
                return v
        return key

    def normalize_where_clause(self, clause: str) -> str:
        """Translate friendly `dim = 'val'` predicates into MetricFlow Jinja syntax."""
        text = clause.strip()
        if not text:
            return text
        if "{{" in text and "}}" in text:
            return text

        # Split simple top-level AND clauses when possible
        parts = re.split(r"\s+(?i:AND)\s+", text)
        translated_parts: list[str] = []
        for part in parts:
            m = _SIMPLE_PREDICATE_RE.match(part)
            if not m:
                translated_parts.append(part)
                continue
            lhs, op, rhs = m.group(1), m.group(2), m.group(3)
            resolved = self.resolve_group_by(lhs)
            if "__" in resolved:
                entity_part, rest = resolved.split("__", 1)
                if rest in self._time_dim_names or any(rest.endswith(f"__{g}") for g in _TIME_GRAINS):
                    if "__" in rest:
                        dim_name, grain = rest.split("__", 1)
                    else:
                        dim_name, grain = rest, "day"
                    translated_parts.append(
                        f"{{{{ TimeDimension('{entity_part}__{dim_name}', '{grain}') }}}} {op} {rhs}"
                    )
                elif entity_part == "metric_time":
                    translated_parts.append(f"{{{{ TimeDimension('metric_time', '{rest}') }}}} {op} {rhs}")
                else:
                    translated_parts.append(f"{{{{ Dimension('{resolved}') }}}} {op} {rhs}")
            else:
                translated_parts.append(part)
        return " AND ".join(translated_parts)

    def _canonicalize_columns(self, columns: list[str], rows: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
        """Keep MetricFlow output column names cleanly lowercased and consistent."""
        clean_cols = [c.lower() for c in columns]
        clean_rows: list[dict[str, Any]] = []
        for row in rows:
            clean_rows.append({k.lower(): v for k, v in row.items()})
        return clean_cols, clean_rows

    def list_metrics(self, core_only: bool = False) -> list[dict[str, Any]]:
        metrics_meta: dict[str, dict[str, Any]] = {}
        for m_raw in self._manifest_json.get("metrics") or []:
            cfg_meta = (m_raw.get("config") or {}).get("meta") or {}
            metrics_meta[m_raw["name"]] = cfg_meta

        items: list[dict[str, Any]] = []
        for m in self._mf_engine.list_metrics(include_dimensions=True):
            meta = metrics_meta.get(m.name, {})
            tier = meta.get("metric_tier", "core")
            if core_only and tier != "core":
                continue
            items.append(
                {
                    "name": m.name,
                    "label": m.label or m.name,
                    "type": str(m.type.value if hasattr(m.type, "value") else m.type),
                    "description": m.description or "",
                    "certified": bool(meta.get("certified", True)),
                    "metric_tier": tier,
                    "dimensions": sorted({d.dunder_name for d in (m.dimensions or [])}),
                }
            )
        return sorted(items, key=lambda x: x["name"])

    def list_dimensions(self, metric_names: Optional[list[str]] = None) -> list[dict[str, Any]]:
        dims = self._mf_engine.list_dimensions(metric_names=metric_names)
        return [
            {
                "name": d.name,
                "dunder_name": d.dunder_name,
                "type": str(d.type.value if hasattr(d.type, "value") else d.type),
                "description": d.description or "",
            }
            for d in dims
        ]

    def get_catalog_summary_for_prompt(self) -> str:
        """Compact JA/EN-friendly semantic catalog description for LLM routing prompts."""
        metrics = self.list_metrics(core_only=True)
        lines = ["Available certified MetricFlow metrics (use exact metric names):"]
        for m in metrics:
            lines.append(f"- {m['name']} ({m['type']}): {m['description']}")
        lines.append("\nCommon group_by dimensions:")
        lines.append(
            "- order_item__product_category, order_item__product_department, "
            "order_item__product_brand, order_item__distribution_center_name, "
            "order_item__user_country, order_item__user_traffic_source, "
            "order_item__user_gender, order_item__order_status, order_item__data_source"
        )
        lines.append("- metric_time__day, metric_time__week, metric_time__month, metric_time__quarter, metric_time__year")
        return "\n".join(lines)

    def explain_metric(
        self,
        metrics: Sequence[str],
        group_by: Optional[Sequence[str]] = None,
        where: Optional[Sequence[str]] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        order_by: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
    ) -> str:
        resolved_group_by = [self.resolve_group_by(g) for g in (group_by or [])]
        normalized_where = [self.normalize_where_clause(w) for w in (where or []) if w and w.strip()]
        resolved_order_by = None
        if order_by:
            resolved_order_by = []
            metric_set = set(metrics)
            for item in order_by:
                desc = item.startswith("-")
                raw_name = item[1:] if desc else item
                mapped = raw_name if raw_name in metric_set else self.resolve_group_by(raw_name)
                resolved_order_by.append(f"-{mapped}" if desc else mapped)

        req = MetricFlowQueryRequest.create(
            metric_names=list(metrics),
            group_by_names=resolved_group_by or None,
            where_constraints=normalized_where or None,
            time_constraint_start=_parse_iso_datetime(start_time),
            time_constraint_end=_parse_iso_datetime(end_time),
            order_by_names=resolved_order_by,
            limit=limit,
        )
        explain_result = self._mf_engine.explain(req)
        return explain_result.sql_statement.sql

    def run_metric(
        self,
        metrics: Sequence[str],
        group_by: Optional[Sequence[str]] = None,
        where: Optional[Sequence[str]] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        order_by: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
        role: str = "analyst",
    ) -> MetricQueryResult:
        if not metrics:
            raise ValueError("At least one metric name must be specified.")

        resolved_group_by = [self.resolve_group_by(g) for g in (group_by or [])]
        normalized_where = [self.normalize_where_clause(w) for w in (where or []) if w and w.strip()]
        compiled_sql = self.explain_metric(
            metrics=metrics,
            group_by=resolved_group_by,
            where=normalized_where,
            start_time=start_time,
            end_time=end_time,
            order_by=order_by,
            limit=limit,
        )

        # Execute through guarded BigQuery runner with cache namespace 'metricflow_query'
        exec_result = self.executor.execute_sql(
            sql=compiled_sql,
            role=role,
            allow_time_spine=True,
            cache_namespace="metricflow_query",
        )
        cols, rows = self._canonicalize_columns(exec_result.columns, exec_result.rows)

        return MetricQueryResult(
            metrics=list(metrics),
            group_by=resolved_group_by,
            where=normalized_where,
            columns=cols,
            rows=rows,
            compiled_sql=compiled_sql,
            bytes_processed_estimate=exec_result.bytes_processed_estimate,
            bytes_billed=exec_result.bytes_billed,
            cache_hit=exec_result.cache_hit,
            cloud_executed=exec_result.cloud_executed,
        )
