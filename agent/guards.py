"""SQLGlot AST Security Guards, Certified Catalog & BigQuery Cost Cap (EDD v2.1).

Enforces:
- Single-statement, read-only SQL (no DML, DDL, scripting, or command statements).
- Dynamic table allowlist loaded exclusively from `dbt/target/manifest.json`
  (`meta.certified: true`) + RBAC `allowed_roles` check. Zero hardcoded table names.
- BigQuery `dry_run` check strictly enforcing `bytes_processed < 500 MB` (524,288,000 bytes).
- Deterministic PostgreSQL caching for executed safe queries.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import sqlglot
from google.cloud import bigquery
from sqlglot import exp

from agent.cache import PostgresExecutionCache

MAX_BYTES_BILLED_CAP = 524_288_000  # 500 MB hard cap per query

DEFAULT_ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = DEFAULT_ROOT_DIR / "dbt" / "target" / "manifest.json"
DEFAULT_SEMANTIC_MANIFEST_PATH = DEFAULT_ROOT_DIR / "dbt" / "target" / "semantic_manifest.json"

_READ_ONLY_ROOT_TYPES = tuple(
    t
    for t in (
        getattr(exp, "Select", None),
        getattr(exp, "Union", None),
        getattr(exp, "Intersect", None),
        getattr(exp, "Except", None),
    )
    if t is not None
)

_FORBIDDEN_AST_TYPES = tuple(
    t
    for t in (
        getattr(exp, "Insert", None),
        getattr(exp, "Update", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Merge", None),
        getattr(exp, "Create", None),
        getattr(exp, "Drop", None),
        getattr(exp, "Alter", None),
        getattr(exp, "TruncateTable", None),
        getattr(exp, "Truncate", None),
        getattr(exp, "Grant", None),
        getattr(exp, "Revoke", None),
        getattr(exp, "Command", None),
        getattr(exp, "Copy", None),
        getattr(exp, "LoadData", None),
        getattr(exp, "Set", None),
        getattr(exp, "Declare", None),
        getattr(exp, "Use", None),
        getattr(exp, "Transaction", None),
        getattr(exp, "Commit", None),
        getattr(exp, "Rollback", None),
    )
    if t is not None
)


class GuardrailError(Exception):
    """Base exception for all data-access and cost guardrails."""


class ReadOnlyViolationError(GuardrailError):
    """Raised when SQL is empty, multi-statement, or contains non-read-only AST nodes."""


class UnauthorizedTableError(GuardrailError):
    """Raised when SQL references a table that is not certified in dbt manifest."""


class RoleAccessDeniedError(GuardrailError):
    """Raised when the caller role is not allowed to query a certified table."""


class QueryCostLimitExceededError(GuardrailError):
    """Raised when BigQuery dry_run estimates >= MAX_BYTES_BILLED_CAP bytes."""


def _clean_ident(value: Optional[str]) -> str:
    return (value or "").strip().strip("`").strip('"').lower()


def _normalize_relation_key(relation_name: str) -> tuple[str, str, str]:
    cleaned = relation_name.strip().replace("`", "").replace('"', "")
    parts = [p.strip().lower() for p in cleaned.split(".") if p.strip()]
    if len(parts) >= 3:
        return (parts[-3], parts[-2], parts[-1])
    if len(parts) == 2:
        return ("", parts[0], parts[1])
    if len(parts) == 1:
        return ("", "", parts[0])
    return ("", "", "")


@dataclass(frozen=True)
class CertifiedTableInfo:
    """Metadata for a single dbt-certified model discovered from manifest.json."""

    model_name: str
    unique_id: str
    database: str
    schema: str
    table: str
    relation_name: str
    description: str
    tier: str
    owner: str
    domain: str
    allowed_roles: tuple[str, ...]
    freshness_sla_hours: Optional[int]
    columns: tuple[dict[str, str], ...]

    @property
    def normalized_key(self) -> tuple[str, str, str]:
        return (_clean_ident(self.database), _clean_ident(self.schema), _clean_ident(self.table))

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "relation_name": self.relation_name,
            "description": self.description,
            "tier": self.tier,
            "owner": self.owner,
            "domain": self.domain,
            "allowed_roles": list(self.allowed_roles),
            "freshness_sla_hours": self.freshness_sla_hours,
            "columns": [dict(c) for c in self.columns],
        }


class CertifiedCatalog:
    """Dynamic certified asset catalog loaded from dbt manifest artifacts."""

    def __init__(
        self,
        tables: dict[str, CertifiedTableInfo],
        time_spine_relations: set[tuple[str, str, str]],
    ) -> None:
        self._tables_by_name = dict(tables)
        self._tables_by_key: dict[tuple[str, str, str], CertifiedTableInfo] = {
            t.normalized_key: t for t in tables.values()
        }
        self._tables_by_schema_table: dict[tuple[str, str], CertifiedTableInfo] = {
            (_clean_ident(t.schema), _clean_ident(t.table)): t for t in tables.values()
        }
        self._time_spine_keys = set(time_spine_relations)
        self._time_spine_schema_table = {(k[1], k[2]) for k in time_spine_relations}
        self._validated_sql_cache: dict[tuple[str, str, str, bool], list[str]] = {}
        self._validation_cache_lock = threading.Lock()

    def _get_cached_validation(
        self,
        sql: str,
        role: str,
        dialect: str,
        allow_time_spine: bool,
    ) -> Optional[list[str]]:
        key = (sql.strip(), (role or "").strip().lower(), dialect.lower(), bool(allow_time_spine))
        with self._validation_cache_lock:
            cached = self._validated_sql_cache.get(key)
            return list(cached) if cached is not None else None

    def _set_cached_validation(
        self,
        sql: str,
        role: str,
        dialect: str,
        allow_time_spine: bool,
        referenced_tables: list[str],
    ) -> None:
        key = (sql.strip(), (role or "").strip().lower(), dialect.lower(), bool(allow_time_spine))
        with self._validation_cache_lock:
            if len(self._validated_sql_cache) > 512:
                self._validated_sql_cache.clear()
            self._validated_sql_cache[key] = list(referenced_tables)

    @classmethod
    def from_dbt_artifacts(
        cls,
        manifest_path: Optional[Path | str] = None,
        semantic_manifest_path: Optional[Path | str] = None,
    ) -> "CertifiedCatalog":
        m_path = Path(manifest_path or DEFAULT_MANIFEST_PATH)
        if not m_path.exists():
            raise FileNotFoundError(
                f"dbt manifest not found at {m_path}. Run `dbt parse` or `dbt build` first."
            )
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        nodes = manifest.get("nodes", {})

        certified_tables: dict[str, CertifiedTableInfo] = {}
        for node in nodes.values():
            if node.get("resource_type") != "model":
                continue
            cfg_meta = node.get("config", {}).get("meta", {}) or {}
            top_meta = node.get("meta", {}) or {}
            meta = {**top_meta, **cfg_meta}
            if meta.get("certified") is not True:
                continue

            model_name = node["name"]
            database = node.get("database") or ""
            schema = node.get("schema") or ""
            table = node.get("alias") or model_name
            relation_name = node.get("relation_name") or f"`{database}.{schema}.{table}`"
            roles = tuple(str(r).strip().lower() for r in (meta.get("allowed_roles") or []))
            cols = tuple(
                {
                    "name": col_name,
                    "data_type": str(col_def.get("data_type") or ""),
                    "description": str(col_def.get("description") or ""),
                }
                for col_name, col_def in (node.get("columns") or {}).items()
            )
            certified_tables[model_name] = CertifiedTableInfo(
                model_name=model_name,
                unique_id=node["unique_id"],
                database=database,
                schema=schema,
                table=table,
                relation_name=relation_name,
                description=str(node.get("description") or ""),
                tier=str(meta.get("tier") or ""),
                owner=str(meta.get("owner") or ""),
                domain=str(meta.get("domain") or ""),
                allowed_roles=roles,
                freshness_sla_hours=meta.get("freshness_sla_hours"),
                columns=cols,
            )

        time_spine_relations: set[tuple[str, str, str]] = set()
        sm_path = Path(semantic_manifest_path or DEFAULT_SEMANTIC_MANIFEST_PATH)
        if sm_path.exists():
            sem_manifest = json.loads(sm_path.read_text(encoding="utf-8"))
            proj_cfg = sem_manifest.get("project_configuration") or {}
            for ts in proj_cfg.get("time_spines") or []:
                loc = ts.get("node_relation") or {}
                db = _clean_ident(loc.get("database"))
                sc = _clean_ident(loc.get("schema_name"))
                alias = _clean_ident(loc.get("alias"))
                if alias:
                    time_spine_relations.add((db, sc, alias))
            for ts in proj_cfg.get("time_spine_table_configurations") or []:
                location = ts.get("location") or ""
                if location:
                    time_spine_relations.add(_normalize_relation_key(location))

        return cls(certified_tables, time_spine_relations)

    def list_certified_assets(self, role: Optional[str] = None) -> list[dict[str, Any]]:
        norm_role = role.strip().lower() if role else None
        assets: list[dict[str, Any]] = []
        for info in sorted(self._tables_by_name.values(), key=lambda x: x.model_name):
            if norm_role and norm_role not in info.allowed_roles:
                continue
            assets.append(info.to_dict())
        return assets

    def resolve_relation(self, model_name: str, role: Optional[str] = None) -> str:
        info = self._tables_by_name.get(model_name)
        if info is None:
            raise UnauthorizedTableError(f"Certified model '{model_name}' not found in dbt manifest.")
        if role:
            norm_role = role.strip().lower()
            if norm_role not in info.allowed_roles:
                raise RoleAccessDeniedError(
                    f"Role '{role}' is not authorized to access certified model '{model_name}'. "
                    f"Allowed roles: {list(info.allowed_roles)}."
                )
        return info.relation_name

    def get_model_info(self, model_name: str) -> Optional[CertifiedTableInfo]:
        return self._tables_by_name.get(model_name)

    def check_table_access(
        self,
        table_ref: str,
        role: str,
        allow_time_spine: bool = False,
    ) -> Optional[CertifiedTableInfo]:
        key = _normalize_relation_key(table_ref)
        db, sc, tbl = key

        if allow_time_spine:
            if key in self._time_spine_keys or (sc, tbl) in self._time_spine_schema_table:
                return None

        info = self._tables_by_key.get(key)
        if info is None and not db and sc:
            info = self._tables_by_schema_table.get((sc, tbl))
        if info is None:
            raise UnauthorizedTableError(
                f"Table '{table_ref}' is not a certified data product in dbt manifest (meta.certified=true)."
            )

        norm_role = role.strip().lower()
        if norm_role not in info.allowed_roles:
            raise RoleAccessDeniedError(
                f"Role '{role}' is denied access to certified table '{info.model_name}' ({table_ref}). "
                f"Allowed roles: {list(info.allowed_roles)}."
            )
        return info


def _extract_table_ref(table_node: exp.Table) -> str:
    parts = [p for p in (table_node.catalog, table_node.db, table_node.name) if p]
    return ".".join(parts)


def validate_sql_query(
    sql: str,
    role: str,
    catalog: CertifiedCatalog,
    dialect: str = "bigquery",
    allow_time_spine: bool = False,
) -> list[str]:
    """Validate SQL via SQLGlot AST: read-only, single-statement, certified & RBAC-authorized."""
    if not sql or not sql.strip():
        raise ReadOnlyViolationError("SQL query is empty.")

    cached_refs = catalog._get_cached_validation(sql, role, dialect, allow_time_spine)
    if cached_refs is not None:
        return cached_refs

    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except Exception as exc:
        raise ReadOnlyViolationError(f"Failed to parse SQL with SQLGlot ({dialect}): {exc}") from exc

    if len(statements) != 1:
        raise ReadOnlyViolationError(
            f"Only a single read-only SQL statement is allowed; received {len(statements)}."
        )

    stmt = statements[0]
    if not isinstance(stmt, _READ_ONLY_ROOT_TYPES):
        raise ReadOnlyViolationError(
            f"Non-read-only SQL root statement '{type(stmt).__name__}' is forbidden."
        )

    for forbidden_cls in _FORBIDDEN_AST_TYPES:
        found = stmt.find(forbidden_cls)
        if found is not None:
            raise ReadOnlyViolationError(
                f"Forbidden SQL operation '{type(found).__name__}' detected inside query."
            )

    # Collect CTE aliases so they are not treated as physical tables.
    cte_names: set[str] = {
        _clean_ident(cte.alias_or_name)
        for cte in stmt.find_all(exp.CTE)
        if cte.alias_or_name
    }

    referenced_tables: list[str] = []
    seen_refs: set[str] = set()
    for tbl_node in stmt.find_all(exp.Table):
        if not tbl_node.name:
            continue
        # Table functions like UNNEST(...) may appear without catalog/db; skip bare CTE refs.
        if not tbl_node.catalog and not tbl_node.db and _clean_ident(tbl_node.name) in cte_names:
            continue
        ref = _extract_table_ref(tbl_node)
        if not ref or ref.lower() in seen_refs:
            continue
        catalog.check_table_access(ref, role=role, allow_time_spine=allow_time_spine)
        seen_refs.add(ref.lower())
        referenced_tables.append(ref)

    catalog._set_cached_validation(sql, role, dialect, allow_time_spine, referenced_tables)
    return referenced_tables


def dry_run_bigquery(
    client: bigquery.Client,
    sql: str,
    max_bytes: int = MAX_BYTES_BILLED_CAP,
) -> int:
    """Execute BigQuery dry_run and reject queries estimating >= max_bytes."""
    job_config = bigquery.QueryJobConfig(
        dry_run=True,
        use_query_cache=False,
        maximum_bytes_billed=max_bytes,
    )
    query_job = client.query(sql, job_config=job_config)
    estimated_bytes = int(query_job.total_bytes_processed or 0)
    if estimated_bytes >= max_bytes:
        raise QueryCostLimitExceededError(
            f"BigQuery dry_run estimated {estimated_bytes:,} bytes, "
            f"which meets/exceeds the {max_bytes:,}-byte (500 MB) hard cap."
        )
    return estimated_bytes


@dataclass
class SafeQueryResult:
    rows: list[dict[str, Any]]
    columns: list[str]
    sql: str
    referenced_tables: list[str]
    bytes_processed_estimate: int
    bytes_billed: int
    cache_hit: bool
    cloud_executed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": len(self.rows),
            "sql": self.sql,
            "referenced_tables": self.referenced_tables,
            "bytes_processed_estimate": self.bytes_processed_estimate,
            "bytes_billed": self.bytes_billed,
            "cache_hit": self.cache_hit,
            "cloud_executed": self.cloud_executed,
        }


@dataclass
class BigQueryExecutionStats:
    bq_queries_executed: int = 0
    bq_bytes_billed: int = 0
    cache_hits: int = 0
    cache_misses: int = 0

    def to_dict(self) -> dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        return {
            "bq_queries_executed": self.bq_queries_executed,
            "bq_bytes_billed": self.bq_bytes_billed,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": round((self.cache_hits / total) if total else 0.0, 6),
        }


class SafeBigQueryExecutor:
    """Guarded, cached BigQuery query runner enforcing AST, RBAC, and 500MB dry_run cap."""

    def __init__(
        self,
        catalog: Optional[CertifiedCatalog] = None,
        cache: Optional[PostgresExecutionCache] = None,
        bq_client: Optional[bigquery.Client] = None,
        max_bytes: int = MAX_BYTES_BILLED_CAP,
    ) -> None:
        self.catalog = catalog or CertifiedCatalog.from_dbt_artifacts()
        self.cache = cache or PostgresExecutionCache()
        self.max_bytes = max_bytes
        self._project_id = os.getenv("BQ_PROJECT_ID")
        self._location = os.getenv("BQ_LOCATION", "US")
        self._bq_client = bq_client
        self._lock = threading.Lock()
        self._stats = BigQueryExecutionStats()

    @property
    def bq_client(self) -> bigquery.Client:
        if self._bq_client is None:
            self._bq_client = bigquery.Client(project=self._project_id, location=self._location)
        return self._bq_client

    def execute_sql(
        self,
        sql: str,
        role: str = "analyst",
        allow_time_spine: bool = False,
        cache_namespace: str = "bigquery_sql",
        max_rows: Optional[int] = None,
    ) -> SafeQueryResult:
        referenced = validate_sql_query(
            sql=sql,
            role=role,
            catalog=self.catalog,
            dialect="bigquery",
            allow_time_spine=allow_time_spine,
        )

        cache_key = PostgresExecutionCache.compute_key(
            cache_namespace,
            {"sql": sql.strip(), "role": role.strip().lower(), "max_rows": max_rows},
        )
        cached = self.cache.get(cache_namespace, cache_key)
        if cached is not None:
            with self._lock:
                self._stats.cache_hits += 1
            return SafeQueryResult(
                rows=cached["rows"],
                columns=cached["columns"],
                sql=sql,
                referenced_tables=cached.get("referenced_tables", referenced),
                bytes_processed_estimate=int(cached.get("bytes_processed_estimate", 0)),
                bytes_billed=0,
                cache_hit=True,
                cloud_executed=False,
            )

        with self._lock:
            self._stats.cache_misses += 1

        estimated_bytes = dry_run_bigquery(self.bq_client, sql, max_bytes=self.max_bytes)

        job_config = bigquery.QueryJobConfig(
            maximum_bytes_billed=self.max_bytes,
            use_query_cache=True,
        )
        query_job = self.bq_client.query(sql, job_config=job_config)
        row_iter = query_job.result(max_results=max_rows) if max_rows else query_job.result()
        columns = [field.name for field in row_iter.schema]
        rows = [{k: _json_safe(v) for k, v in dict(row).items()} for row in row_iter]
        actual_bytes_billed = int(query_job.total_bytes_billed or query_job.total_bytes_processed or 0)

        with self._lock:
            self._stats.bq_queries_executed += 1
            self._stats.bq_bytes_billed += actual_bytes_billed

        self.cache.set(
            namespace=cache_namespace,
            cache_key=cache_key,
            model_or_target=f"bigquery:{self._project_id}",
            response_json={
                "columns": columns,
                "rows": rows,
                "referenced_tables": referenced,
                "bytes_processed_estimate": estimated_bytes,
                "original_bytes_billed": actual_bytes_billed,
            },
            bytes_billed=actual_bytes_billed,
        )

        return SafeQueryResult(
            rows=rows,
            columns=columns,
            sql=sql,
            referenced_tables=referenced,
            bytes_processed_estimate=estimated_bytes,
            bytes_billed=actual_bytes_billed,
            cache_hit=False,
            cloud_executed=True,
        )

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return self._stats.to_dict()

    def reset_stats(self) -> None:
        with self._lock:
            self._stats = BigQueryExecutionStats()


def _json_safe(value: Any) -> Any:
    from decimal import Decimal

    if isinstance(value, Decimal):
        return float(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value
