"""DuckDB Spill Sandbox & Restricted Python Subprocess Runner (EDD v2.1 - M4).

Features:
- Automatically spills query results exceeding 20 rows into deterministic
  DuckDB + Parquet files under `data/sandbox/`, returning only Top-10 preview
  rows, per-column statistical summaries, and a compact `table_ref`.
- Runs analytical Python code in an isolated headless subprocess with:
  - Strict AST static allowlist validation (imports, calls, dunder escapes).
  - Read-only DuckDB connection + pre-loaded pandas `df`.
  - Sanitized environment (cloud/DB secrets stripped, `MPLBACKEND=Agg`).
  - Safe PNG chart export under `data/sandbox/charts/`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import duckdb
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SANDBOX_DIR = ROOT_DIR / "data" / "sandbox"
SPILL_ROW_THRESHOLD = 20
PREVIEW_ROW_LIMIT = 10
TABLE_REF_RE = re.compile(r"^sbx_[a-f0-9]{12}$")
_RESULT_MARKER = "__M4_SANDBOX_JSON__:"

_ALLOWED_IMPORTS = frozenset(
    {
        "duckdb",
        "pandas",
        "numpy",
        "math",
        "statistics",
        "json",
        "datetime",
        "collections",
        "itertools",
        "matplotlib",
        "matplotlib.pyplot",
        "scipy",
        "scipy.stats",
    }
)

_FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "http",
        "urllib",
        "requests",
        "httpx",
        "pathlib",
        "ctypes",
        "importlib",
        "builtins",
        "pickle",
        "threading",
        "multiprocessing",
        "signal",
        "tempfile",
        "glob",
        "io",
    }
)

_FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "input",
        "breakpoint",
    }
)

_FORBIDDEN_ATTRS = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__base__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__class__",
        "__code__",
        "__dict__",
        "__getattribute__",
    }
)

_STRIP_ENV_PREFIXES = ("GEMINI_", "LANGFUSE_", "GOOGLE_", "POSTGRES_", "MINIO_", "REDIS_", "CLICKHOUSE_", "NEO4J_")


class SandboxSecurityError(ValueError):
    """Raised when sandbox `table_ref` or Python code violates security policy."""


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))


def _safe_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and (val != val)):
        return None
    try:
        return round(float(val), 6)
    except Exception:
        return None


def validate_sandbox_code(code: str) -> None:
    """Validate user Python code via AST before launching isolated subprocess."""
    if not code or not code.strip():
        raise SandboxSecurityError("Sandbox Python code is empty.")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxSecurityError(f"Syntax error in sandbox code: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                top = mod.split(".")[0]
                if top in _FORBIDDEN_IMPORTS or (mod not in _ALLOWED_IMPORTS and top not in _ALLOWED_IMPORTS):
                    raise SandboxSecurityError(f"Forbidden import '{mod}' in sandbox code.")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            if not mod or top in _FORBIDDEN_IMPORTS or (mod not in _ALLOWED_IMPORTS and top not in _ALLOWED_IMPORTS):
                raise SandboxSecurityError(f"Forbidden from-import '{mod}' in sandbox code.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                raise SandboxSecurityError(f"Forbidden call '{node.func.id}()' in sandbox code.")
            if isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_CALLS:
                raise SandboxSecurityError(f"Forbidden method call '{node.func.attr}()' in sandbox code.")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS:
                raise SandboxSecurityError(f"Forbidden dunder attribute '{node.attr}' in sandbox code.")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_ATTRS:
                raise SandboxSecurityError(f"Forbidden identifier '{node.id}' in sandbox code.")


@dataclass
class SpillResult:
    spilled: bool
    table_ref: Optional[str]
    total_row_count: int
    columns: list[str]
    preview_rows: list[dict[str, Any]]
    column_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    parquet_path: Optional[str] = None
    duckdb_path: Optional[str] = None
    placeholder: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "spilled": self.spilled,
            "table_ref": self.table_ref,
            "total_row_count": self.total_row_count,
            "columns": self.columns,
            "preview_rows": self.preview_rows,
            "column_stats": self.column_stats,
            "parquet_path": self.parquet_path,
            "placeholder": self.placeholder,
        }


@dataclass
class SandboxRunResult:
    table_ref: str
    stdout: str
    result: Any
    charts: list[str]
    error: Optional[str]
    returncode: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_ref": self.table_ref,
            "stdout": self.stdout,
            "result": self.result,
            "charts": self.charts,
            "error": self.error,
            "returncode": self.returncode,
        }


_SUBPROCESS_RUNNER = r"""
import builtins
import collections
import datetime
import io
import itertools
import json
import math
import os
import re
import statistics
import sys
import traceback
from contextlib import redirect_stdout

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

payload = json.loads(sys.stdin.read())
db_path = payload["db_path"]
charts_dir = payload["charts_dir"]
table_ref = payload["table_ref"]
user_code = payload["code"]
allowed_imports = set(payload["allowed_imports"])

real_import = builtins.__import__
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    top = name.split(".")[0]
    if name not in allowed_imports and top not in allowed_imports:
        raise ImportError(f"Import '{name}' is not allowed in sandbox.")
    return real_import(name, globals, locals, fromlist, level)

safe_builtin_names = [
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float",
    "frozenset", "int", "isinstance", "issubclass", "len", "list", "map",
    "max", "min", "pow", "print", "range", "reversed", "round", "set",
    "slice", "sorted", "str", "sum", "tuple", "type", "zip",
    "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError",
    "RuntimeError", "Exception",
]
safe_builtins = {k: getattr(builtins, k) for k in safe_builtin_names if hasattr(builtins, k)}
safe_builtins["__import__"] = _safe_import

saved_charts = []
def save_chart(name=None):
    os.makedirs(charts_dir, exist_ok=True)
    idx = len(saved_charts) + 1
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name or f"chart_{idx}")).strip("_") or f"chart_{idx}"
    out_path = os.path.join(charts_dir, f"{table_ref}_{slug}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close("all")
    saved_charts.append(out_path)
    return out_path

def _json_safe(obj):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
            return None
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (v != v or v in (float("inf"), float("-inf"))) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.DataFrame):
        return obj.head(20).to_dict(orient="records")
    if isinstance(obj, pd.Series):
        return {str(k): _json_safe(v) for k, v in obj.head(20).to_dict().items()}
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return str(obj)

con = duckdb.connect(db_path, read_only=True)
df = con.execute("SELECT * FROM dataset").fetchdf()

env = {
    "__builtins__": safe_builtins,
    "con": con,
    "df": df,
    "pd": pd,
    "np": np,
    "duckdb": duckdb,
    "math": math,
    "statistics": statistics,
    "json": json,
    "datetime": datetime,
    "collections": collections,
    "itertools": itertools,
    "plt": plt,
    "save_chart": save_chart,
    "result": None,
}

buf = io.StringIO()
err_msg = None
try:
    with redirect_stdout(buf):
        exec(compile(user_code, "<sandbox>", "exec"), env, env)
except Exception as exc:
    err_msg = f"{type(exc).__name__}: {exc}"
finally:
    con.close()

envelope = {
    "stdout": buf.getvalue()[:8000],
    "result": _json_safe(env.get("result")),
    "charts": saved_charts,
    "error": err_msg,
}
sys.stdout.write("__M4_SANDBOX_JSON__:" + json.dumps(envelope, ensure_ascii=False) + "\n")
"""


class DuckDBSandbox:
    """Manages deterministic DuckDB/Parquet spills and isolated Python execution."""

    def __init__(self, sandbox_dir: Optional[Path | str] = None) -> None:
        self.sandbox_dir = Path(sandbox_dir or DEFAULT_SANDBOX_DIR).resolve()
        self.charts_dir = self.sandbox_dir / "charts"
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.charts_dir.mkdir(parents=True, exist_ok=True)

    def _compute_table_ref(self, columns: list[str], rows: list[dict[str, Any]], sql: str) -> str:
        sig = {
            "columns": columns,
            "row_count": len(rows),
            "first_rows": rows[:3],
            "last_rows": rows[-3:] if len(rows) > 3 else [],
            "sql": sql.strip(),
        }
        digest = hashlib.sha256(_canonical_json(sig).encode("utf-8")).hexdigest()[:12]
        return f"sbx_{digest}"

    def _compute_column_stats(self, con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> dict[str, dict[str, Any]]:
        stats: dict[str, dict[str, Any]] = {}
        for col in df.columns:
            escaped = col.replace('"', '""')
            series = df[col]
            meta = con.execute(
                f'SELECT COUNT("{escaped}"), COUNT(*) - COUNT("{escaped}"), COUNT(DISTINCT "{escaped}") FROM dataset'
            ).fetchone()
            entry: dict[str, Any] = {
                "dtype": str(series.dtype),
                "non_null_count": int(meta[0]),
                "null_count": int(meta[1]),
                "distinct_count": int(meta[2]),
            }
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                nums = con.execute(
                    f"""
                    SELECT
                        MIN("{escaped}"),
                        MAX("{escaped}"),
                        AVG("{escaped}"),
                        STDDEV_SAMP("{escaped}"),
                        MEDIAN("{escaped}")
                    FROM dataset
                    """
                ).fetchone()
                entry.update(
                    {
                        "min": _safe_float(nums[0]),
                        "max": _safe_float(nums[1]),
                        "mean": _safe_float(nums[2]),
                        "std": _safe_float(nums[3]),
                        "median": _safe_float(nums[4]),
                    }
                )
            else:
                tops = con.execute(
                    f"""
                    SELECT CAST("{escaped}" AS VARCHAR) AS val, COUNT(*) AS cnt
                    FROM dataset
                    WHERE "{escaped}" IS NOT NULL
                    GROUP BY 1
                    ORDER BY cnt DESC, val ASC
                    LIMIT 3
                    """
                ).fetchall()
                entry["top_values"] = [{"value": r[0], "count": int(r[1])} for r in tops]
            stats[col] = entry
        return stats

    def spill_if_large(
        self,
        rows: list[dict[str, Any]],
        columns: list[str],
        sql: str = "",
        threshold: int = SPILL_ROW_THRESHOLD,
        preview_rows: int = PREVIEW_ROW_LIMIT,
        force_spill: bool = False,
    ) -> SpillResult:
        """Spill results with > threshold rows (or force_spill=True) into DuckDB + Parquet."""
        if not force_spill and len(rows) <= threshold:
            return SpillResult(
                spilled=False,
                table_ref=None,
                total_row_count=len(rows),
                columns=list(columns),
                preview_rows=list(rows),
            )

        table_ref = self._compute_table_ref(columns, rows, sql)
        parquet_path = self.sandbox_dir / f"{table_ref}.parquet"
        duckdb_path = self.sandbox_dir / f"{table_ref}.duckdb"

        df = pd.DataFrame(rows, columns=columns if columns else None)
        df.to_parquet(parquet_path, index=False)

        if duckdb_path.exists():
            duckdb_path.unlink()
        con = duckdb.connect(str(duckdb_path))
        try:
            pq_sql_path = str(parquet_path).replace("\\", "/").replace("'", "''")
            con.execute(f"CREATE OR REPLACE TABLE dataset AS SELECT * FROM read_parquet('{pq_sql_path}')")
            col_stats = self._compute_column_stats(con, df)
        finally:
            con.close()

        preview = rows[:preview_rows]
        placeholder = (
            f"[SandboxTable ref={table_ref} | rows={len(rows)} | "
            f"cols={len(df.columns)} | preview={len(preview)}]"
        )
        return SpillResult(
            spilled=True,
            table_ref=table_ref,
            total_row_count=len(rows),
            columns=[str(c) for c in df.columns],
            preview_rows=preview,
            column_stats=col_stats,
            parquet_path=str(parquet_path),
            duckdb_path=str(duckdb_path),
            placeholder=placeholder,
        )

    def _validate_table_ref(self, table_ref: str) -> Path:
        if not table_ref or not TABLE_REF_RE.match(table_ref):
            raise SandboxSecurityError(f"Invalid sandbox table_ref '{table_ref}'.")
        db_path = (self.sandbox_dir / f"{table_ref}.duckdb").resolve()
        if db_path.parent != self.sandbox_dir or not db_path.exists():
            raise FileNotFoundError(f"Sandbox table '{table_ref}' not found.")
        return db_path

    def _sanitized_env(self) -> dict[str, str]:
        env: dict[str, str] = {}
        for key, val in os.environ.items():
            upper = key.upper()
            if any(upper.startswith(p) for p in _STRIP_ENV_PREFIXES):
                continue
            env[key] = val
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUTF8"] = "1"
        return env

    def run_python_sandbox(
        self,
        table_ref: str,
        code: str,
        timeout_seconds: int = 15,
    ) -> SandboxRunResult:
        """Execute AST-validated Python analysis code against a spilled DuckDB table."""
        db_path = self._validate_table_ref(table_ref)
        validate_sandbox_code(code)

        req_payload = json.dumps(
            {
                "db_path": str(db_path),
                "charts_dir": str(self.charts_dir),
                "table_ref": table_ref,
                "code": code,
                "allowed_imports": sorted(_ALLOWED_IMPORTS),
            },
            ensure_ascii=False,
        )
        proc = subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_RUNNER],
            input=req_payload,
            env=self._sanitized_env(),
            cwd=str(self.sandbox_dir),
            timeout=timeout_seconds,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        envelope: Optional[dict[str, Any]] = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(_RESULT_MARKER):
                envelope = json.loads(line[len(_RESULT_MARKER) :])
                break

        if envelope is None:
            return SandboxRunResult(
                table_ref=table_ref,
                stdout=proc.stdout[:4000],
                result=None,
                charts=[],
                error=(proc.stderr or "Sandbox subprocess exited without structured output.")[:2000],
                returncode=proc.returncode,
            )

        return SandboxRunResult(
            table_ref=table_ref,
            stdout=str(envelope.get("stdout", "")),
            result=envelope.get("result"),
            charts=[str(p) for p in (envelope.get("charts") or [])],
            error=envelope.get("error"),
            returncode=proc.returncode,
        )
