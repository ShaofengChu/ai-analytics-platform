"""3-Way Metric Definition & Governance Linter (EDD v2.1 - M5).

Cross-checks metric definitions and table governance across:
1. `dbt/target/manifest.json` (canonical source of truth for certified marts & metrics)
2. Power BI PBIP / TMDL DAX measures (`powerbi/**/*.tmdl`)
3. Multi-format JA/EN business documents (`docs/raw_assets/`) parsed via IBM Docling
   (`rag_pipeline/docling_parser.py`).

CLI exits 0 when `error_count == 0` and 1 when any `ERROR` conflict is found.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rag_pipeline.docling_parser import SUPPORTED_EXTENSIONS, parse_and_chunk

DEFAULT_MANIFEST_PATH = ROOT_DIR / "dbt" / "target" / "manifest.json"
DEFAULT_DOCS_DIR = ROOT_DIR / "docs" / "raw_assets"
DEFAULT_TMDL_DIR = ROOT_DIR / "powerbi"

# Bilingual JA/EN aliases mapping natural labels -> canonical MetricFlow metric name
METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "return_rate": ("return_rate", "return rate", "返品率"),
    "cancellation_rate": ("cancellation_rate", "cancellation rate", "cancel rate", "キャンセル率"),
    "average_order_value": (
        "average_order_value",
        "average order value",
        "aov",
        "平均注文単価",
        "平均客単価",
    ),
    "gmv": ("gmv", "gross merchandise value", "総取引額"),
    "net_revenue": ("net_revenue", "net revenue", "純売上"),
    "gross_margin": ("gross_margin", "gross margin", "粗利額", "粗利"),
    "order_count": ("order_count", "order count", "注文件数", "注文数"),
    "return_amount": ("return_amount", "return amount", "返品金額"),
}

_ALIAS_TO_METRIC: dict[str, str] = {}
for _m, _aliases in METRIC_ALIASES.items():
    for _a in _aliases:
        _ALIAS_TO_METRIC[_a.lower()] = _m

# Canonical concept synonyms for ratio numerator/denominator & simple column checks
_CONCEPT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "returned_item_count": ("returned_item_count", "returned_items_metric", "returned item", "is_returned", "返品明細数", "返品明細", "返品件数"),
    "non_cancelled_item_count": (
        "non_cancelled_item_count",
        "non_cancelled_items_metric",
        "non-cancelled",
        "non_cancelled",
        "not is_cancelled",
        "is_cancelled] = false",
        "is_cancelled = false",
        "非キャンセル明細数",
        "非キャンセル明細",
        "キャンセル除外明細",
    ),
    "cancelled_item_count": ("cancelled_item_count", "cancelled_items_metric", "cancelled item", "is_cancelled", "キャンセル明細数", "キャンセル明細"),
    "total_item_count": (
        "total_item_count",
        "total_items_metric",
        "item_count",
        "countrows",
        "total item",
        "all item",
        "全明細数",
        "全明細",
        "全注文明細",
    ),
    "gmv": ("gmv", "gmv_usd", "gross_revenue", "総取引額"),
    "net_revenue": ("net_revenue", "net_revenue_usd", "純売上"),
    "gross_margin": ("gross_margin", "gross_margin_usd", "net_revenue - cogs", "粗利"),
    "return_amount": ("return_amount", "return_amount_usd", "返品金額"),
    "order_count": ("order_count", "distinct_order_count", "distinctcount", "order_id", "注文件数", "ユニーク注文"),
}

_FORMULA_HINT_RE = re.compile(
    r"(?:/|divide\s*\(|sum\s*\(|count\s*\(|distinctcount\s*\(|countrows\s*\(|countif\s*\(|safe_divide\s*\(|-)",
    re.IGNORECASE,
)
_THRESHOLD_ONLY_RE = re.compile(r"(?:>=|<=|>|<|超過|未満|以上|以下|above|below|exceed)", re.IGNORECASE)
_TMDL_TABLE_RE = re.compile(r"^\s*table\s+(?:'([^']+)'|([A-Za-z_][A-Za-z0-9_]*))")
_TMDL_MEASURE_RE = re.compile(r"^\s*measure\s+(?:'([^']+)'|([A-Za-z_][A-Za-z0-9_]*))\s*=\s*(.*)$")


@dataclass(frozen=True)
class CanonicalMetricSpec:
    name: str
    metric_type: str  # "simple" | "ratio"
    description: str
    numerator: Optional[str] = None
    denominator: Optional[str] = None
    measure_name: Optional[str] = None
    measure_agg: Optional[str] = None
    measure_expr: Optional[str] = None

    def expected_summary(self) -> str:
        if self.metric_type == "ratio":
            return f"{self.numerator} / {self.denominator}"
        return f"{str(self.measure_agg or '').upper()}({self.measure_expr or self.measure_name})"


@dataclass(frozen=True)
class LintConflict:
    rule_id: str
    severity: str  # "ERROR" | "WARNING"
    metric_name: str
    source_type: str  # "tmdl" | "doc"
    source_path: str
    location: str
    found_expression: str
    expected_expression: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "metric_name": self.metric_name,
            "source_type": self.source_type,
            "source_path": self.source_path,
            "location": self.location,
            "found_expression": self.found_expression,
            "expected_expression": self.expected_expression,
            "message": self.message,
        }


@dataclass
class LintReport:
    manifest_path: str
    docs_checked: int
    tmdl_files_checked: int
    metrics_checked: int
    conflicts: list[LintConflict] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for c in self.conflicts if c.severity == "ERROR")

    @property
    def warning_count(self) -> int:
        return sum(1 for c in self.conflicts if c.severity == "WARNING")

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_path": self.manifest_path,
            "docs_checked": self.docs_checked,
            "tmdl_files_checked": self.tmdl_files_checked,
            "metrics_checked": self.metrics_checked,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "passed": self.passed,
            "conflicts": [c.to_dict() for c in self.conflicts],
        }


def _canonical_concept_from_metric_or_measure(name: str, measure_lookup: dict[str, dict[str, Any]]) -> str:
    low = (name or "").strip().lower()
    if low in ("returned_items_metric", "returned_item_count"):
        return "returned_item_count"
    if low in ("non_cancelled_items_metric", "non_cancelled_item_count"):
        return "non_cancelled_item_count"
    if low in ("cancelled_items_metric", "cancelled_item_count"):
        return "cancelled_item_count"
    if low in ("total_items_metric", "total_item_count"):
        return "total_item_count"
    if low in ("gmv", "total_gmv"):
        return "gmv"
    if low in ("order_count", "distinct_order_count"):
        return "order_count"
    if low in measure_lookup:
        return low
    return low


def load_dbt_metric_specs(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> tuple[dict[str, CanonicalMetricSpec], set[str], set[str]]:
    """Load canonical core metrics, certified marts, and uncertified staging models from dbt manifest."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

    measure_lookup: dict[str, dict[str, Any]] = {}
    for sm in (manifest.get("semantic_models") or {}).values():
        for m in sm.get("measures") or []:
            measure_lookup[str(m["name"]).lower()] = dict(m)

    specs: dict[str, CanonicalMetricSpec] = {}
    for raw_metric in (manifest.get("metrics") or {}).values():
        meta = {**(raw_metric.get("meta") or {}), **((raw_metric.get("config") or {}).get("meta") or {})}
        if meta.get("metric_tier") == "component":
            continue
        name = str(raw_metric["name"]).lower()
        m_type = str(raw_metric.get("type") or "").lower()
        tp = raw_metric.get("type_params") or {}
        if m_type == "ratio":
            num_raw = (tp.get("numerator") or {}).get("name") or ""
            den_raw = (tp.get("denominator") or {}).get("name") or ""
            specs[name] = CanonicalMetricSpec(
                name=name,
                metric_type="ratio",
                description=str(raw_metric.get("description") or ""),
                numerator=_canonical_concept_from_metric_or_measure(num_raw, measure_lookup),
                denominator=_canonical_concept_from_metric_or_measure(den_raw, measure_lookup),
            )
        else:
            m_ref = (tp.get("measure") or {}).get("name") or ""
            m_def = measure_lookup.get(str(m_ref).lower(), {})
            specs[name] = CanonicalMetricSpec(
                name=name,
                metric_type="simple",
                description=str(raw_metric.get("description") or ""),
                measure_name=str(m_ref).lower() or None,
                measure_agg=str(m_def.get("agg") or "").lower() or None,
                measure_expr=str(m_def.get("expr") or "").lower() or None,
            )

    certified_models: set[str] = set()
    staging_models: set[str] = set()
    for node in (manifest.get("nodes") or {}).values():
        if node.get("resource_type") != "model":
            continue
        m_name = str(node.get("name") or "").lower()
        meta = {**(node.get("meta") or {}), **((node.get("config") or {}).get("meta") or {})}
        if meta.get("certified") is True:
            certified_models.add(m_name)
        elif "staging" in (node.get("fqn") or []) or m_name.startswith("stg_"):
            staging_models.add(m_name)

    return specs, certified_models, staging_models


def _resolve_metric_name(raw_label: str) -> Optional[str]:
    clean = re.sub(r"[`*_（）()\[\]]+", " ", (raw_label or "")).strip().lower()
    clean = re.sub(r"\s+", " ", clean)
    if clean in _ALIAS_TO_METRIC:
        return _ALIAS_TO_METRIC[clean]
    for alias, metric in sorted(_ALIAS_TO_METRIC.items(), key=lambda kv: -len(kv[0])):
        if alias in clean:
            return metric
    return None


def _matches_concept(expr: str, concept: str) -> bool:
    low = (expr or "").lower().replace("`", "").strip()
    if not low:
        return False
    # Guard against confusing `non_cancelled` with `cancelled`
    if concept == "cancelled_item_count" and "non_cancelled" in low or (
        concept == "cancelled_item_count" and "non-cancelled" in low
    ):
        return False
    for syn in _CONCEPT_SYNONYMS.get(concept, (concept,)):
        if syn in low:
            return True
    return False


def _split_ratio_expression(expr: str) -> Optional[tuple[str, str]]:
    """Extract (numerator, denominator) from `DIVIDE(a, b[, alt])`, `SAFE_DIVIDE(a, b)`, or `a / b`."""
    s = expr.strip().strip("`")
    m_div = re.search(r"(?:SAFE_)?DIVIDE\s*\((.+)\)", s, flags=re.IGNORECASE | re.DOTALL)
    if m_div:
        inner = m_div.group(1)
        depth = 0
        args: list[str] = []
        buf: list[str] = []
        for ch in inner:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                args.append("".join(buf).strip())
                buf = []
                continue
            buf.append(ch)
        if buf:
            args.append("".join(buf).strip())
        if len(args) >= 2:
            return args[0], args[1]

    if "/" in s:
        parts = s.split("/", 1)
        if parts[0].strip() and parts[1].strip():
            return parts[0].strip(), parts[1].strip()
    return None


def _check_formula_against_spec(
    spec: CanonicalMetricSpec,
    formula_expr: str,
    source_type: str,
    source_path: str,
    location: str,
) -> list[LintConflict]:
    conflicts: list[LintConflict] = []
    expr = formula_expr.strip().strip("`")
    low = expr.lower()

    if spec.metric_type == "ratio" and spec.numerator and spec.denominator:
        pair = _split_ratio_expression(expr)
        if pair is None:
            return conflicts
        num_expr, den_expr = pair
        num_ok = _matches_concept(num_expr, spec.numerator)
        den_ok = _matches_concept(den_expr, spec.denominator)

        # Special strict check for return_rate denominator: must NOT be total_item_count / order_count / COUNTROWS
        if spec.name == "return_rate":
            if (
                "total_item_count" in den_expr.lower()
                or "total_items" in den_expr.lower()
                or "order_count" in den_expr.lower()
                or ("countrows" in den_expr.lower() and "non_cancelled" not in den_expr.lower() and "is_cancelled" not in den_expr.lower())
                or "全明細" in den_expr
                or "全注文" in den_expr
            ):
                den_ok = False
        elif spec.name == "cancellation_rate":
            if "non_cancelled" in den_expr.lower() or "non-cancelled" in den_expr.lower() or "非キャンセル" in den_expr:
                den_ok = False
        elif spec.name == "average_order_value":
            if "net_revenue" in num_expr.lower() and "gmv" not in num_expr.lower() and "gross_revenue" not in num_expr.lower():
                num_ok = False

        if not num_ok or not den_ok:
            conflicts.append(
                LintConflict(
                    rule_id="METRIC_RATIO_MISMATCH",
                    severity="ERROR",
                    metric_name=spec.name,
                    source_type=source_type,
                    source_path=source_path,
                    location=location,
                    found_expression=expr,
                    expected_expression=spec.expected_summary(),
                    message=(
                        f"Ratio formula mismatch for '{spec.name}' in {source_path} ({location}): "
                        f"found '{expr}', expected '{spec.expected_summary()}'."
                    ),
                )
            )
        return conflicts

    # Simple metrics
    if spec.name == "order_count":
        if re.search(r"\bcount\s*\(", low) and not re.search(r"\bdistinct\b|\bdistinctcount\b", low):
            conflicts.append(
                LintConflict(
                    rule_id="METRIC_AGG_MISMATCH",
                    severity="ERROR",
                    metric_name=spec.name,
                    source_type=source_type,
                    source_path=source_path,
                    location=location,
                    found_expression=expr,
                    expected_expression=spec.expected_summary(),
                    message=f"'{spec.name}' must use DISTINCTCOUNT / COUNT(DISTINCT order_id), found '{expr}'.",
                )
            )
    elif spec.name == "gmv":
        if "net_revenue" in low and "gross_revenue" not in low and "gmv_usd" not in low:
            conflicts.append(
                LintConflict(
                    rule_id="METRIC_EXPR_MISMATCH",
                    severity="ERROR",
                    metric_name=spec.name,
                    source_type=source_type,
                    source_path=source_path,
                    location=location,
                    found_expression=expr,
                    expected_expression=spec.expected_summary(),
                    message=f"'{spec.name}' must aggregate gross_revenue/gmv_usd, found '{expr}'.",
                )
            )
    elif spec.name == "net_revenue":
        if "gross_revenue" in low and "net_revenue" not in low:
            conflicts.append(
                LintConflict(
                    rule_id="METRIC_EXPR_MISMATCH",
                    severity="ERROR",
                    metric_name=spec.name,
                    source_type=source_type,
                    source_path=source_path,
                    location=location,
                    found_expression=expr,
                    expected_expression=spec.expected_summary(),
                    message=f"'{spec.name}' must aggregate net_revenue, found '{expr}'.",
                )
            )
    elif spec.name == "gross_margin":
        if ("gmv" in low or "gross_revenue" in low) and "cogs" in low and "net_revenue" not in low:
            conflicts.append(
                LintConflict(
                    rule_id="METRIC_EXPR_MISMATCH",
                    severity="ERROR",
                    metric_name=spec.name,
                    source_type=source_type,
                    source_path=source_path,
                    location=location,
                    found_expression=expr,
                    expected_expression=spec.expected_summary(),
                    message=f"'{spec.name}' must be based on net_revenue - cogs (not gmv - cogs), found '{expr}'.",
                )
            )

    return conflicts


# ==============================================================================
# Power BI TMDL Parser & Checker
# ==============================================================================
@dataclass
class TmdlMeasure:
    table_name: str
    measure_name: str
    expression: str
    line_number: int


def parse_tmdl_file(tmdl_path: Path) -> tuple[list[str], list[TmdlMeasure]]:
    lines = tmdl_path.read_text(encoding="utf-8").splitlines()
    tables: list[str] = []
    measures: list[TmdlMeasure] = []
    current_table = ""

    i = 0
    while i < len(lines):
        line = lines[i]
        tm = _TMDL_TABLE_RE.match(line)
        if tm:
            current_table = (tm.group(1) or tm.group(2) or "").strip()
            tables.append(current_table)
            i += 1
            continue

        mm = _TMDL_MEASURE_RE.match(line)
        if mm:
            m_name = (mm.group(1) or mm.group(2) or "").strip()
            first_expr = (mm.group(3) or "").strip()
            expr_parts = [first_expr] if first_expr else []
            start_line = i + 1
            base_indent = len(line) - len(line.lstrip())
            j = i + 1
            while j < len(lines):
                nxt = lines[j]
                stripped = nxt.strip()
                if not stripped:
                    break
                nxt_indent = len(nxt) - len(nxt.lstrip())
                if nxt_indent <= base_indent:
                    break
                if re.match(r"^(formatString|description|displayFolder|isHidden|annotation|lineageTag)\b", stripped):
                    break
                expr_parts.append(stripped)
                j += 1
            measures.append(
                TmdlMeasure(
                    table_name=current_table,
                    measure_name=m_name,
                    expression=" ".join(expr_parts).strip(),
                    line_number=start_line,
                )
            )
            i = j
            continue
        i += 1

    return tables, measures


def lint_tmdl(
    tmdl_paths: list[Path],
    specs: dict[str, CanonicalMetricSpec],
    staging_models: set[str],
) -> list[LintConflict]:
    conflicts: list[LintConflict] = []
    for path in tmdl_paths:
        rel_path = str(path)
        try:
            rel_path = path.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
        except ValueError:
            pass

        tables, measures = parse_tmdl_file(path)
        for tbl in tables:
            tbl_low = tbl.lower()
            if tbl_low in staging_models or tbl_low.startswith("stg_"):
                conflicts.append(
                    LintConflict(
                        rule_id="UNCERTIFIED_TABLE_REF",
                        severity="ERROR",
                        metric_name=tbl_low,
                        source_type="tmdl",
                        source_path=rel_path,
                        location=f"table {tbl}",
                        found_expression=tbl,
                        expected_expression="certified dbt mart (meta.certified=true)",
                        message=f"TMDL file '{rel_path}' exposes uncertified staging table '{tbl}'.",
                    )
                )

        for meas in measures:
            expr_low = meas.expression.lower()
            for stg in sorted(staging_models):
                if re.search(rf"\b{re.escape(stg)}\b", expr_low):
                    conflicts.append(
                        LintConflict(
                            rule_id="UNCERTIFIED_TABLE_REF",
                            severity="ERROR",
                            metric_name=meas.measure_name.lower(),
                            source_type="tmdl",
                            source_path=rel_path,
                            location=f"line {meas.line_number} (measure {meas.measure_name})",
                            found_expression=meas.expression,
                            expected_expression="certified dbt mart (meta.certified=true)",
                            message=f"DAX measure '{meas.measure_name}' references uncertified staging model '{stg}'.",
                        )
                    )

            canonical_name = _resolve_metric_name(meas.measure_name)
            if canonical_name and canonical_name in specs:
                conflicts.extend(
                    _check_formula_against_spec(
                        spec=specs[canonical_name],
                        formula_expr=meas.expression,
                        source_type="tmdl",
                        source_path=rel_path,
                        location=f"line {meas.line_number} (measure {meas.measure_name})",
                    )
                )
    return conflicts


# ==============================================================================
# Docling Multi-Format Document Checker
# ==============================================================================
def _check_prose_contradictions(
    text: str,
    specs: dict[str, CanonicalMetricSpec],
    source_path: str,
    location: str,
) -> list[LintConflict]:
    conflicts: list[LintConflict] = []
    low = text.lower()

    if "return_rate" in specs and ("return_rate" in low or "return rate" in low or "返品率" in text):
        if any(
            pat in low
            for pat in (
                "including cancelled",
                "include cancelled",
                "includes cancelled",
                "divided by total_item_count",
                "divided by total items",
                "denominator is total_item_count",
                "キャンセル明細を含む",
                "キャンセルを含む",
                "全明細数で除算",
                "全明細に対する返品",
            )
        ):
            conflicts.append(
                LintConflict(
                    rule_id="DOC_SEMANTIC_CONFLICT",
                    severity="ERROR",
                    metric_name="return_rate",
                    source_type="doc",
                    source_path=source_path,
                    location=location,
                    found_expression=text[:200],
                    expected_expression=specs["return_rate"].expected_summary(),
                    message=f"Document prose contradicts canonical 'return_rate' denominator in {source_path} ({location}).",
                )
            )

    if "gmv" in specs and ("gmv" in low or "総取引額" in text):
        if any(
            pat in low
            for pat in ("including cancelled orders", "includes cancelled items", "キャンセル明細を含む", "キャンセル込み")
        ):
            conflicts.append(
                LintConflict(
                    rule_id="DOC_SEMANTIC_CONFLICT",
                    severity="ERROR",
                    metric_name="gmv",
                    source_type="doc",
                    source_path=source_path,
                    location=location,
                    found_expression=text[:200],
                    expected_expression="SUM(gross_revenue) excluding cancelled items",
                    message=f"Document prose contradicts canonical 'gmv' rule (must exclude cancelled) in {source_path} ({location}).",
                )
            )

    if "net_revenue" in specs and ("net_revenue" in low or "net revenue" in low or "純売上" in text):
        if any(
            pat in low
            for pat in ("including returned items", "includes returned", "返品を含む", "返品除外前")
        ):
            conflicts.append(
                LintConflict(
                    rule_id="DOC_SEMANTIC_CONFLICT",
                    severity="ERROR",
                    metric_name="net_revenue",
                    source_type="doc",
                    source_path=source_path,
                    location=location,
                    found_expression=text[:200],
                    expected_expression="SUM(net_revenue) excluding cancelled and returned items",
                    message=f"Document prose contradicts canonical 'net_revenue' rule (must exclude returned) in {source_path} ({location}).",
                )
            )

    return conflicts


def _lint_chunk(
    chunk_text: str,
    specs: dict[str, CanonicalMetricSpec],
    source_path: str,
    location: str,
) -> list[LintConflict]:
    conflicts: list[LintConflict] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _add_all(items: list[LintConflict]) -> None:
        for it in items:
            key = (it.rule_id, it.metric_name, it.found_expression[:120])
            if key not in seen_keys:
                seen_keys.add(key)
                conflicts.append(it)

    for raw_line in chunk_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("[Document:"):
            continue
        # Skip Markdown table separator rows
        if re.match(r"^\|[\s:\-|]+\|$", line):
            continue

        # 1. Markdown / Docling table row check
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) >= 2:
                metric_name = _resolve_metric_name(cells[0])
                if not metric_name and len(cells) >= 3:
                    metric_name = _resolve_metric_name(cells[1])
                if metric_name and metric_name in specs:
                    for cell in cells[1:]:
                        if _FORMULA_HINT_RE.search(cell) and not _THRESHOLD_ONLY_RE.search(cell):
                            _add_all(
                                _check_formula_against_spec(
                                    spec=specs[metric_name],
                                    formula_expr=cell,
                                    source_type="doc",
                                    source_path=source_path,
                                    location=location,
                                )
                            )
                    _add_all(_check_prose_contradictions(line, specs, source_path, location))
            continue

        # 2. Inline formula assignment check: `metric = expr` or `指標名 = 計算式`
        assign = re.match(r"^([A-Za-z0-9_`\s（）()\u3040-\u30ff\u4e00-\u9fff]+?)\s*:?=\s*(.+)$", line)
        if assign:
            lhs, rhs = assign.group(1), assign.group(2)
            metric_name = _resolve_metric_name(lhs)
            if metric_name and metric_name in specs and _FORMULA_HINT_RE.search(rhs) and not _THRESHOLD_ONLY_RE.search(rhs):
                _add_all(
                    _check_formula_against_spec(
                        spec=specs[metric_name],
                        formula_expr=rhs,
                        source_type="doc",
                        source_path=source_path,
                        location=location,
                    )
                )

        # 3. Prose semantic contradiction check
        _add_all(_check_prose_contradictions(line, specs, source_path, location))

    return conflicts


def lint_documents(
    doc_paths: list[Path],
    base_dir: Path,
    specs: dict[str, CanonicalMetricSpec],
) -> list[LintConflict]:
    conflicts: list[LintConflict] = []
    for doc_path in doc_paths:
        chunks = parse_and_chunk(doc_path, base_dir=base_dir)
        for ch in chunks:
            location = f"{ch.section_path} | p.{ch.page_number}"
            conflicts.extend(
                _lint_chunk(
                    chunk_text=ch.text,
                    specs=specs,
                    source_path=ch.doc_path,
                    location=location,
                )
            )
    return conflicts


def lint_context(
    manifest_path: Optional[Path | str] = None,
    docs_dir: Optional[Path | str] = None,
    tmdl_dir: Optional[Path | str] = None,
    extra_doc_paths: Optional[list[Path | str]] = None,
    extra_tmdl_paths: Optional[list[Path | str]] = None,
) -> LintReport:
    m_path = Path(manifest_path or DEFAULT_MANIFEST_PATH)
    d_dir = Path(docs_dir or DEFAULT_DOCS_DIR)
    t_dir = Path(tmdl_dir or DEFAULT_TMDL_DIR)

    specs, _certified, staging_models = load_dbt_metric_specs(m_path)

    doc_paths: list[Path] = []
    if d_dir.exists():
        doc_paths.extend(
            sorted(
                p
                for p in d_dir.rglob("*")
                if p.is_file()
                and p.suffix.lower() in SUPPORTED_EXTENSIONS
                and p.name.lower() != "index.md"
            )
        )
    if extra_doc_paths:
        doc_paths.extend(Path(p) for p in extra_doc_paths)

    tmdl_paths: list[Path] = []
    if t_dir.exists():
        tmdl_paths.extend(sorted(p for p in t_dir.rglob("*.tmdl") if p.is_file()))
    if extra_tmdl_paths:
        tmdl_paths.extend(Path(p) for p in extra_tmdl_paths)

    conflicts: list[LintConflict] = []
    conflicts.extend(lint_tmdl(tmdl_paths, specs=specs, staging_models=staging_models))
    conflicts.extend(lint_documents(doc_paths, base_dir=d_dir, specs=specs))

    return LintReport(
        manifest_path=str(m_path),
        docs_checked=len(doc_paths),
        tmdl_files_checked=len(tmdl_paths),
        metrics_checked=len(specs),
        conflicts=conflicts,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lint metric definitions across dbt, Power BI TMDL, and Docling docs.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--tmdl-dir", type=Path, default=DEFAULT_TMDL_DIR)
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    report = lint_context(
        manifest_path=args.manifest,
        docs_dir=args.docs_dir,
        tmdl_dir=args.tmdl_dir,
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print("=" * 72)
        print("Context & Metric Definition Lint Report (M5)")
        print("=" * 72)
        print(f"Manifest Metrics Checked : {report.metrics_checked}")
        print(f"Power BI TMDL Files      : {report.tmdl_files_checked}")
        print(f"Docling Documents        : {report.docs_checked}")
        print(f"Errors / Warnings        : {report.error_count} / {report.warning_count}")
        print(f"Status                   : {'PASS' if report.passed else 'FAIL'}")
        print("=" * 72)
        for c in report.conflicts:
            print(f"[{c.severity}] {c.rule_id} | metric={c.metric_name} | {c.source_path} ({c.location})")
            print(f"  found   : {c.found_expression}")
            print(f"  expected: {c.expected_expression}")

    sys.exit(0 if report.passed else 1)


if __name__ == "__main__":
    main()
