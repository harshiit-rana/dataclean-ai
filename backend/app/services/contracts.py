"""Data contracts: what a good file looks like, saved, and new files checked against it (#162).

Teams receive the same file every month. The Apply page cleans a new file the same way and compares it with what a
model was trained on, but nothing said, for any file, whether this month's file still looks like the last good one
and exactly what regressed. A contract is built from a session's file as it stands (usually after cleaning) and
holds, per column: its type, whether it may be blank and how often it was, the range its numbers fell in, the values
a column of few categories had, and whether it was unique; plus the session's approved business rules.

Checking a file against it gives one line per expectation: passed, failed (with how many rows and a few row numbers)
or not checked (a column missing, say). Two strengths, said on each line: **fail** for what the file breaks outright
(a missing column, a value of the wrong type, a blank in a column that had none, a broken rule, a repeated id) and
**warn** for what moved but may be fine (a number outside the range seen, a category never seen before, more blanks
than before). The contract is plain JSON, so it can be kept beside the data and checked by anyone.

Deterministic pandas only; nothing leaves the server.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from app.services import business_rules
from app.services.operations import times_of_day_only

CONTRACT_VERSION = 1
MAX_CATEGORIES = 50       # a column with more distinct values is not checked against a list
TYPE_SHARE = 0.9          # the same bar profiling uses for a column's type
EXAMPLE_ROWS = 5
# More blanks than the contract's share by more than this many percentage points is a warning.
MISSING_MARGIN = 0.02


def _type_of(series: pd.Series) -> str:
    filled = series.dropna()
    if filled.empty:
        return "empty"
    if pd.api.types.is_bool_dtype(filled):
        return "boolean"
    if pd.api.types.is_numeric_dtype(filled):
        return "number"
    text = filled.astype(str).str.strip()
    if pd.to_numeric(text, errors="coerce").notna().mean() >= TYPE_SHARE:
        return "number"
    parsed = pd.to_datetime(text, errors="coerce", format="mixed")
    if parsed.notna().mean() >= TYPE_SHARE and not times_of_day_only(parsed):
        return "date"
    return "text"


def _plain(value):
    return value.item() if hasattr(value, "item") else value


def build(df: pd.DataFrame, *, rules: list[business_rules.Rule] | None = None, name: str = "", source: str = "") -> dict:
    """The contract this frame meets."""
    columns = []
    for column in df.columns:
        series = df[column]
        kind = _type_of(series)
        filled = series.dropna()
        entry: dict = {
            "name": str(column),
            "type": kind,
            "required": bool(series.notna().all()) and len(series) > 0,
            "missing_share": round(float(series.isna().mean()), 4) if len(series) else 0.0,
            "unique": bool(len(filled) > 0 and filled.nunique() == len(filled) and len(filled) >= 10),
        }
        if kind == "number":
            numbers = pd.to_numeric(filled, errors="coerce").dropna()
            if len(numbers):
                entry["minimum"], entry["maximum"] = _plain(numbers.min()), _plain(numbers.max())
        if kind == "date":
            parsed = pd.to_datetime(filled.astype(str), errors="coerce", format="mixed").dropna()
            if len(parsed):
                entry["earliest"], entry["latest"] = str(parsed.min().date()), str(parsed.max().date())
        if kind in ("text", "boolean") and 0 < filled.nunique() <= MAX_CATEGORIES:
            entry["allowed"] = sorted(str(v) for v in filled.astype(str).unique())
        columns.append(entry)
    return {
        "version": CONTRACT_VERSION,
        "name": name,
        "source": source,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference_rows": int(len(df)),
        "columns": columns,
        "rules": [rule.as_dict() for rule in (rules or [])],
    }


def _line(expectation: str, column: str | None, status: str, severity: str, detail: str,
          rows=None, frame_index=None) -> dict:
    examples: list[int] = []
    count = 0
    if rows is not None:
        hits = rows[rows].index
        count = int(len(hits))
        positions = frame_index.get_indexer(hits[:EXAMPLE_ROWS]) if frame_index is not None else []
        examples = [int(p) + 2 for p in positions]  # spreadsheet row numbers: 1-based, after the header
    return {"expectation": expectation, "column": column, "status": status, "severity": severity,
            "detail": detail, "rows": count, "example_rows": examples}


def check(contract: dict, df: pd.DataFrame) -> dict:
    """Every expectation of the contract against this frame, and a summary."""
    lines: list[dict] = []
    present = set(map(str, df.columns))
    expected = [c["name"] for c in contract.get("columns", [])]
    for spec in contract.get("columns", []):
        name = spec["name"]
        if name not in present:
            lines.append(_line("present", name, "fail", "fail", f"The column '{name}' is missing."))
            continue
        series = df[name]
        filled_mask = series.notna()
        if spec.get("required"):
            blank = ~filled_mask
            lines.append(_line("required", name, "fail" if blank.any() else "pass", "fail",
                               f"{int(blank.sum())} blank value(s) in a column that had none." if blank.any()
                               else "No blanks, as before.", blank if blank.any() else None, df.index))
        else:
            share = float(series.isna().mean()) if len(series) else 0.0
            before = float(spec.get("missing_share") or 0.0)
            worse = share > before + MISSING_MARGIN
            lines.append(_line("missing_share", name, "warn" if worse else "pass", "warn",
                               f"{share:.1%} blank, against {before:.1%} in the contract."))
        kind = spec.get("type")
        text = series[filled_mask].astype(str).str.strip()
        if kind == "number":
            numbers = pd.to_numeric(text, errors="coerce")
            wrong = numbers.isna().reindex(series.index, fill_value=False)
            lines.append(_line("type", name, "fail" if wrong.any() else "pass", "fail",
                               f"{int(wrong.sum())} value(s) are not numbers." if wrong.any() else "All values are numbers.",
                               wrong if wrong.any() else None, df.index))
            lo, hi = spec.get("minimum"), spec.get("maximum")
            if lo is not None and hi is not None:
                outside = ((numbers < lo) | (numbers > hi)).reindex(series.index, fill_value=False)
                lines.append(_line("range", name, "warn" if outside.any() else "pass", "warn",
                                   f"{int(outside.sum())} value(s) outside {lo:g} to {hi:g}, the range in the contract."
                                   if outside.any() else f"All within {lo:g} to {hi:g}.",
                                   outside if outside.any() else None, df.index))
        elif kind == "date":
            parsed = pd.to_datetime(text, errors="coerce", format="mixed")
            wrong = parsed.isna().reindex(series.index, fill_value=False)
            lines.append(_line("type", name, "fail" if wrong.any() else "pass", "fail",
                               f"{int(wrong.sum())} value(s) are not dates." if wrong.any() else "All values are dates.",
                               wrong if wrong.any() else None, df.index))
        if spec.get("allowed") is not None:
            allowed = set(spec["allowed"])
            unseen = series[filled_mask].astype(str).map(lambda v: v not in allowed).reindex(series.index, fill_value=False)
            new_values = sorted(set(series[filled_mask].astype(str)) - allowed)[:5]
            lines.append(_line("allowed", name, "warn" if unseen.any() else "pass", "warn",
                               f"{int(unseen.sum())} row(s) hold values the contract never saw: "
                               + ", ".join(repr(v) for v in new_values) if unseen.any() else "Only values seen before.",
                               unseen if unseen.any() else None, df.index))
        if spec.get("unique"):
            repeated = series.duplicated(keep=False) & filled_mask
            lines.append(_line("unique", name, "fail" if repeated.any() else "pass", "fail",
                               f"{int(repeated.sum())} row(s) share a value in a column that had none repeated."
                               if repeated.any() else "Every value is distinct, as before.",
                               repeated if repeated.any() else None, df.index))

    rules = []
    for payload in contract.get("rules", []):
        try:
            rules.append(business_rules.Rule.from_dict(payload))
        except Exception:  # noqa: BLE001 -- a rule that no longer parses is reported, not fatal
            lines.append(_line("rule", None, "not_checked", "fail", "A rule in the contract could not be read."))
    for result in business_rules.check_all(df, rules):
        status = {"passed": "pass", "failed": "fail", "warning": "warn"}.get(result.status, "not_checked")
        lines.append(_line("rule", None, status, "fail", f"{result.label}: {result.finding}"))

    new_columns = sorted(present - set(expected))
    counts = {s: sum(1 for line in lines if line["status"] == s) for s in ("pass", "fail", "warn", "not_checked")}
    return {
        "passed": counts["fail"] == 0,
        "counts": counts,
        "rows": int(len(df)),
        "reference_rows": contract.get("reference_rows"),
        "new_columns": new_columns,
        "lines": lines,
    }
