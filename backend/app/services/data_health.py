"""How healthy a file is, in four measured parts (#157).

A single quality number is only worth showing if every part of it can be traced to cells. So there are no weights
and no judgement here: each dimension is a plain share of cells (or rows) that pass one stated check, and the overall
score is the mean of the dimensions that could be measured. Every dimension carries its formula in words and the
columns that pull it down, with counts, so the page can show the evidence behind each number.

- **Completeness:** filled cells / all cells.
- **Uniqueness:** rows that are not an exact copy of an earlier row / all rows.
- **Validity:** values that read as their column's type / values checked. A column's type is the one nine in ten of
  its filled values read as (number or date, the same bar profiling uses); a column with no such type is not
  checked, and the result says so rather than counting it as valid.
- **Consistency:** text values written the way their column usually writes them / text values checked. A value is
  inconsistent when it has spaces at either end, when it differs from a commoner spelling only in capitals or spaces,
  or, in a date column, when its format is not the column's commonest.

Deterministic pandas only: no LLM, nothing leaves the server.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from app.services.operations import times_of_day_only

# The same bar profiling uses to decide a column is numeric or dates (profiling._*_MISMATCH_THRESHOLD).
TYPE_SHARE = 0.9


@dataclass
class Dimension:
    key: str
    label: str
    formula: str
    passing: int = 0
    checked: int = 0
    # column -> (failing, checked)
    by_column: dict[str, tuple[int, int]] = field(default_factory=dict)
    note: str | None = None

    def add(self, column: str, failing: int, checked: int) -> None:
        if checked <= 0:
            return
        self.passing += checked - failing
        self.checked += checked
        self.by_column[column] = (failing, checked)

    @property
    def score(self) -> float | None:
        return None if self.checked == 0 else round(100 * self.passing / self.checked, 1)

    def as_dict(self) -> dict:
        ordered = sorted(((c, f, n) for c, (f, n) in self.by_column.items() if f > 0), key=lambda t: (-t[1], t[0]))
        worst = [{"column": c, "failing": f, "checked": n} for c, f, n in ordered]
        return {
            "key": self.key,
            "label": self.label,
            "score": self.score,
            "formula": self.formula,
            "passing": self.passing,
            "checked": self.checked,
            "failing": self.checked - self.passing,
            "columns": worst,
            "note": self.note,
        }


def _column_type(non_null: pd.Series) -> tuple[str | None, pd.Series | None]:
    """'number' or 'date' when nine in ten filled values read as one, with the per-value result; else (None, None)."""
    if pd.api.types.is_numeric_dtype(non_null) or pd.api.types.is_bool_dtype(non_null):
        return "number", pd.Series(True, index=non_null.index)
    text = non_null.astype(str).str.strip()
    as_number = pd.to_numeric(text, errors="coerce").notna()
    if as_number.mean() >= TYPE_SHARE:
        return "number", as_number
    parsed = pd.to_datetime(text, errors="coerce", format="mixed")
    if parsed.notna().mean() >= TYPE_SHARE and not times_of_day_only(parsed):
        return "date", parsed.notna()
    return None, None


def _date_shape(value: str) -> str:
    return re.sub(r"\d", "D", value.strip())


def _inconsistent_text(text: pd.Series, column_type: str | None) -> int:
    """How many of these text values are not written the way the column usually writes them."""
    padded = text != text.str.strip()
    if column_type == "date":
        shapes = text.map(_date_shape)
        usual_shape = shapes.value_counts().index[0]
        return int((padded | (shapes != usual_shape)).sum())
    if column_type == "number":
        return int(padded.sum())
    # A spelling is a variant when another spelling of the same word (same letters ignoring capitals and spaces) is
    # commoner. The commonest spelling of each word is the column's way of writing it; ties go to the first seen.
    # Chosen among the trimmed spellings, so stray spaces never make a padded spelling the column's way.
    trimmed = text.str.strip()
    key = trimmed.str.casefold()
    commonest: dict[str, str] = {}
    for spelling, _count in trimmed.value_counts().items():
        commonest.setdefault(str(spelling).casefold(), str(spelling))
    variant = trimmed != key.map(commonest)
    return int((padded | variant).sum())


def assess(df: pd.DataFrame) -> dict:
    """The four dimensions of this frame, their mean, and the columns behind each."""
    rows, columns = df.shape
    completeness = Dimension("completeness", "Completeness", "Filled cells out of all cells")
    uniqueness = Dimension("uniqueness", "Uniqueness", "Rows that are not an exact copy of an earlier row, out of all rows")
    validity = Dimension(
        "validity", "Validity", "Values that read as their column's type (number or date), out of the values checked"
    )
    consistency = Dimension(
        "consistency",
        "Consistency",
        "Text values written the way their column usually writes them, out of the text values checked",
    )
    unchecked_types: list[str] = []

    for column in df.columns:
        series = df[column]
        filled = int(series.notna().sum())
        completeness.add(str(column), rows - filled, rows)
        non_null = series.dropna()
        if non_null.empty:
            continue
        column_type, reads = _column_type(non_null)
        if column_type is None:
            unchecked_types.append(str(column))
        elif reads is not None:
            validity.add(str(column), int((~reads).sum()), len(non_null))
        if series.dtype == object:
            text = non_null.astype(str)
            consistency.add(str(column), _inconsistent_text(text, column_type), len(text))

    if rows:
        copies = int(df.duplicated(keep="first").sum())
        uniqueness.passing, uniqueness.checked = rows - copies, rows
        if copies:
            uniqueness.by_column["(whole rows)"] = (copies, rows)

    if unchecked_types:
        validity.note = (
            f"{len(unchecked_types)} column(s) have no single type to check against (free text or mixed): "
            + ", ".join(unchecked_types[:8])
            + ("..." if len(unchecked_types) > 8 else "")
        )
    if consistency.checked == 0:
        consistency.note = "No text columns to check."

    dimensions = [completeness, uniqueness, validity, consistency]
    measured = [d.score for d in dimensions if d.score is not None]
    return {
        "rows": rows,
        "columns": columns,
        "score": round(sum(measured) / len(measured), 1) if measured else None,
        "score_formula": "The mean of the dimensions that could be measured, unweighted",
        "dimensions": [d.as_dict() for d in dimensions],
    }
