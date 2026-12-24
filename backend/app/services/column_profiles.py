"""One column, looked at on its own (#158): what it seems to hold, its values, its spread and where its gaps are.

Over the whole file, not the 100-row preview the review table shows. Deterministic pandas only; nothing leaves the
server.

The suspected meaning is a best guess from the values and the name, said as a guess on the page:
- personal kinds from `sensitive_data` (email, phone, card, ...);
- identifier: nearly every filled value distinct (95%), and the name or the values look like ids;
- date, boolean, URL, currency (a currency sign or code beside numbers), percentage (a % sign);
- number, category (few distinct values for the rows), or free text (long, mostly distinct values).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from app.services import sensitive_data
from app.services.operations import times_of_day_only

TOP_VALUES = 10
HISTOGRAM_BINS = 20
# The file cut into this many equal slices, for where the gaps are.
GAP_SLICES = 10

_URL = re.compile(r"^(https?://|www\.)\S+$", re.IGNORECASE)
_CURRENCY = re.compile(r"^\s*(?:[$€£¥₹]|USD|EUR|GBP|INR|JPY)\s?-?[\d,]+(?:\.\d+)?\s*$|^\s*-?[\d,]+(?:\.\d+)?\s?(?:[$€£¥₹]|USD|EUR|GBP|INR|JPY)\s*$", re.IGNORECASE)
_PERCENT = re.compile(r"^\s*-?\d+(?:\.\d+)?\s?%\s*$")
_BOOLEAN = {"true", "false", "yes", "no", "y", "n", "t", "f", "0", "1"}
_ID_WORDS = {"id", "uuid", "guid", "key", "code", "number", "no", "ref", "reference"}

MEANINGS = {
    "identifier": "An identifier: one per row",
    "date": "Dates",
    "time": "Times of day",
    "boolean": "Yes/no values",
    "url": "Web addresses",
    "currency": "Money amounts",
    "percentage": "Percentages",
    "number": "Numbers",
    "category": "Categories",
    "text": "Free text",
    "empty": "Empty",
}


def _share(values: pd.Series, pattern: re.Pattern) -> float:
    return float(values.map(lambda v: bool(pattern.match(v))).mean()) if len(values) else 0.0


def _words(name: str) -> set[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return {w for w in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if w}


def meaning(series: pd.Series, name: str, rows: int) -> tuple[str, str]:
    """(key, how it was decided) for one column."""
    filled = series.dropna()
    if filled.empty:
        return "empty", "no filled values"
    for finding in sensitive_data.scan(pd.DataFrame({name: series})):
        return finding.kind, "its values" if finding.basis == "values" else "its name"
    text = filled.astype(str).str.strip()
    sample = text.sample(min(len(text), 2000), random_state=0) if len(text) > 2000 else text
    distinct = filled.nunique()
    # 95%, not every value: a file with a few duplicate rows repeats their ids, and is exactly the file to clean.
    if distinct >= 0.95 * len(filled) and len(filled) >= 10 and (
        # By name, or by values with a letter prefix (CUST-1001) or the shape of a UUID. A plain number is an id only
        # when the name says so: nearly distinct whole numbers are just as often incomes or counts.
        _words(name) & _ID_WORDS or name.lower().endswith("id")
        or sample.str.fullmatch(r"[A-Za-z]{1,6}[-_]?\d+|[0-9a-fA-F-]{32,36}").mean() >= 0.9
    ):
        return "identifier", "nearly every value distinct, and an id-like name or values"
    if set(sample.str.lower().unique()) <= _BOOLEAN and distinct <= 2:
        return "boolean", "two values like yes/no or true/false"
    if _share(sample, _URL) >= 0.9:
        return "url", "nine in ten values are web addresses"
    if _share(sample, _PERCENT) >= 0.9:
        return "percentage", "nine in ten values end in %"
    if _share(sample, _CURRENCY) >= 0.9 and sample.str.contains(r"[$€£¥₹]|USD|EUR|GBP|INR|JPY", case=False).mean() >= 0.5:
        return "currency", "numbers with a currency sign or code"
    if pd.api.types.is_numeric_dtype(filled) or pd.to_numeric(sample, errors="coerce").notna().mean() >= 0.9:
        if distinct <= max(10, int(0.02 * rows)) and pd.api.types.is_integer_dtype(filled):
            return "category", "whole numbers with few distinct values"
        return "number", "nine in ten values are numbers"
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    if parsed.notna().mean() >= 0.9:
        return ("time", "times of day with no date") if times_of_day_only(parsed) else ("date", "nine in ten values read as dates")
    if distinct <= max(20, int(0.05 * rows)):
        return "category", "few distinct values for the rows"
    return "text", "many distinct, mostly long values"


def _number(value) -> float | None:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return round(float(value), 6)


def profile(df: pd.DataFrame, column: str) -> dict:
    series = df[column]
    rows = len(series)
    filled = series.dropna()
    key, basis = meaning(series, str(column), rows)
    result: dict = {
        "column": str(column),
        "dtype": str(series.dtype),
        "meaning": key,
        "meaning_label": MEANINGS.get(key) or sensitive_data.KINDS.get(key, key),
        "meaning_basis": basis,
        "rows": rows,
        "filled": int(len(filled)),
        "missing": int(rows - len(filled)),
        "distinct": int(filled.nunique()),
    }

    counts = filled.astype(str).value_counts()
    result["top_values"] = [{"value": v, "count": int(c)} for v, c in counts.head(TOP_VALUES).items()]
    result["other_values"] = int(counts.iloc[TOP_VALUES:].sum()) if len(counts) > TOP_VALUES else 0

    numbers = pd.to_numeric(filled, errors="coerce").dropna() if key in {"number", "category", "identifier"} else pd.Series(dtype=float)
    if key in {"number", "category"} and len(numbers) >= max(1, int(0.9 * len(filled))):
        result["numbers"] = {
            "min": _number(numbers.min()),
            "p25": _number(numbers.quantile(0.25)),
            "median": _number(numbers.median()),
            "p75": _number(numbers.quantile(0.75)),
            "max": _number(numbers.max()),
            "mean": _number(numbers.mean()),
            "std": _number(numbers.std()) if len(numbers) > 1 else None,
        }
        if numbers.nunique() > 1:
            counts_, edges = np.histogram(numbers.to_numpy(dtype=float), bins=min(HISTOGRAM_BINS, int(numbers.nunique())))
            result["histogram"] = [
                {"from": _number(edges[i]), "to": _number(edges[i + 1]), "count": int(counts_[i])} for i in range(len(counts_))
            ]
    if key in {"text", "category", "email", "name", "address", "url"} and len(filled):
        lengths = filled.astype(str).str.len()
        result["lengths"] = {"min": int(lengths.min()), "median": float(lengths.median()), "max": int(lengths.max())}

    # Where in the file the gaps are: a file whose missing values sit in one stretch was usually cut or joined there.
    if rows and result["missing"]:
        slices = np.array_split(np.arange(rows), min(GAP_SLICES, rows))
        missing = series.isna().to_numpy()
        result["gaps_by_position"] = [
            {"from_row": int(s[0]) + 1, "to_row": int(s[-1]) + 1, "missing": int(missing[s].sum()), "rows": int(len(s))}
            for s in slices if len(s)
        ]
        shares = [g["missing"] / g["rows"] for g in result["gaps_by_position"]]
        result["gaps_clustered"] = bool(max(shares) >= 0.5 and max(shares) >= 3 * (result["missing"] / rows))
    return result


def overview(df: pd.DataFrame) -> list[dict]:
    """Every column's meaning and counts, for the column list. Cheap: no histograms."""
    rows = len(df)
    out = []
    for column in df.columns:
        series = df[column]
        key, basis = meaning(series, str(column), rows)
        out.append({
            "column": str(column),
            "meaning": key,
            "meaning_label": MEANINGS.get(key) or sensitive_data.KINDS.get(key, key),
            "meaning_basis": basis,
            "missing": int(series.isna().sum()),
            "distinct": int(series.nunique()),
        })
    return out
