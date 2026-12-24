"""What-if: compare the fixes for one finding before applying any (#165).

A suggestion card proposes one fix, but for missing values or extreme values there are several reasonable ones, and
their side effects differ: filling with the mean moves the spread less than dropping rows moves the class balance.
This runs each alternative on a copy of the file -- the same whitelisted operations the cleaning step runs -- and
reports what it would do: rows kept, values changed, the column's summary and distribution before and after, and,
when a target is set, how the rows of each answer would be kept. Nothing is written; no LLM.

The alternatives are a fixed list per kind of finding. A fix the user picks from here replaces the card's fix only if
it is on that list for the card's finding, and never one that fills the column being predicted (target safety).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services import operations

ALTERNATIVES: dict[str, list[str]] = {
    "missing_values": ["fill_median", "fill_mean", "fill_mode", "drop_rows_with_nulls"],
    "outliers": ["cap_outliers", "drop_outlier_rows"],
}
NUMERIC_ONLY = {"fill_median", "fill_mean", "cap_outliers", "drop_outlier_rows"}

TRADE_OFFS = {
    "fill_median": "Keeps every row. The middle value is not pulled by extreme ones, but every gap gets the same "
                   "number, which narrows the spread and hides that the value was missing.",
    "fill_mean": "Keeps every row. The average is pulled by extreme values, and every gap gets the same number, which "
                 "narrows the spread.",
    "fill_mode": "Keeps every row. The commonest value grows commoner still; best for categories, rough for numbers.",
    "drop_rows_with_nulls": "Changes no value, but loses the rows, and everything else they held. If gaps are commoner "
                            "for some answers than others, the balance shifts.",
    "cap_outliers": "Keeps every row. Extreme values are pulled in to the edge of the normal range, so a real extreme "
                    "is understated.",
    "drop_outlier_rows": "Changes no value, but loses the rows with extreme values, which may be the interesting ones.",
}

HISTOGRAM_BINS = 15


def alternatives_for(issue_type: str | None, series: pd.Series | None = None, *, is_target: bool = False) -> list[str]:
    """The fixes that may stand in for a card's fix: the list for its finding, the numeric ones only on a numeric
    column, and on the column being predicted only those that fill nothing."""
    options = list(ALTERNATIVES.get(issue_type or "", []))
    if series is not None and not pd.api.types.is_numeric_dtype(series):
        options = [o for o in options if o not in NUMERIC_ONLY]
    if is_target:
        options = [o for o in options if not o.startswith("fill_")]
    return options


def _summary(series: pd.Series) -> dict:
    numbers = pd.to_numeric(series, errors="coerce").dropna()
    out: dict = {"missing": int(series.isna().sum()), "distinct": int(series.nunique())}
    if len(numbers):
        out.update({
            "mean": round(float(numbers.mean()), 4),
            "median": round(float(numbers.median()), 4),
            "std": round(float(numbers.std()), 4) if len(numbers) > 1 else 0.0,
            "min": round(float(numbers.min()), 4),
            "max": round(float(numbers.max()), 4),
        })
    return out


def _histogram(series: pd.Series, edges: np.ndarray | None) -> list[int] | None:
    numbers = pd.to_numeric(series, errors="coerce").dropna()
    if edges is None or numbers.empty:
        return None
    counts, _ = np.histogram(numbers.to_numpy(dtype=float), bins=edges)
    return [int(c) for c in counts]


def simulate(df: pd.DataFrame, column: str, issue_type: str, target: str | None = None) -> dict:
    """Each alternative fix for this finding, run on a copy, with what it would change."""
    series = df[column]
    is_target = bool(target) and column == target
    numbers = pd.to_numeric(series, errors="coerce").dropna()
    edges = np.histogram_bin_edges(numbers.to_numpy(dtype=float), bins=HISTOGRAM_BINS) if numbers.nunique() > 1 else None
    has_target = bool(target) and target in df.columns and not is_target
    balance_before = df[target].astype(str).value_counts().to_dict() if has_target else None

    results = []
    for name in alternatives_for(issue_type, series, is_target=is_target):
        entry: dict = {"operation": name, "label": operations.OPERATIONS[name].description, "trade_off": TRADE_OFFS.get(name)}
        try:
            after, _, _ = operations.apply_operation(df.copy(), name, {"column": column})
        except Exception as exc:  # noqa: BLE001 -- an alternative that cannot run is reported, not fatal
            entry["error"] = str(exc)
            results.append(entry)
            continue
        kept = after.index
        changed = int((series.loc[kept].astype(str) != after[column].astype(str)).sum())
        entry.update({
            "rows_before": int(len(df)),
            "rows_after": int(len(after)),
            "rows_dropped": int(len(df) - len(after)),
            "values_changed": changed,
            "after": _summary(after[column]),
            "histogram_after": _histogram(after[column], edges),
        })
        if has_target:
            entry["answers_kept"] = {
                str(k): {"before": int(v), "after": int(after[target].astype(str).value_counts().get(str(k), 0))}
                for k, v in (balance_before or {}).items()
            }
        results.append(entry)

    return {
        "column": column,
        "issue_type": issue_type,
        "is_target": is_target,
        "before": _summary(series),
        "histogram_edges": None if edges is None else [round(float(e), 4) for e in edges],
        "histogram_before": _histogram(series, edges),
        "alternatives": results,
    }
