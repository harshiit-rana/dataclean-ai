"""Two versions of a file, compared: rows added, removed and changed (#167).

Matched on a key column -- one the user names, or else the first column that is an identifier in both files (one
value per row, none blank) -- so a changed row is the same record with different values, not a removed row and an
added one. Without a usable key, whole rows are compared, and only additions and removals can be said.

Values are compared as text after trimming, so 10 and 10.0 or a stray space do not count as changes. Deterministic.
"""

from __future__ import annotations

import pandas as pd

from app.services import column_profiles

EXAMPLES = 5


def _text(series: pd.Series) -> pd.Series:
    def one(value):
        if pd.isna(value):
            return ""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value).strip()
    return series.map(one)


def usable_key(old: pd.DataFrame, new: pd.DataFrame, wanted: str | None = None) -> str | None:
    """The column to match rows on, or None. A key must be in both files, never blank and never repeated in either."""
    def ok(column: str) -> bool:
        return all(column in f.columns and f[column].notna().all() and not f[column].duplicated().any() for f in (old, new))

    if wanted:
        return wanted if ok(wanted) else None
    for column in old.columns:
        if column in new.columns and column_profiles.meaning(old[column], str(column), len(old))[0] == "identifier" and ok(column):
            return str(column)
    return None


def compare(old: pd.DataFrame, new: pd.DataFrame, key: str | None = None) -> dict:
    common = [c for c in old.columns if c in new.columns]
    result: dict = {
        "rows_old": int(len(old)),
        "rows_new": int(len(new)),
        "columns_added": [str(c) for c in new.columns if c not in old.columns],
        "columns_removed": [str(c) for c in old.columns if c not in new.columns],
    }
    chosen = usable_key(old, new, key)
    result["key"] = chosen
    if key and chosen is None:
        result["key_refused"] = f"'{key}' cannot match rows: it must be in both files, never blank and never repeated."

    if chosen is None:
        old_rows = _rows(old[common])
        new_rows = _rows(new[common])
        result.update({
            "matched_on": "whole rows",
            "only_old": int((~old_rows.isin(set(new_rows))).sum()),
            "only_new": int((~new_rows.isin(set(old_rows))).sum()),
            "changed": None,
            "changes_by_column": [],
            "examples": [],
        })
        return result

    old_k = old.set_index(_text(old[chosen]))
    new_k = new.set_index(_text(new[chosen]))
    both = old_k.index.intersection(new_k.index)
    only_old = old_k.index.difference(new_k.index)
    only_new = new_k.index.difference(old_k.index)
    compared = [c for c in common if c != chosen]
    changed_any = pd.Series(False, index=both)
    by_column = []
    examples: list[dict] = []
    for column in compared:
        a = _text(old_k.loc[both, column])
        b = _text(new_k.loc[both, column])
        differs = a != b
        changed_any |= differs
        count = int(differs.sum())
        if count:
            by_column.append({"column": str(column), "changed": count})
            for k in list(differs[differs].index)[: max(0, EXAMPLES - len(examples))]:
                examples.append({"key": str(k), "column": str(column), "old": a.loc[k], "new": b.loc[k]})
    by_column.sort(key=lambda item: -int(str(item["changed"])))
    result.update({
        "matched_on": f"the key column '{chosen}'",
        "only_old": int(len(only_old)),
        "only_new": int(len(only_new)),
        "only_old_keys": [str(k) for k in list(only_old)[:EXAMPLES]],
        "only_new_keys": [str(k) for k in list(only_new)[:EXAMPLES]],
        "matched": int(len(both)),
        "changed": int(changed_any.sum()),
        "changes_by_column": by_column,
        "examples": examples[:EXAMPLES],
    })
    return result


def _rows(frame: pd.DataFrame) -> pd.Series:
    texts = frame.apply(_text)
    return texts.astype(str).agg("\x1f".join, axis=1)
