"""Whitelisted cleaning operations. PRD §12.3.

The PRD specifies the Cleaning Agent generates pandas code and runs it in a sandbox. This
module takes a deliberately different approach: a fixed registry of parameterized
operations that the LLM *selects* rather than writes.

Rationale:
- The profiler detects a closed set of issue types (see ColumnIssue.issue_type), so the set
  of possible fixes is bounded -- arbitrary code generation buys no coverage here.
- No arbitrary code execution means no sandbox to harden, no escape surface, and no
  isolated-compute cost in production. A restricted-globals exec() is NOT a real sandbox.
- Deterministic and unit-testable: the same card always produces the same transformation.
- The operation is chosen during the Explanation Agent's existing per-issue call, so
  executing approved fixes costs zero additional LLM tokens.

Free-form conversational instructions (PRD FR-37..40) were expected to be the case that
needed code generation and a sandbox. They didn't: routes_chat.py maps each instruction onto
this same registry (filter_rows, replace_values and friends cover what people actually ask
for) and declines what can't be expressed, so nothing in the app executes generated code.

Every operation is pure: it returns a new DataFrame and never mutates the input.
"""

from __future__ import annotations

import ast

import logging
import re
from dataclasses import dataclass
from typing import Callable

import pandas as pd

logger = logging.getLogger(__name__)

_OUTLIER_IQR_MULTIPLIER = 1.5  # matches profiling.py's detector


class UnknownOperationError(Exception):
    def __init__(self, name: str):
        super().__init__(f"Unknown cleaning operation: {name!r}")
        self.name = name


class OperationFailedError(Exception):
    """Raised when a whitelisted operation can't run against this data (e.g. median of a
    non-numeric column). Callers log it against the action and continue -- one bad fix must
    not abort the rest of the run."""


@dataclass(frozen=True)
class Operation:
    name: str
    description: str
    needs_column: bool
    apply: Callable[[pd.DataFrame, dict], pd.DataFrame]


# --- stats (PRD §12.3: null_count, unique_value_count, row_count, min/max/mean/std) -------


def compute_stats(df: pd.DataFrame, column: str | None) -> dict:
    stats: dict = {"row_count": int(len(df))}
    if not column or column not in df.columns:
        return stats

    series = df[column]
    stats["null_count"] = int(series.isna().sum())
    stats["unique_value_count"] = int(series.nunique(dropna=True))

    if pd.api.types.is_numeric_dtype(series):
        non_null = series.dropna()
        if len(non_null) > 0:
            stats.update(
                {
                    "min": float(non_null.min()),
                    "max": float(non_null.max()),
                    "mean": float(non_null.mean()),
                    "std": float(non_null.std()) if len(non_null) > 1 else 0.0,
                }
            )
    return stats


def _require_column(df: pd.DataFrame, params: dict) -> str:
    column = params.get("column")
    if not column:
        raise OperationFailedError("This operation requires a column, but none was given.")
    if column not in df.columns:
        raise OperationFailedError(f"Column {column!r} is not in the data.")
    return column


def _require_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    series = pd.to_numeric(df[column], errors="coerce")
    if series.notna().sum() == 0:
        raise OperationFailedError(f"Column {column!r} has no numeric values to work with.")
    return series


# --- missing values -----------------------------------------------------------------------


def _fill_median(df: pd.DataFrame, params: dict, learned: dict | None = None) -> pd.DataFrame:
    column = _require_column(df, params)
    numeric = _require_numeric(df, column)
    value = learned["fill_value"] if learned else numeric.median()
    out = df.copy()
    out[column] = numeric.fillna(value)
    return out


def _fill_mean(df: pd.DataFrame, params: dict, learned: dict | None = None) -> pd.DataFrame:
    column = _require_column(df, params)
    numeric = _require_numeric(df, column)
    value = learned["fill_value"] if learned else numeric.mean()
    out = df.copy()
    out[column] = numeric.fillna(value)
    return out


def _mode_of(df: pd.DataFrame, column: str):
    modes = df[column].mode(dropna=True)
    if modes.empty:
        raise OperationFailedError(f"Column {column!r} has no values to derive a mode from.")
    return modes.iloc[0]


def _fill_mode(df: pd.DataFrame, params: dict, learned: dict | None = None) -> pd.DataFrame:
    column = _require_column(df, params)
    value = learned["fill_value"] if learned else _mode_of(df, column)
    out = df.copy()
    out[column] = out[column].fillna(value)
    return out


def _fill_constant(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    column = _require_column(df, params)
    if "value" not in params:
        raise OperationFailedError("fill_constant requires a 'value' parameter.")
    out = df.copy()
    out[column] = out[column].fillna(params["value"])
    return out


def _drop_rows_with_nulls(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    column = _require_column(df, params)
    return df[df[column].notna()].copy()


# --- duplicates ---------------------------------------------------------------------------


def _drop_duplicate_rows(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    subset = params.get("columns") or None
    if subset:
        missing = [c for c in subset if c not in df.columns]
        if missing:
            raise OperationFailedError(f"Columns not in the data: {', '.join(missing)}")
    return df.drop_duplicates(subset=subset, keep="first").copy()


# --- type mismatches ----------------------------------------------------------------------


def _cast_to_numeric(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    column = _require_column(df, params)
    out = df.copy()
    out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def times_of_day_only(parsed: pd.Series) -> bool:
    """Whether the values that read as dates are really times of day with no date in them (#130).

    pandas reads "7:16 a.m." as 7:16 *today*, so a column of times parses as dates -- every one of them on the day the
    file was read. Rewriting such a column as dates replaces each time with today's date; the flights file in the
    real-error benchmark (#127) lost 4,583 correct times that way. A column where nine in ten parsed values fall on
    today's date holds times, not dates."""
    try:
        read = parsed.dropna()
        if read.empty:
            return False
        if read.dt.tz is not None:
            read = read.dt.tz_localize(None)
        return bool((read.dt.normalize() == pd.Timestamp.today().normalize()).mean() >= 0.9)
    except (AttributeError, TypeError):  # not a column of timestamps (mixed time zones parse to objects)
        return False


def _refuse_times_of_day(column: str, parsed: pd.Series) -> None:
    if times_of_day_only(parsed):
        raise OperationFailedError(
            f"The values in {column!r} are times of day with no date. Reading them as dates would attach today's date "
            f"to every one and, written back as dates, lose the times."
        )


def _cast_to_datetime(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    column = _require_column(df, params)
    parsed = pd.to_datetime(df[column], errors="coerce", format="mixed")
    _refuse_times_of_day(column, parsed)
    out = df.copy()
    out[column] = parsed
    return out


# --- formatting ---------------------------------------------------------------------------


def _standardize_case(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    column = _require_column(df, params)
    case = params.get("case", "lower")
    if case not in {"lower", "upper", "title"}:
        raise OperationFailedError(f"Unsupported case {case!r}; expected lower, upper, or title.")
    out = df.copy()
    text = out[column].astype("string")
    out[column] = getattr(text.str, case)()
    return out


def case_variant_mapping(series: pd.Series) -> dict[str, str]:
    """Each spelling that differs from another only in capitals, mapped to the commonest spelling of its group (the
    first in sorted order on a tie). Spellings with no such variant are not in the mapping."""
    text = series.dropna()
    counts = text[text.map(lambda v: isinstance(v, str))].value_counts()
    groups: dict[str, list[tuple[str, int]]] = {}
    for spelling, count in counts.items():
        groups.setdefault(str(spelling).lower(), []).append((str(spelling), int(count)))
    mapping: dict[str, str] = {}
    for members in groups.values():
        if len(members) > 1:
            canonical = min(members, key=lambda member: (-member[1], member[0]))[0]
            mapping.update({spelling: canonical for spelling, _ in members if spelling != canonical})
    return mapping


def _unify_case_variants(df: pd.DataFrame, params: dict, learned: dict | None = None) -> pd.DataFrame:
    """Merges spellings that differ only in capitals (`BASIC`, `Basic`) into the commonest one, and leaves every
    other value as it is (#129). `standardize_case` re-cases the whole column instead, which damages values whose
    capitals are right: title case turns "18th Street" into "18Th Street" and "Episode IV" into "Episode Iv".

    Not a whole-file statistic in the sense of a fill: which spelling wins changes no row's information, only its
    label, so it cannot carry the test rows into the model."""
    column = _require_column(df, params)
    mapping = learned["mapping"] if learned else case_variant_mapping(df[column])
    out = df.copy()
    if mapping:
        out[column] = out[column].map(lambda value: mapping.get(value, value) if isinstance(value, str) else value)
    return out


# --- typo variants (#160) -------------------------------------------------------------------------------------------
# A rare spelling is merged into a commoner one only when every one of these holds, because merging two real values
# (two towns, two products) is damage, and damage is worse than a typo left alone:
TYPO_MIN_LENGTH = 6        # shorter words are too often different words one letter apart ("short", "sport")
# Two edits are allowed only between words of 10 letters or more (`_word_typo_distance`).
TYPO_RATIO = 10            # the likely spelling is at least this many times commoner
TYPO_MAX_RARE = 3          # and the rare one occurs at most this many times
TYPO_MAX_DISTINCT = 2000   # columns with more distinct values are free text or ids, and comparing them is slow


def _edit_distance(a: str, b: str, limit: int) -> int:
    """Damerau-Levenshtein distance (an adjacent swap counts as one edit), stopping early past `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous2: list[int] = []
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                current[j] = min(current[j], previous2[j - 2] + 1)
        if min(current) > limit:
            return limit + 1
        previous2, previous = previous, current
    return previous[-1]


_LIST_SEPARATORS = re.compile(r"\s*[,;|/]\s*")


def _word_typo_distance(a: str, b: str) -> int | None:
    """The edits between two single words when one could be a typo of the other, else None. Two edits only when both
    are long (10 letters or more): "Australia" is two edits from "Austria" and "Panama" from "Canada", all real."""
    if min(len(a), len(b)) < TYPO_MIN_LENGTH or any(ch.isdigit() for ch in a + b):
        return None
    limit = 2 if min(len(a), len(b)) >= 10 else 1
    distance = _edit_distance(a, b, limit)
    return distance if distance <= limit else None


def _typo_distance(a: str, b: str) -> int | None:
    """The edits between two values when one could be a typo of the other. A list ("English,Danish") is compared
    item by item: exactly one item may differ, and that item must pass on its own -- otherwise two edits spread over
    a long list turn "Danish" into "Spanish"."""
    parts_a, parts_b = _LIST_SEPARATORS.split(a), _LIST_SEPARATORS.split(b)
    if len(parts_a) > 1 or len(parts_b) > 1:
        if len(parts_a) != len(parts_b):
            return None
        differing = [(x, y) for x, y in zip(parts_a, parts_b) if x != y]
        if len(differing) != 1:
            return None
        return _word_typo_distance(*differing[0])
    return _word_typo_distance(a, b)


def typo_variant_mapping(series: pd.Series) -> dict[str, str]:
    """{rare spelling: the commoner spelling it is most likely a typo of}, for the spellings that pass every test
    above. Spellings are compared trimmed and ignoring capitals; a rare one equally close to two common ones is left
    alone, since which it meant cannot be told."""
    text = series.dropna()
    text = text[text.map(lambda v: isinstance(v, str))]
    counts = text.value_counts()
    if counts.empty or len(counts) > TYPO_MAX_DISTINCT:
        return {}
    by_key: dict[str, int] = {}
    spelling_of: dict[str, str] = {}
    for spelling, count in counts.items():
        key = str(spelling).strip().casefold()
        by_key[key] = by_key.get(key, 0) + int(count)
        spelling_of.setdefault(key, str(spelling))  # the commonest raw spelling of each word
    common = [k for k, c in by_key.items() if len(k) >= TYPO_MIN_LENGTH and not any(ch.isdigit() for ch in k)]
    mapping: dict[str, str] = {}
    for rare, rare_count in by_key.items():
        if rare_count > TYPO_MAX_RARE or len(rare) < TYPO_MIN_LENGTH or any(ch.isdigit() for ch in rare):
            continue
        matches = [
            (d, k) for k in common
            if k != rare and by_key[k] >= TYPO_RATIO * rare_count and (d := _typo_distance(rare, k)) is not None
        ]
        if not matches:
            continue
        best = min(d for d, _ in matches)
        nearest = [k for d, k in matches if d == best]
        if len(nearest) != 1:
            continue
        target = spelling_of[nearest[0]]
        for spelling in counts.index:
            if str(spelling).strip().casefold() == rare:
                mapping[str(spelling)] = target
    return mapping


def _merge_typo_variants(df: pd.DataFrame, params: dict, learned: dict | None = None) -> pd.DataFrame:
    """Replaces each rare spelling that is almost certainly a typo of a much commoner one (`typo_variant_mapping`),
    and nothing else. Learned from the session's file and replayed as that table on new files, like
    `unify_case_variants`."""
    column = _require_column(df, params)
    mapping = learned["mapping"] if learned else typo_variant_mapping(df[column])
    out = df.copy()
    if mapping:
        out[column] = out[column].map(lambda value: mapping.get(value, value) if isinstance(value, str) else value)
    return out


def _trim_whitespace(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    column = _require_column(df, params)
    out = df.copy()
    out[column] = out[column].astype("string").str.strip()
    return out


def _standardize_dates(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Normalizes mixed date formats to one consistent output format, keeping the column as
    text so the rendered values stay exactly as specified (unlike cast_to_datetime, which
    hands formatting off to pandas' dtype repr)."""
    column = _require_column(df, params)
    fmt = params.get("format", "%Y-%m-%d")
    parsed = pd.to_datetime(df[column], errors="coerce", format="mixed")
    if parsed.notna().sum() == 0:
        raise OperationFailedError(f"No values in {column!r} could be read as dates.")
    _refuse_times_of_day(column, parsed)
    out = df.copy()
    out[column] = parsed.dt.strftime(fmt).where(parsed.notna(), None)
    return out


# --- outliers -----------------------------------------------------------------------------


def _iqr_bounds(series: pd.Series) -> tuple[float, float]:
    non_null = series.dropna()
    if len(non_null) < 4:
        raise OperationFailedError("Not enough values to compute an outlier range.")
    q1, q3 = non_null.quantile(0.25), non_null.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        raise OperationFailedError("All values are too similar to identify outliers.")
    return q1 - _OUTLIER_IQR_MULTIPLIER * iqr, q3 + _OUTLIER_IQR_MULTIPLIER * iqr


def _cap_outliers(df: pd.DataFrame, params: dict, learned: dict | None = None) -> pd.DataFrame:
    column = _require_column(df, params)
    numeric = _require_numeric(df, column)
    lower, upper = (learned["lower"], learned["upper"]) if learned else _iqr_bounds(numeric)
    out = df.copy()
    out[column] = numeric.clip(lower=lower, upper=upper)
    return out


def _drop_outlier_rows(df: pd.DataFrame, params: dict, learned: dict | None = None) -> pd.DataFrame:
    column = _require_column(df, params)
    numeric = _require_numeric(df, column)
    lower, upper = (learned["lower"], learned["upper"]) if learned else _iqr_bounds(numeric)
    keep = numeric.isna() | ((numeric >= lower) & (numeric <= upper))
    return df[keep].copy()


# --- structural ---------------------------------------------------------------------------


def _drop_column(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    column = _require_column(df, params)
    return df.drop(columns=[column]).copy()


def _rename_column(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    column = _require_column(df, params)
    new_name = str(params.get("new_name", "")).strip()
    if not new_name:
        raise OperationFailedError("rename_column requires a 'new_name' parameter.")
    if new_name in df.columns:
        raise OperationFailedError(f"A column named {new_name!r} already exists.")
    return df.rename(columns={column: new_name}).copy()


def _round_numeric(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    column = _require_column(df, params)
    numeric = _require_numeric(df, column)
    try:
        decimals = int(params.get("decimals", 0))
    except (TypeError, ValueError) as exc:
        raise OperationFailedError("'decimals' must be a whole number.") from exc
    out = df.copy()
    out[column] = numeric.round(decimals)
    return out


def _replace_values(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    column = _require_column(df, params)
    if "find" not in params:
        raise OperationFailedError("replace_values requires a 'find' parameter.")
    out = df.copy()
    out[column] = out[column].replace(params["find"], params.get("replace"))
    return out


# --- row filtering (the main thing free-form instructions ask for) -------------------------

_COMPARISONS = {
    "eq": lambda s, v: s == v,
    "ne": lambda s, v: s != v,
    "gt": lambda s, v: s > v,
    "gte": lambda s, v: s >= v,
    "lt": lambda s, v: s < v,
    "lte": lambda s, v: s <= v,
    "contains": lambda s, v: s.astype("string").str.contains(str(v), case=False, na=False),
    "not_contains": lambda s, v: ~s.astype("string").str.contains(str(v), case=False, na=False),
    "is_null": lambda s, _v: s.isna(),
    "not_null": lambda s, _v: s.notna(),
}


def _coerce_for_comparison(series: pd.Series, value):
    """Comparison values arrive as text. Compare numerically when the column is numeric so
    "age < 0" behaves like a number rather than a string comparison."""
    if pd.api.types.is_numeric_dtype(series):
        coerced = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.isna(coerced):
            raise OperationFailedError(
                f"{value!r} is not a number, but that column holds numbers."
            )
        return coerced
    return value


def _filter_rows(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Keeps or drops rows matching a comparison. `mode` is "keep" (default) or "drop"."""
    column = _require_column(df, params)
    comparison = str(params.get("comparison", "")).lower()
    if comparison not in _COMPARISONS:
        raise OperationFailedError(
            f"Unsupported comparison {comparison!r}; expected one of "
            f"{', '.join(sorted(_COMPARISONS))}."
        )

    series = df[column]
    value = params.get("value")
    if comparison not in {"is_null", "not_null"}:
        value = _coerce_for_comparison(series, value)

    mask = _COMPARISONS[comparison](series, value)
    mode = str(params.get("mode", "keep")).lower()
    if mode not in {"keep", "drop"}:
        raise OperationFailedError(f"Unsupported mode {mode!r}; expected 'keep' or 'drop'.")
    return df[mask if mode == "keep" else ~mask].copy()


OPERATIONS: dict[str, Operation] = {
    op.name: op
    for op in [
        Operation("fill_median", "Fill missing values with the column median", True, _fill_median),
        Operation("fill_mean", "Fill missing values with the column mean", True, _fill_mean),
        Operation("fill_mode", "Fill missing values with the most common value", True, _fill_mode),
        Operation("fill_constant", "Fill missing values with a fixed value", True, _fill_constant),
        Operation("drop_rows_with_nulls", "Drop rows where this column is empty", True, _drop_rows_with_nulls),
        Operation("drop_duplicate_rows", "Remove duplicate rows, keeping the first", False, _drop_duplicate_rows),
        Operation("cast_to_numeric", "Convert this column to numbers", True, _cast_to_numeric),
        Operation("cast_to_datetime", "Convert this column to real dates", True, _cast_to_datetime),
        Operation(
            "unify_case_variants",
            "Merge spellings that differ only in capitals into the most common one, leaving other values alone",
            True,
            _unify_case_variants,
        ),
        Operation(
            "merge_typo_variants",
            "Merge rare spellings that are almost certainly typos of a much commoner one, leaving other values alone",
            True,
            _merge_typo_variants,
        ),
        Operation("standardize_case", "Rewrite every value in one case (lower, upper or title)", True, _standardize_case),
        Operation("trim_whitespace", "Remove leading/trailing spaces", True, _trim_whitespace),
        Operation("standardize_dates", "Rewrite all dates in one consistent format", True, _standardize_dates),
        Operation("cap_outliers", "Clamp extreme values to the normal range", True, _cap_outliers),
        Operation("drop_outlier_rows", "Drop rows with extreme values", True, _drop_outlier_rows),
        Operation("drop_column", "Remove this column entirely", True, _drop_column),
        Operation("rename_column", "Rename this column", True, _rename_column),
        Operation("round_numeric", "Round numbers to a set number of decimals", True, _round_numeric),
        Operation("replace_values", "Replace one value with another", True, _replace_values),
        Operation("filter_rows", "Keep or drop rows matching a condition", True, _filter_rows),
    ]
}

# Operations that only make sense for free-form instructions -- the Explanation Agent picks
# fixes for *detected issues*, and none of these correspond to a detectable issue type.
# Kept out of that agent's catalog so it can't propose them for a profiling finding.
CONVERSATIONAL_ONLY = {"rename_column", "round_numeric", "replace_values", "filter_rows"}


def operation_catalog(include_conversational: bool = False) -> str:
    """Human-readable operation list, injected into a prompt so the model can only ever pick
    something that actually exists. The Explanation Agent gets the issue-fixing subset; the
    conversational path gets everything."""
    return "\n".join(
        f"- {op.name}: {op.description}"
        for op in OPERATIONS.values()
        if include_conversational or op.name not in CONVERSATIONAL_ONLY
    )


# Every parameter name an operation reads. Anything else in a proposed line is dropped (#114): a model's OPERATION line
# is written from uploaded data, and unknown keys used to ride along into the action log and the exported script.
KNOWN_PARAMETERS = frozenset(
    {"column", "columns", "value", "case", "format", "new_name", "decimals", "find", "replace", "comparison", "mode"}
)


def _literal(node: ast.expr):
    """A parameter's value: a literal, or a bare word taken as text (models sometimes leave strings unquoted).
    Anything else -- a call, an attribute, an expression -- is not a value and the line is refused."""
    if isinstance(node, ast.Name):
        return node.id
    value = ast.literal_eval(node)
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    # Text, as the parser has always returned it: the operations coerce what they need.
    return value if isinstance(value, str) else str(value)


def parse_operation(text: str) -> tuple[str, dict] | None:
    """Parses the Explanation Agent's OPERATION line, e.g.
    `fill_median(column="Salary")` -> ("fill_median", {"column": "Salary"}).

    Returns None if the line is absent, malformed, or names an operation not in the registry
    -- the caller treats that as "this card has no executable fix" rather than crashing.

    Parsed as a Python expression with `ast`, which reads it without running anything, rather than with a regular
    expression (#114): the regex cut a value at an escaped quote, so a column whose name holds a `"` got a truncated
    name, and a file can choose its column names. Only keyword arguments with literal values are accepted, and only
    parameter names an operation reads (`KNOWN_PARAMETERS`)."""
    if not text or not text.strip():
        return None
    line = text.strip().splitlines()[0].strip()
    try:
        node = ast.parse(line, mode="eval").body
    except SyntaxError:
        return None

    if isinstance(node, ast.Name):
        name, keywords = node.id, []
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.args:
        name, keywords = node.func.id, node.keywords
    else:
        return None
    if name not in OPERATIONS:
        logger.warning("LLM proposed unknown operation %r; ignoring", name)
        return None

    params: dict = {}
    for keyword in keywords:
        if keyword.arg is None:  # **something
            return None
        try:
            value = _literal(keyword.value)
        except (ValueError, TypeError, SyntaxError):
            return None
        if keyword.arg not in KNOWN_PARAMETERS:
            logger.warning("Dropped unknown parameter %r from a proposed %s", keyword.arg, name)
            continue
        params[keyword.arg] = value
    return name, params


# Operations whose effect depends on a statistic read from the data they are applied to.
LEARNED_OPERATIONS = frozenset(
    {"fill_median", "fill_mean", "fill_mode", "cap_outliers", "drop_outlier_rows", "unify_case_variants",
     "merge_typo_variants"}
)


def _plain(value):
    """numpy scalars -> Python ones, so a learned value survives JSON and repr()."""
    return value.item() if hasattr(value, "item") else value


def learn(df: pd.DataFrame, name: str, params: dict) -> dict | None:
    """What a data-dependent operation reads from the data it is applied to, or None.

    `fill_median` on January's file fills with January's median. Replayed on February's file
    it must fill with January's median too -- the model learned from rows filled that way,
    and filling February's gaps with February's own median quietly cleans the new rows
    differently from the rows the model was trained on. Same for the mode and for the
    outlier limits. So replay reads these once, from the session's own data at the point the
    step ran, and hands them back through `apply_operation(..., learned=)`.

    A separate argument rather than a parameter on purpose: parameters arrive from the LLM
    and from chat instructions, and neither should be able to supply a "learned" value.
    """
    if name not in LEARNED_OPERATIONS:
        return None
    column = _require_column(df, params)
    if name in ("fill_median", "fill_mean"):
        numeric = _require_numeric(df, column)
        value = numeric.median() if name == "fill_median" else numeric.mean()
        return {"fill_value": _plain(value)}
    if name == "fill_mode":
        return {"fill_value": _plain(_mode_of(df, column))}
    if name == "unify_case_variants":
        # The session's own spellings: a new file's "Plus" becomes the "plus" the model was trained on, whichever is
        # commoner in the new file. A spelling the session never had stays as it is (validation names it as unseen).
        return {"mapping": case_variant_mapping(df[column])}
    if name == "merge_typo_variants":
        return {"mapping": typo_variant_mapping(df[column])}
    lower, upper = _iqr_bounds(_require_numeric(df, column))
    return {"lower": _plain(lower), "upper": _plain(upper)}


def apply_operation(
    df: pd.DataFrame, name: str, params: dict, learned: dict | None = None
) -> tuple[pd.DataFrame, dict, dict]:
    """Runs one whitelisted operation. Returns (new_df, before_stats, after_stats).

    `learned` replaces the statistic a data-dependent operation would otherwise read from
    `df` -- see `learn`. Ignored by every other operation."""
    operation = OPERATIONS.get(name)
    if operation is None:
        raise UnknownOperationError(name)

    column = params.get("column")
    before = compute_stats(df, column)
    if learned and name in LEARNED_OPERATIONS:
        result = operation.apply(df, params, learned=learned)
    else:
        result = operation.apply(df, params)
    after = compute_stats(result, column)
    return result, before, after
