"""A data dictionary: every column of the file, described (#166).

What a person handing the cleaned file to someone else would write by hand: for each column its suspected meaning,
its type, how much of it is filled, how many distinct values it has, its range or commonest values, whether it looks
personal, and what cleaning did to it. Built from what the app already knows -- the column profiles, the
sensitive-data scan and the action log -- so it agrees with the rest of the app. Deterministic; no LLM.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

import pandas as pd

from app.services import column_profiles, sensitive_data
from app.services.audit_report import _OPERATION_LABELS as OPERATION_LABELS

FIELDS = ["column", "meaning", "type", "filled", "distinct", "summary", "personal", "cleaning"]


def _summary(profile: dict) -> str:
    numbers = profile.get("numbers")
    if numbers:
        return f"{numbers['min']:g} to {numbers['max']:g}, median {numbers['median']:g}"
    top = profile.get("top_values") or []
    if top and profile.get("meaning") not in {"identifier", "text", "email", "name", "address", "phone"}:
        shown = ", ".join(f"{t['value']} ({t['count']:,})" for t in top[:5])
        return shown + (", ..." if len(top) > 5 or profile.get("other_values") else "")
    lengths = profile.get("lengths")
    if lengths:
        return f"text, {lengths['min']} to {lengths['max']} characters"
    return ""


def _steps(action_log: list[dict] | None) -> dict[str, list[str]]:
    """Applied steps by column, in order, in plain words. A whole-file step is listed under every column it touched."""
    by_column: dict[str, list[str]] = {}
    for action in action_log or []:
        if action.get("status") != "applied":
            continue
        label = OPERATION_LABELS.get(action.get("operation", ""), action.get("operation", ""))
        column = action.get("column_name") or ""
        by_column.setdefault(column, []).append(label)
    return by_column


def build(df: pd.DataFrame, *, action_log: list[dict] | None = None, file_name: str = "",
          target: str | None = None) -> dict:
    personal = {f.column: f.as_dict()["label"] for f in sensitive_data.scan(df)}
    steps = _steps(action_log)
    whole_file = [s for key, items in steps.items() if key in ("", "DATASET") for s in items]
    rows = []
    for column in df.columns:
        profile = column_profiles.profile(df, column)
        filled = profile["filled"] / profile["rows"] if profile["rows"] else 0.0
        rows.append({
            "column": str(column),
            "meaning": profile["meaning_label"] + (" (the column being predicted)" if target and str(column) == target else ""),
            "type": profile["dtype"],
            "filled": f"{filled:.1%}",
            "distinct": f"{profile['distinct']:,}",
            "summary": _summary(profile),
            "personal": personal.get(str(column), ""),
            "cleaning": "; ".join(steps.get(str(column), [])),
        })
    return {
        "file_name": file_name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "whole_file_steps": whole_file,
        "entries": rows,
    }


def as_csv(dictionary: dict) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for entry in dictionary["entries"]:
        # Spreadsheet-safe: a cell starting with = + - @ would run as a formula (#112).
        writer.writerow({k: ("'" + v if isinstance(v, str) and v[:1] in "=+-@" else v) for k, v in entry.items()})
    return out.getvalue()


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def as_markdown(dictionary: dict) -> str:
    lines = [
        f"# Data dictionary{': ' + dictionary['file_name'] if dictionary['file_name'] else ''}",
        "",
        f"{dictionary['rows']:,} rows, {dictionary['columns']} columns. Generated {dictionary['generated_at']} by "
        "DataClean AI from the file as it stands. Meanings are the app's guess from the values and the names.",
        "",
    ]
    if dictionary["whole_file_steps"]:
        lines += ["Steps applied to the whole file: " + "; ".join(dictionary["whole_file_steps"]) + ".", ""]
    lines += [
        "| Column | Meaning | Type | Filled | Distinct | Values | Personal | Cleaning |",
        "|---|---|---|---:|---:|---|---|---|",
    ]
    for e in dictionary["entries"]:
        lines.append("| " + " | ".join(_cell(e[k]) for k in FIELDS) + " |")
    return "\n".join(lines) + "\n"
