"""Comparing two versions of a file (#167)."""

from __future__ import annotations

import io

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.services import file_compare


def old() -> pd.DataFrame:
    return pd.DataFrame({"id": [f"C{n:02d}" for n in range(12)], "plan": ["a"] * 12, "spend": [float(n) for n in range(12)]})


def new() -> pd.DataFrame:
    frame = old().iloc[1:].copy()  # C00 removed
    frame.loc[3, "plan"] = "b"  # C03 changed
    frame.loc[5, "spend"] = 5  # 5.0 written as 5: not a change
    frame = pd.concat([frame, pd.DataFrame({"id": ["C99"], "plan": ["a"], "spend": [1.0]})])  # C99 added
    return frame.assign(region="north")


def test_rows_are_matched_on_the_identifier_and_only_real_changes_count():
    report = file_compare.compare(old(), new())
    assert report["key"] == "id"
    assert (report["only_old"], report["only_new"], report["changed"]) == (1, 1, 1)
    assert report["only_old_keys"] == ["C00"] and report["only_new_keys"] == ["C99"]
    assert report["changes_by_column"] == [{"column": "plan", "changed": 1}]
    assert report["examples"] == [{"key": "C03", "column": "plan", "old": "a", "new": "b"}]
    assert report["columns_added"] == ["region"] and report["columns_removed"] == []


def test_a_key_that_repeats_is_refused_and_whole_rows_are_compared():
    report = file_compare.compare(old(), new(), key="plan")
    assert report["key"] is None and "cannot match rows" in report["key_refused"]
    assert report["matched_on"] == "whole rows" and report["changed"] is None
    assert report["only_old"] == 2 and report["only_new"] == 2  # C00 and C03 as was; C03 as now and C99


def test_the_route():
    client = TestClient(app)
    a, b = io.StringIO(), io.StringIO()
    old().to_csv(a, index=False)
    new().to_csv(b, index=False)
    up = client.post("/api/upload", files={"file": ("o.csv", io.BytesIO(a.getvalue().encode()), "text/csv")}).json()
    report = client.post(
        f"/api/compare/{up['session_id']}", headers={"X-Session-Token": up["session_token"]},
        files={"file": ("n.csv", io.BytesIO(b.getvalue().encode()), "text/csv")},
    ).json()
    assert report["changed"] == 1 and report["against"] == "original"
