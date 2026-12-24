"""Data contracts (#162): what a good file looks like, and new files checked against it."""

from __future__ import annotations

import io

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.services import business_rules, contracts


def good() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [f"C{n:03d}" for n in range(20)],
        "plan": ["basic", "pro"] * 10,
        "spend": [10.0 + n for n in range(20)],
        "joined": [f"2024-01-{n + 1:02d}" for n in range(20)],
        "note": [None if n % 4 == 0 else "x" for n in range(20)],
    })


def line(report, expectation, column=None):
    return next(item for item in report["lines"] if item["expectation"] == expectation and item["column"] == column)


class TestBuilding:
    def test_it_records_what_each_column_was(self):
        contract = contracts.build(good())
        by_name = {c["name"]: c for c in contract["columns"]}
        assert by_name["id"]["unique"] is True and by_name["id"]["required"] is True
        assert by_name["plan"]["allowed"] == ["basic", "pro"]
        assert (by_name["spend"]["type"], by_name["spend"]["minimum"], by_name["spend"]["maximum"]) == ("number", 10.0, 29.0)
        assert by_name["joined"]["type"] == "date" and by_name["joined"]["earliest"] == "2024-01-01"
        assert by_name["note"]["required"] is False and by_name["note"]["missing_share"] == 0.25
        assert contract["reference_rows"] == 20


class TestChecking:
    def test_the_same_file_passes_everything(self):
        report = contracts.check(contracts.build(good()), good())
        assert report["passed"] is True and report["counts"]["fail"] == 0 and report["counts"]["warn"] == 0

    def test_what_breaks_outright_fails_with_rows(self):
        bad = good()
        bad.loc[3, "id"] = bad.loc[2, "id"]  # repeated id
        bad.loc[5, "spend"] = "n/a"  # not a number
        bad.loc[7, "plan"] = None  # a blank where there were none
        report = contracts.check(contracts.build(good()), bad)
        assert report["passed"] is False
        assert line(report, "unique", "id")["status"] == "fail" and line(report, "unique", "id")["example_rows"] == [4, 5]
        assert line(report, "type", "spend")["status"] == "fail" and line(report, "type", "spend")["example_rows"] == [7]
        assert line(report, "required", "plan")["status"] == "fail" and line(report, "required", "plan")["rows"] == 1

    def test_what_moved_but_may_be_fine_warns(self):
        moved = good()
        moved.loc[0, "spend"] = 500.0  # outside the range seen
        moved.loc[1, "plan"] = "enterprise"  # a category never seen
        moved["note"] = None  # far more blanks
        report = contracts.check(contracts.build(good()), moved)
        assert report["passed"] is True  # warnings, not failures
        assert line(report, "range", "spend")["status"] == "warn"
        assert "'enterprise'" in line(report, "allowed", "plan")["detail"]
        assert line(report, "missing_share", "note")["status"] == "warn"

    def test_a_missing_column_fails_and_a_new_one_is_named(self):
        changed = good().drop(columns=["joined"]).assign(extra=1)
        report = contracts.check(contracts.build(good()), changed)
        assert line(report, "present", "joined")["status"] == "fail"
        assert report["new_columns"] == ["extra"]

    def test_the_sessions_rules_are_checked_too(self):
        rule = business_rules.Rule(kind="range", column="spend", minimum=0, maximum=100)
        contract = contracts.build(good(), rules=[rule])
        broken = good()
        broken.loc[0, "spend"] = -5.0
        report = contracts.check(contract, broken)
        rule_lines = [item for item in report["lines"] if item["expectation"] == "rule"]
        assert rule_lines and rule_lines[0]["status"] == "fail" and report["passed"] is False


def test_the_routes_save_return_and_check():
    client = TestClient(app)
    buffer = io.StringIO()
    good().to_csv(buffer, index=False)
    upload = client.post("/api/upload", files={"file": ("g.csv", io.BytesIO(buffer.getvalue().encode()), "text/csv")}).json()
    sid, headers = upload["session_id"], {"X-Session-Token": upload["session_token"]}
    assert client.get(f"/api/contract/{sid}", headers=headers).json()["code"] == "no_contract"
    saved = client.post(f"/api/contract/{sid}", headers=headers).json()
    assert [c["name"] for c in saved["columns"]] == list(good().columns)
    assert client.get(f"/api/contract/{sid}", headers=headers).json()["columns"] == saved["columns"]
    bad = good()
    bad.loc[0, "spend"] = "oops"
    out = io.StringIO()
    bad.to_csv(out, index=False)
    report = client.post(
        f"/api/contract/{sid}/check", headers=headers, files={"file": ("new.csv", io.BytesIO(out.getvalue().encode()), "text/csv")}
    ).json()
    assert report["passed"] is False and report["file_name"] == "new.csv"
