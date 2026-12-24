"""The data dictionary (#166)."""

from __future__ import annotations

import io

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.services import data_dictionary


def frame() -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": [f"C{n:03d}" for n in range(30)],
        "email": [f"p{n}@example.com" for n in range(30)],
        "plan": ["basic", "pro", "plus"] * 10,
        "spend": [float(n) for n in range(30)],
        "note": ["=SUM(A1)"] + [None] * 29,
    })


def test_every_column_is_described_with_what_cleaning_did():
    log = [
        {"status": "applied", "operation": "fill_median", "column_name": "spend"},
        {"status": "rejected", "operation": "drop_column", "column_name": "note"},
        {"status": "applied", "operation": "drop_duplicate_rows", "column_name": "DATASET"},
    ]
    d = data_dictionary.build(frame(), action_log=log, file_name="c.csv", target="plan")
    by = {e["column"]: e for e in d["entries"]}
    assert by["customer_id"]["meaning"].startswith("An identifier")
    assert by["email"]["personal"] == "Email addresses"
    assert "the column being predicted" in by["plan"]["meaning"] and "basic (10)" in by["plan"]["summary"]
    assert by["spend"]["summary"].startswith("0 to 29") and by["spend"]["cleaning"] != ""
    assert by["note"]["cleaning"] == ""  # a rejected step did nothing
    assert by["note"]["filled"] == "3.3%"
    assert d["whole_file_steps"] and len(d["entries"]) == 5


def test_the_downloads_are_safe_and_complete():
    d = data_dictionary.build(frame())
    text = data_dictionary.as_csv(d)
    assert text.splitlines()[0] == ",".join(data_dictionary.FIELDS)
    crafted = {**d, "entries": [{**d["entries"][0], "summary": "=HYPERLINK(1)"}]}
    assert "'=HYPERLINK(1)" in data_dictionary.as_csv(crafted)  # a spreadsheet will not run it (#112)
    md = data_dictionary.as_markdown(d)
    assert md.count("\n| ") >= 6 and "| customer_id |" in md


def test_the_route_serves_json_markdown_and_csv():
    client = TestClient(app)
    buffer = io.StringIO()
    frame().to_csv(buffer, index=False)
    up = client.post("/api/upload", files={"file": ("c.csv", io.BytesIO(buffer.getvalue().encode()), "text/csv")}).json()
    headers = {"X-Session-Token": up["session_token"]}
    body = client.get(f"/api/dictionary/{up['session_id']}", headers=headers).json()
    assert [e["column"] for e in body["entries"]] == list(frame().columns)
    md = client.get(f"/api/dictionary/{up['session_id']}", params={"format": "md"}, headers=headers)
    assert md.headers["content-disposition"].endswith('data-dictionary.md"') and "# Data dictionary: c.csv" in md.text
    csv = client.get(f"/api/dictionary/{up['session_id']}", params={"format": "csv"}, headers=headers)
    assert csv.text.startswith("column,meaning")
