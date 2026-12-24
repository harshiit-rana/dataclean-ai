"""The data health score (#157): every share is exact and traceable to the cells behind it."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import data_health

SAMPLE = Path(__file__).resolve().parents[3] / "samples" / "subscription_churn.csv"


def dimension(report: dict, key: str) -> dict:
    return next(d for d in report["dimensions"] if d["key"] == key)


def test_a_clean_file_scores_full_marks_on_everything_measured():
    frame = pd.DataFrame({"id": [1, 2, 3], "plan": ["basic", "basic", "pro"], "joined": ["2024-01-01", "2024-02-01", "2024-03-01"]})
    report = data_health.assess(frame)
    assert [d["score"] for d in report["dimensions"]] == [100.0, 100.0, 100.0, 100.0]
    assert report["score"] == 100.0


def test_completeness_is_filled_cells_over_all_cells():
    frame = pd.DataFrame({"a": [1, None, 3, None], "b": ["x", "y", "z", "w"]})
    completeness = dimension(data_health.assess(frame), "completeness")
    assert (completeness["passing"], completeness["checked"]) == (6, 8)
    assert completeness["score"] == 75.0
    assert completeness["columns"] == [{"column": "a", "failing": 2, "checked": 4}]


def test_uniqueness_counts_copies_after_the_first():
    frame = pd.DataFrame({"a": [1, 1, 1, 2], "b": ["x", "x", "x", "y"]})
    uniqueness = dimension(data_health.assess(frame), "uniqueness")
    assert (uniqueness["passing"], uniqueness["checked"]) == (2, 4)
    assert uniqueness["columns"] == [{"column": "(whole rows)", "failing": 2, "checked": 4}]


def test_validity_counts_values_that_do_not_read_as_the_columns_type():
    ages = [str(n) for n in range(20, 38)] + ["unknown", "n/a"]  # 18 of 20 numbers: 90%, so a number column
    frame = pd.DataFrame({"age": ages, "notes": ["free text"] * 19 + ["more"]})
    report = data_health.assess(frame)
    validity = dimension(report, "validity")
    assert validity["columns"] == [{"column": "age", "failing": 2, "checked": 20}]
    assert (validity["passing"], validity["checked"]) == (18, 20)
    # A free-text column has no type to check against: said, not counted as valid.
    assert "notes" in validity["note"]


def test_a_column_below_the_type_bar_is_not_judged_by_a_type_it_does_not_have():
    frame = pd.DataFrame({"code": ["1", "2", "A7", "B9"]})  # half numbers: no single type
    validity = dimension(data_health.assess(frame), "validity")
    assert validity["checked"] == 0 and validity["score"] is None


def test_consistency_flags_padding_and_minority_spellings():
    frame = pd.DataFrame({"plan": ["basic", "basic", "basic", " basic ", "Basic", "pro", "pro"]})
    consistency = dimension(data_health.assess(frame), "consistency")
    # " basic " (spaces) and "Basic" (a rarer spelling of "basic") are the two that differ from the column's way.
    assert consistency["columns"] == [{"column": "plan", "failing": 2, "checked": 7}]


def test_consistency_in_a_date_column_is_the_commonest_format():
    frame = pd.DataFrame({"joined": ["2024-01-05", "2024-02-07", "2024-03-09", "03/04/2024"]})
    consistency = dimension(data_health.assess(frame), "consistency")
    assert consistency["columns"] == [{"column": "joined", "failing": 1, "checked": 4}]


def test_the_overall_score_is_the_plain_mean_of_what_was_measured():
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": [1.0, 2.0]})  # no text: consistency not measured
    report = data_health.assess(frame)
    scores = [d["score"] for d in report["dimensions"]]
    assert scores[3] is None
    assert report["score"] == pytest.approx(round((75.0 + 100.0 + 100.0) / 3, 1))


def test_an_empty_frame_scores_nothing_rather_than_full_marks():
    report = data_health.assess(pd.DataFrame())
    assert report["score"] is None


def test_the_churn_sample_shows_its_known_problems():
    report = data_health.assess(pd.read_csv(SAMPLE))
    consistency = dimension(report, "consistency")
    assert any(c["column"] == "plan" for c in consistency["columns"])  # ' basic ', 'Basic', 'BASIC'
    assert 0 < report["score"] < 100


def test_the_route_scores_the_file_and_after_cleaning_the_original_too(tmp_path):
    client = TestClient(app)
    upload = client.post("/api/upload", files={"file": ("p.csv", io.BytesIO(b"a,b\n1,x\n1,x\n,y\n"), "text/csv")})
    session_id = upload.json()["session_id"]
    headers = {"X-Session-Token": upload.json()["session_token"]}
    body = client.get(f"/api/quality/{session_id}", headers=headers).json()
    assert body["original"] is None and body["current"]["rows"] == 3
    from app.config import get_settings
    from app.services.session_store import session_dir

    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_csv(session_dir(get_settings().upload_dir, session_id) / "cleaned.csv", index=False)
    body = client.get(f"/api/quality/{session_id}", headers=headers).json()
    assert body["current"]["score"] == 100.0 and body["original"]["score"] < 100.0


def test_a_padded_spelling_never_becomes_the_columns_way_even_when_commonest():
    # " basic " is the commonest raw value, but trimmed, "basic" (3) beats "Basic" (2).
    frame = pd.DataFrame({"plan": [" basic "] * 3 + ["Basic"] * 2 + ["basic"] * 0})
    consistency = dimension(data_health.assess(frame), "consistency")
    # all three padded values fail for their spaces, the two "Basic" are the rarer spelling
    assert consistency["columns"][0]["failing"] == 5
    frame = pd.DataFrame({"plan": [" basic "] * 3 + ["basic"] * 1 + ["Basic"] * 2})
    consistency = dimension(data_health.assess(frame), "consistency")
    # trimmed: "basic" x4 is the way; the 3 padded fail for spaces and the 2 "Basic" for spelling
    assert consistency["columns"][0]["failing"] == 5
