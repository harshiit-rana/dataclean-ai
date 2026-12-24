"""Column profiles (#158): suspected meaning, values, spread and gaps, over the whole file."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import column_profiles

SAMPLE = Path(__file__).resolve().parents[3] / "samples" / "subscription_churn.csv"
ROWS = 200


def meaning_of(values, name="column") -> str:
    series = pd.Series(values)
    return column_profiles.meaning(series, name, len(series))[0]


@pytest.mark.parametrize(
    "values,name,expected",
    [
        ([f"C{n:05d}" for n in range(ROWS)], "customer_id", "identifier"),
        (list(range(1000, 1000 + ROWS)), "order_no", "identifier"),
        (["yes", "no"] * (ROWS // 2), "active", "boolean"),
        ([f"https://example.com/p/{n}" for n in range(ROWS)], "link", "url"),
        ([f"{n % 100}%" for n in range(ROWS)], "discount", "percentage"),
        ([f"${n}.99" for n in range(ROWS)], "price", "currency"),
        (list(np.linspace(0.5, 99.5, ROWS)), "spend", "number"),
        ([f"2024-01-{(n % 28) + 1:02d}" for n in range(ROWS)], "joined", "date"),
        (["basic", "pro", "plus"] * 66 + ["basic", "pro"], "plan", "category"),
        ([f"Customer said the delivery was late, ticket {n}" for n in range(ROWS)], "notes", "text"),
        ([None] * 5, "blank", "empty"),
    ],
)
def test_suspected_meaning(values, name, expected):
    assert meaning_of(values, name) == expected


def test_a_number_column_gets_its_spread_and_a_histogram():
    frame = pd.DataFrame({"spend": [10.0, 20.0, 30.0, 40.0, None]})
    profile = column_profiles.profile(frame, "spend")
    assert (profile["filled"], profile["missing"], profile["distinct"]) == (4, 1, 4)
    assert profile["numbers"]["median"] == 25.0 and profile["numbers"]["min"] == 10.0
    assert sum(b["count"] for b in profile["histogram"]) == 4


def test_top_values_count_the_whole_file_not_a_preview():
    frame = pd.DataFrame({"plan": ["basic"] * 150 + ["pro"] * 50})
    profile = column_profiles.profile(frame, "plan")
    assert profile["top_values"] == [{"value": "basic", "count": 150}, {"value": "pro", "count": 50}]


def test_gaps_in_one_stretch_of_the_file_are_called_out():
    values = [1.0] * 100
    values[90:100] = [None] * 10  # all missing in the last tenth
    profile = column_profiles.profile(pd.DataFrame({"x": values}), "x")
    assert profile["gaps_clustered"] is True
    assert profile["gaps_by_position"][-1] == {"from_row": 91, "to_row": 100, "missing": 10, "rows": 10}
    spread = [None if i % 10 == 0 else 1.0 for i in range(100)]
    assert column_profiles.profile(pd.DataFrame({"x": spread}), "x")["gaps_clustered"] is False


def test_the_churn_sample():
    frame = pd.read_csv(SAMPLE)
    meanings = {c["column"]: c["meaning"] for c in column_profiles.overview(frame)}
    assert meanings["email"] == "email"
    assert meanings["customer_id"] == "identifier"
    assert meanings["first_name"] == "name"
    assert meanings["monthly_spend"] == "number"
    assert meanings["plan"] == "category"


def test_the_routes(tmp_path):
    client = TestClient(app)
    csv = b"id,plan,spend\n1,basic,10\n2,pro,\n3,basic,30\n"
    upload = client.post("/api/upload", files={"file": ("p.csv", io.BytesIO(csv), "text/csv")}).json()
    headers = {"X-Session-Token": upload["session_token"]}
    listed = client.get(f"/api/columns/{upload['session_id']}", headers=headers).json()
    assert [c["column"] for c in listed["columns"]] == ["id", "plan", "spend"]
    profile = client.get(f"/api/columns/{upload['session_id']}/profile", params={"column": "spend"}, headers=headers).json()
    assert profile["missing"] == 1
    missing = client.get(f"/api/columns/{upload['session_id']}/profile", params={"column": "nope"}, headers=headers)
    assert missing.status_code == 404 and missing.json()["code"] == "no_such_column"


def test_nearly_distinct_whole_numbers_are_not_ids_unless_named_so():
    incomes = list(range(30_000, 30_000 + ROWS * 37, 37))
    assert meaning_of(incomes, "income") == "number"
    assert meaning_of(incomes, "account_id") == "identifier"
