"""Cleaning recipes (#168): a session's steps saved by name and run on a new file, per account."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api import auth
from app.config import get_settings
from app.main import app

CSRF = {"X-Requested-With": "dataclean"}
CSV = b"id,spend,plan\n1,10,basic\n2,,pro\n3,30,basic\n4,40,\n"
LOG = [
    {"action_id": "a1", "operation": "fill_median", "column_name": "spend", "operation_params": {"column": "spend"},
     "status": "applied", "source": "suggestion_card"},
    {"action_id": "a2", "operation": "drop_rows_with_nulls", "column_name": "plan", "operation_params": {"column": "plan"},
     "status": "applied", "source": "suggestion_card"},
]


class FakeGraph:
    def __init__(self, log):
        self.log = log

    async def aget_state(self, config):
        return SimpleNamespace(values={"action_log": self.log})


@pytest.fixture(autouse=True)
def accounts_on(monkeypatch):
    monkeypatch.setenv("ACCOUNTS_REQUIRED", "true")
    get_settings.cache_clear()
    auth.reset_attempts()
    had, previous = hasattr(app.state, "graph"), getattr(app.state, "graph", None)
    app.state.graph = FakeGraph(LOG)
    yield
    if had:
        app.state.graph = previous
    else:
        del app.state.graph
    get_settings.cache_clear()


def user(email="ana@example.test") -> TestClient:
    c = TestClient(app, headers=CSRF)
    c.post("/api/auth/register", json={"email": email, "password": "a long password 1"})
    return c


def session_of(c: TestClient) -> str:
    return c.post("/api/upload", files={"file": ("s.csv", io.BytesIO(CSV), "text/csv")}).json()["session_id"]


def test_save_list_run_and_delete():
    ana = user()
    saved = ana.post("/api/recipes", json={"session_id": session_of(ana), "name": "Monthly clean"})
    assert saved.status_code == 201, saved.text
    recipe = saved.json()["recipe"]
    assert [s["operation"] for s in recipe["steps"]] == ["fill_median", "drop_rows_with_nulls"]
    # The median is the session's (30 from 10, 30, 40), frozen with the step, not the new file's.
    assert recipe["steps"][0]["learned"] == {"fill_value": 30.0}
    assert [r["name"] for r in ana.get("/api/recipes").json()["recipes"]] == ["Monthly clean"]

    new = b"id,spend,plan\n9,,basic\n8,100,\n7,200,pro\n"
    ran = ana.post(f"/api/recipes/{recipe['id']}/run", files={"file": ("n.csv", io.BytesIO(new), "text/csv")}).json()
    assert ran["rows_in"] == 3 and ran["rows_out"] == 2 and ran["dropped_count"] == 1
    assert ran["dropped"][0]["row"] == 3  # spreadsheet row of the dropped one
    assert ran["cleaned_csv"].splitlines()[1] == "9,30.0,basic"

    assert ana.delete(f"/api/recipes/{recipe['id']}").status_code == 200
    assert ana.get("/api/recipes").json()["recipes"] == []


def test_a_recipe_is_only_its_owners():
    ana, eve = user(), user("eve@example.test")
    recipe = ana.post("/api/recipes", json={"session_id": session_of(ana), "name": "Mine"}).json()["recipe"]
    assert eve.get("/api/recipes").json()["recipes"] == []
    run = eve.post(f"/api/recipes/{recipe['id']}/run", files={"file": ("n.csv", io.BytesIO(CSV), "text/csv")})
    assert run.status_code == 404
    assert eve.delete(f"/api/recipes/{recipe['id']}").status_code == 404
    # Nor can a recipe be made from someone else's session.
    assert eve.post("/api/recipes", json={"session_id": session_of(ana), "name": "Theirs"}).status_code == 404


def test_a_session_with_no_applied_steps_cannot_be_saved():
    app.state.graph = FakeGraph([])
    ana = user()
    refused = ana.post("/api/recipes", json={"session_id": session_of(ana), "name": "Empty"})
    assert refused.status_code == 400 and refused.json()["code"] == "no_steps"


def test_recipes_go_with_the_account():
    ana = user()
    ana.post("/api/recipes", json={"session_id": session_of(ana), "name": "Mine"})
    from app.services import accounts

    me = ana.get("/api/auth/me").json()["user"]
    ana.request("DELETE", "/api/auth/account", json={"password": "a long password 1"})
    assert accounts.recipes_of(get_settings().data_dir, me["id"]) == []


def test_the_cleaned_file_is_safe_to_open_in_a_spreadsheet():
    ana = user()
    recipe = ana.post("/api/recipes", json={"session_id": session_of(ana), "name": "R"}).json()["recipe"]
    hostile = b"id,spend,plan\n1,10,=HYPERLINK(1)\n"
    ran = ana.post(f"/api/recipes/{recipe['id']}/run", files={"file": ("h.csv", io.BytesIO(hostile), "text/csv")}).json()
    assert "'=HYPERLINK(1)" in ran["cleaned_csv"]  # #112: a spreadsheet will not run it
