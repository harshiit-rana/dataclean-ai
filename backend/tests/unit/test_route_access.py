"""Every API route checks who is asking (#154).

With accounts on, a session's data must be reachable only by its owner. The check is attached at the router for
session routes and by a dependency on the rest, so the danger is a route added later that has neither. This test
calls every route in the app's own API description, signed out and as a stranger, against a real session that
someone else owns, and fails on any that answers with anything but "sign in" or "not found". Routes that must
work signed out are listed below; adding one is a decision, so write down why next to it.

Behavioural rather than walking `app.routes`: FastAPI wraps included routers in private types that change between
versions, and a walk that finds no routes passes without checking anything.
"""

from __future__ import annotations

import io
import re

import pytest
from fastapi.testclient import TestClient

from app.api import auth
from app.config import get_settings
from app.main import app

CSRF = {"X-Requested-With": "dataclean"}

# Signed out by necessity: you cannot sign in while signed in, and an emailed link is opened without a session.
PUBLIC = {
    ("get", "/api/auth/config"),  # what the sign-in page needs before anyone is signed in
    ("post", "/api/auth/register"),
    ("post", "/api/auth/login"),
    ("post", "/api/auth/logout"),  # ends whatever sign-in the cookie names; harmless without one
    ("post", "/api/auth/forgot"),  # answers the same whoever asks
    ("post", "/api/auth/reset"),  # the emailed token is the credential
    ("post", "/api/auth/verify"),  # the emailed token is the credential
}


@pytest.fixture(autouse=True)
def accounts_on(monkeypatch):
    monkeypatch.setenv("ACCOUNTS_REQUIRED", "true")
    get_settings.cache_clear()
    auth.reset_attempts()
    yield
    get_settings.cache_clear()


def _operations():
    # Fresh each time, and without the throwaway routes other test files add to the shared app (`/api/_test_*`, e.g.
    # test_request_ids.py's deliberately crashing one): they are not part of the product.
    app.openapi_schema = None
    for path, item in app.openapi()["paths"].items():
        if path.startswith("/api/") and not path.startswith("/api/_test_"):
            for method in item:
                yield method, path


def _fill(path: str, session_id: str) -> str:
    path = path.replace("{session_id}", session_id)
    return re.sub(r"\{[^}]+\}", "x1", path)


def _owned_session() -> str:
    owner = TestClient(app, headers=CSRF)
    owner.post("/api/auth/register", json={"email": "owner@example.test", "password": "owner password 1"})
    csv = b"id,age,churned\n1,30,yes\n2,40,no\n"
    return owner.post("/api/upload", files={"file": ("a.csv", io.BytesIO(csv), "text/csv")}).json()["session_id"]


def test_test_only_routes_are_left_out():
    def broken():
        raise RuntimeError("must not be called")

    app.router.add_api_route("/api/_test_route_access", broken)
    try:
        assert all(not path.startswith("/api/_test_") for _, path in _operations())
    finally:
        app.router.routes[:] = [r for r in app.router.routes if getattr(r, "path", "") != "/api/_test_route_access"]
        app.openapi_schema = None


def test_the_api_description_lists_the_routes_this_test_relies_on():
    operations = set(_operations())
    assert PUBLIC <= operations
    assert ("post", "/api/upload") in operations and ("get", "/api/projects") in operations
    assert sum("{session_id}" in path for _, path in operations) > 40


def test_signed_out_callers_get_only_sign_in_or_not_found():
    session_id = _owned_session()
    anonymous = TestClient(app, headers=CSRF)
    leaks = []
    for method, path in _operations():
        if (method, path) in PUBLIC:
            continue
        response = anonymous.request(method.upper(), _fill(path, session_id), json={})
        if response.status_code not in (401, 404):
            leaks.append(f"{method.upper()} {path} -> {response.status_code}")
    assert leaks == []


def test_a_signed_in_stranger_cannot_reach_another_users_session():
    session_id = _owned_session()
    stranger = TestClient(app, headers=CSRF)
    stranger.post("/api/auth/register", json={"email": "eve@example.test", "password": "eve password 12"})
    leaks = []
    for method, path in _operations():
        if "{session_id}" not in path:
            continue
        response = stranger.request(method.upper(), _fill(path, session_id), json={})
        if response.status_code != 404:
            leaks.append(f"{method.upper()} {path} -> {response.status_code}")
    assert leaks == []
