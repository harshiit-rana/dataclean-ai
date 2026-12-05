"""Accounts (#154, docs/decisions/0005-accounts.md): sign-up, sign-in, ownership of sessions, the cookie and CSRF
guards, password change and reset, email links, and deleting an account.

The rest of the suite runs with accounts off (conftest.py); these tests turn them on, which is how every real setup
runs. No email is ever sent: the background sender is replaced by a list.
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

from app.api import auth, routes_email
from app.config import get_settings
from app.main import app
from app.services import accounts, mailer
from app.services.session_store import read_session_meta

CSRF = {"X-Requested-With": "dataclean"}
PASSWORD = "correct horse battery"
CSV = b"id,age,churned\n1,30,yes\n2,40,no\n3,50,yes\n"


@pytest.fixture(autouse=True)
def accounts_on(monkeypatch):
    monkeypatch.setenv("ACCOUNTS_REQUIRED", "true")
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://app.example.test")
    get_settings.cache_clear()
    auth.reset_attempts()
    yield
    auth.reset_attempts()
    get_settings.cache_clear()


@pytest.fixture
def outbox(monkeypatch):
    """Every email the app would send, captured instead of sent."""
    sent: list = []
    monkeypatch.setenv("SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("MAIL_FROM", "DataClean <no-reply@example.test>")
    get_settings.cache_clear()
    monkeypatch.setattr(mailer, "send_in_background", lambda settings, message, what: sent.append(message))
    return sent


def client() -> TestClient:
    return TestClient(app, headers=CSRF)


def register(c: TestClient, email: str = "ana@example.test", password: str = PASSWORD):
    return c.post("/api/auth/register", json={"email": email, "password": password, "name": "Ana"})


def upload(c: TestClient):
    return c.post("/api/upload", files={"file": ("people.csv", io.BytesIO(CSV), "text/csv")})


def link_token(message) -> str:
    text = message.get_body(preferencelist=("plain",)).get_content()
    return text.split("token=")[1].split()[0]


class TestSignUpAndIn:
    def test_sign_up_signs_in_and_never_returns_the_password(self):
        c = client()
        response = register(c, email="  Ana@Example.TEST ")
        assert response.status_code == 201
        user = response.json()["user"]
        assert user["email"] == "ana@example.test"
        assert "password" not in str(response.json()).lower()
        assert c.get("/api/auth/me").json()["user"]["id"] == user["id"]

    def test_the_password_is_stored_only_as_a_salted_hash(self):
        register(client())
        with accounts.connect(get_settings().data_dir) as db:
            stored = db.execute("SELECT password_hash FROM users").fetchone()[0]
        assert PASSWORD not in stored and stored.startswith("scrypt$")
        assert accounts.hash_password(PASSWORD) != accounts.hash_password(PASSWORD)  # salted

    @pytest.mark.parametrize(
        "email,password,code",
        [("not-an-email", PASSWORD, "invalid"), ("a@b.test", "short", "invalid"), ("a@b.test", "x" * 257, None)],
    )
    def test_bad_input_is_refused(self, email, password, code):
        response = register(client(), email=email, password=password)
        assert response.status_code in (400, 422)
        if code:
            assert response.json()["code"] == code

    def test_an_email_can_have_one_account(self):
        register(client())
        response = register(client(), email="ANA@example.test")
        assert response.status_code == 409 and response.json()["code"] == "email_taken"

    def test_registration_can_be_closed(self, monkeypatch):
        monkeypatch.setenv("ALLOW_REGISTRATION", "false")
        get_settings.cache_clear()
        response = register(client())
        assert response.status_code == 403 and response.json()["code"] == "registration_closed"

    def test_a_wrong_email_and_a_wrong_password_get_the_same_answer(self):
        register(client())
        wrong_password = client().post("/api/auth/login", json={"email": "ana@example.test", "password": "nope nope nope"})
        wrong_email = client().post("/api/auth/login", json={"email": "bob@example.test", "password": PASSWORD})
        assert wrong_password.status_code == wrong_email.status_code == 401
        drop_id = lambda body: {k: v for k, v in body.items() if k != "request_id"}  # noqa: E731
        assert drop_id(wrong_password.json()) == drop_id(wrong_email.json())

    def test_guessing_is_stopped_after_ten_failures(self):
        register(client())
        c = client()
        for _ in range(auth.MAX_FAILURES):
            assert c.post("/api/auth/login", json={"email": "ana@example.test", "password": "wrong guess!"}).status_code == 401
        blocked = c.post("/api/auth/login", json={"email": "ana@example.test", "password": PASSWORD})
        assert blocked.status_code == 429

    def test_sign_out_ends_the_sign_in_on_the_server(self):
        c = client()
        register(c)
        token = c.cookies.get(auth.COOKIE_NAME)
        assert c.post("/api/auth/logout").status_code == 200
        assert c.get("/api/auth/me").status_code == 401
        # The old cookie value is dead too, not merely forgotten by this browser.
        assert accounts.user_for_auth_token(get_settings().data_dir, token, 3600) is None

    def test_the_cookie_cannot_be_read_by_page_scripts_and_is_secure_outside_development(self, monkeypatch):
        cookie = register(client()).headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=lax" in cookie and "secure" not in cookie
        monkeypatch.setenv("APP_ENV", "production")
        get_settings.cache_clear()
        cookie = register(client(), email="b@example.test").headers["set-cookie"].lower()
        assert "secure" in cookie


class TestCrossSiteRequests:
    def test_a_write_without_the_header_is_refused_even_when_signed_in(self):
        c = client()
        register(c)
        bare = TestClient(app, cookies=c.cookies)
        response = bare.post("/api/upload", files={"file": ("p.csv", io.BytesIO(CSV), "text/csv")})
        assert response.status_code == 403 and response.json()["code"] == "csrf"
        assert TestClient(app).post("/api/auth/login", json={"email": "x@y.test", "password": PASSWORD}).status_code == 403

    def test_reads_need_no_header(self):
        c = client()
        register(c)
        assert TestClient(app, cookies=c.cookies).get("/api/auth/me").status_code == 200


class TestOwnership:
    def test_upload_needs_a_sign_in_and_records_the_owner(self):
        assert upload(client()).status_code == 401
        c = client()
        user = register(c).json()["user"]
        session_id = upload(c).json()["session_id"]
        assert accounts.owner_of(get_settings().data_dir, session_id) == user["id"]

    def test_another_user_cannot_see_that_a_session_exists(self):
        owner, stranger = client(), client()
        register(owner)
        register(stranger, email="eve@example.test")
        session_id = upload(owner).json()["session_id"]
        assert owner.get(f"/api/session/{session_id}/project").status_code == 200
        response = stranger.get(f"/api/session/{session_id}/project")
        assert response.status_code == 404  # not 403: a stranger learns nothing
        assert client().get(f"/api/session/{session_id}/project").status_code == 401

    def test_the_old_session_token_opens_nothing_with_accounts_on(self):
        owner, stranger = client(), client()
        register(owner)
        register(stranger, email="eve@example.test")
        body = upload(owner).json()
        response = stranger.get(
            f"/api/session/{body['session_id']}/project", headers={"X-Session-Token": body["session_token"]}
        )
        assert response.status_code == 404

    def test_a_session_from_before_accounts_belongs_to_nobody(self, monkeypatch):
        monkeypatch.setenv("ACCOUNTS_REQUIRED", "false")
        get_settings.cache_clear()
        old = upload(TestClient(app)).json()
        monkeypatch.setenv("ACCOUNTS_REQUIRED", "true")
        get_settings.cache_clear()
        c = client()
        register(c)
        response = c.get(f"/api/session/{old['session_id']}/project", headers={"X-Session-Token": old["session_token"]})
        assert response.status_code == 404

    def test_the_project_list_holds_only_the_users_own_sessions(self):
        ana, eve = client(), client()
        register(ana)
        register(eve, email="eve@example.test")
        mine = upload(ana).json()["session_id"]
        upload(eve)
        projects = ana.get("/api/projects").json()["projects"]
        assert [p["session_id"] for p in projects] == [mine]
        assert projects[0]["file_name"] == "people.csv" and projects[0]["row_count"] == 3

    def test_an_unconfirmed_email_can_be_required_before_any_work(self, monkeypatch, outbox):
        monkeypatch.setenv("REQUIRE_EMAIL_VERIFICATION", "true")
        get_settings.cache_clear()
        c = client()
        register(c)
        assert upload(c).status_code == 403 and upload(c).json()["code"] == "email_unverified"
        assert c.post("/api/auth/verify", json={"token": link_token(outbox[0])}).status_code == 200
        assert upload(c).status_code == 200


class TestPasswords:
    def test_changing_the_password_signs_out_everywhere_else(self):
        here, elsewhere = client(), client()
        register(here)
        elsewhere.post("/api/auth/login", json={"email": "ana@example.test", "password": PASSWORD})
        wrong = here.post("/api/auth/password", json={"current_password": "not it at all", "new_password": "a new password!"})
        assert wrong.status_code == 401
        ok = here.post("/api/auth/password", json={"current_password": PASSWORD, "new_password": "a new password!"})
        assert ok.status_code == 200
        assert here.get("/api/auth/me").status_code == 200
        assert elsewhere.get("/api/auth/me").status_code == 401
        assert client().post("/api/auth/login", json={"email": "ana@example.test", "password": "a new password!"}).status_code == 200

    def test_forgot_password_answers_the_same_for_unknown_emails(self, outbox):
        register(client())
        known = client().post("/api/auth/forgot", json={"email": "ana@example.test"})
        unknown = client().post("/api/auth/forgot", json={"email": "nobody@example.test"})
        assert known.status_code == unknown.status_code == 202 and known.json() == unknown.json()
        assert [m["To"] for m in outbox if "Reset" in m["Subject"]] == ["ana@example.test"]

    def test_a_reset_link_points_at_the_configured_site_even_if_the_host_header_is_forged(self, outbox):
        register(client())
        client().post("/api/auth/forgot", json={"email": "ana@example.test"}, headers={"Host": "evil.example"})
        reset = [m for m in outbox if "Reset" in m["Subject"]][0]
        text = reset.get_body(preferencelist=("plain",)).get_content()
        assert "https://app.example.test/reset-password?token=" in text and "evil" not in text

    def test_a_reset_link_works_once_and_signs_out_every_old_sign_in(self, outbox):
        signed_in = client()
        register(signed_in)
        client().post("/api/auth/forgot", json={"email": "ana@example.test"})
        token = link_token([m for m in outbox if "Reset" in m["Subject"]][0])
        assert client().post("/api/auth/reset", json={"token": token, "password": "brand new secret"}).status_code == 200
        assert signed_in.get("/api/auth/me").status_code == 401
        again = client().post("/api/auth/reset", json={"token": token, "password": "another new one"})
        assert again.status_code == 400 and again.json()["code"] == "bad_token"
        assert client().post("/api/auth/login", json={"email": "ana@example.test", "password": "brand new secret"}).status_code == 200

    def test_without_email_settings_production_never_logs_the_link(self, monkeypatch, caplog):
        monkeypatch.setenv("APP_ENV", "production")
        get_settings.cache_clear()
        register(client())
        with caplog.at_level("WARNING"):
            client().post("/api/auth/forgot", json={"email": "ana@example.test"})
        assert "token=" not in caplog.text and "not configured" in caplog.text


class TestVerification:
    def test_signing_up_sends_a_confirmation_link_that_works_once(self, outbox):
        c = client()
        register(c)
        assert outbox and "Confirm" in outbox[0]["Subject"]
        assert c.get("/api/auth/me").json()["user"]["email_verified"] is False
        token = link_token(outbox[0])
        assert client().post("/api/auth/verify", json={"token": token}).status_code == 200
        assert c.get("/api/auth/me").json()["user"]["email_verified"] is True
        assert client().post("/api/auth/verify", json={"token": token}).status_code == 400


class TestDeletingTheAccount:
    def test_it_needs_the_password_and_removes_every_session_with_the_account(self):
        c = client()
        register(c)
        session_id = upload(c).json()["session_id"]
        assert c.request("DELETE", "/api/auth/account", json={"password": "not the password"}).status_code == 401
        response = c.request("DELETE", "/api/auth/account", json={"password": PASSWORD})
        assert response.status_code == 200 and response.json()["sessions_removed"] == 1
        assert read_session_meta(get_settings().upload_dir, session_id) is None
        assert client().post("/api/auth/login", json={"email": "ana@example.test", "password": PASSWORD}).status_code == 401


class TestEmailTransport:
    def test_it_upgrades_to_tls_before_sending_the_password(self, monkeypatch):
        calls: list = []

        class FakeSMTP:
            def __init__(self, host, port, timeout):
                calls.append(("connect", host, port))

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def ehlo(self):
                pass

            def starttls(self, context):
                calls.append("starttls")

            def login(self, user, password):
                calls.append("login")

            def send_message(self, message):
                calls.append("send")

        monkeypatch.setattr(mailer.smtplib, "SMTP", FakeSMTP)
        monkeypatch.setenv("SMTP_HOST", "smtp-relay.example.test")
        monkeypatch.setenv("SMTP_USERNAME", "me")
        monkeypatch.setenv("SMTP_PASSWORD", "key")
        monkeypatch.setenv("MAIL_FROM", "no-reply@example.test")
        get_settings.cache_clear()
        settings = get_settings()
        mailer.send_now(settings, mailer.build_message(settings, "a@b.test", "Hi", "text", "<p>html</p>"))
        assert calls == [("connect", "smtp-relay.example.test", 587), "starttls", "login", "send"]


def test_the_email_module_is_wired():
    assert routes_email.router.routes


class TestAdminCommands:
    def test_create_user_and_reset_password_from_the_command_line(self, monkeypatch, capsys):
        from app import manage

        answers = iter(["first password!", "first password!", "second password", "second password"])
        monkeypatch.setattr(manage.getpass, "getpass", lambda prompt="": next(answers))
        assert manage.main(["create-user", "Admin@Example.test"]) == 0
        assert accounts.authenticate(get_settings().data_dir, "admin@example.test", "first password!") is not None
        assert manage.main(["reset-password", "admin@example.test"]) == 0
        assert accounts.authenticate(get_settings().data_dir, "admin@example.test", "second password") is not None
        assert manage.main(["reset-password", "nobody@example.test"]) == 1


class TestClaimingAnOldProject:
    def test_a_project_kept_before_accounts_moves_into_an_account_once_with_its_key(self, monkeypatch):
        monkeypatch.setenv("ACCOUNTS_REQUIRED", "false")
        get_settings.cache_clear()
        old = upload(TestClient(app)).json()
        monkeypatch.setenv("ACCOUNTS_REQUIRED", "true")
        get_settings.cache_clear()
        ana, eve = client(), client()
        register(ana)
        register(eve, email="eve@example.test")
        wrong = ana.post("/api/projects/claim", json={"session_id": old["session_id"], "key": "not the key"})
        assert wrong.status_code == 404
        ok = ana.post("/api/projects/claim", json={"session_id": old["session_id"], "key": old["session_token"]})
        assert ok.status_code == 200
        assert ana.get(f"/api/session/{old['session_id']}/project").status_code == 200
        again = eve.post("/api/projects/claim", json={"session_id": old["session_id"], "key": old["session_token"]})
        assert again.status_code == 404


class TestBrowserFacingDetails:
    def test_the_frontend_origin_may_send_the_cookie_and_the_csrf_header(self):
        origin = get_settings().frontend_origin
        preflight = TestClient(app).options(
            "/api/auth/me",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "PATCH",
                "Access-Control-Request-Headers": "x-requested-with,content-type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == origin
        assert "x-requested-with" in preflight.headers["access-control-allow-headers"].lower()
        assert "PATCH" in preflight.headers["access-control-allow-methods"]
        assert preflight.headers["access-control-allow-credentials"] == "true"
        other = TestClient(app).options(
            "/api/auth/me", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"}
        )
        assert other.headers.get("access-control-allow-origin") != "https://evil.example"

    def test_a_swept_session_drops_out_of_the_project_list(self):
        import shutil

        from app.services.session_store import session_dir

        c = client()
        register(c)
        gone = upload(c).json()["session_id"]
        kept = upload(c).json()["session_id"]
        shutil.rmtree(session_dir(get_settings().upload_dir, gone))  # what the day-old sweep does
        response = c.get("/api/projects")
        assert response.status_code == 200
        assert [p["session_id"] for p in response.json()["projects"]] == [kept]
