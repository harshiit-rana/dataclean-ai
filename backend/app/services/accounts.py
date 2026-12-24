"""Accounts: users, password hashes, sign-in sessions, one-time email tokens, and who owns which session
(docs/decisions/0005-accounts.md).

Stored in one SQLite file under DATA_DIR, outside UPLOAD_DIR (the sweep owns that). The backend and the worker can
both open it: WAL mode lets readers and one writer work at once, a busy timeout makes a second writer wait instead
of failing, and the schema is created with IF NOT EXISTS inside one write transaction, so two processes starting
together (#141) both end up with the same tables.

Nothing secret is stored in a form that can be used: passwords as scrypt hashes with their own salt and parameters,
sign-in and email tokens as SHA-256 hashes of 32 random bytes. A connection is opened per call: the calls are few and
small, and it keeps each thread and process independent.
"""

from __future__ import annotations

import base64
import hashlib
import json
import hmac
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

SCHEMA_VERSION = 1

MIN_PASSWORD_LENGTH = 10
# Hashing is deliberately slow; an unbounded password would let one request hold the server for as long as it likes.
MAX_PASSWORD_LENGTH = 256

# scrypt at these settings takes about 0.2 s and 32 MB; stored with every hash so they can be raised later.
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**15, 8, 1
_SCRYPT_MAXMEM = 64 * 1024 * 1024

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

VERIFY = "verify"
RESET = "reset"
TOKEN_LIFETIMES = {VERIFY: 3 * 24 * 3600, RESET: 3600}


@dataclass(frozen=True)
class User:
    id: str
    email: str
    name: str
    created_at: float
    email_verified: bool

    def public(self) -> dict:
        return {
            "id": self.id,
            "email": self.email,
            "name": self.name,
            "created_at": self.created_at,
            "email_verified": self.email_verified,
        }


class EmailTakenError(Exception):
    pass


def db_path(data_dir: str) -> Path:
    return Path(data_dir) / "accounts.db"


@contextmanager
def connect(data_dir: str) -> Iterator[sqlite3.Connection]:
    path = db_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10, isolation_level=None)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA foreign_keys = ON")
        _ensure_schema(connection)
        yield connection
    finally:
        connection.close()


_schema_ready: set[str] = set()


def _ensure_schema(connection: sqlite3.Connection) -> None:
    key = str(connection.execute("PRAGMA database_list").fetchone()["file"])
    if key in _schema_ready:
        return
    connection.execute("BEGIN IMMEDIATE")
    try:
        # One statement at a time: executescript would commit the open transaction first.
        statements = """
            CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL DEFAULT '',
                password_hash TEXT NOT NULL,
                created_at REAL NOT NULL,
                email_verified_at REAL
            );
            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                last_seen REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS auth_sessions_user ON auth_sessions(user_id);
            CREATE TABLE IF NOT EXISTS email_tokens (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                purpose TEXT NOT NULL,
                expires_at REAL NOT NULL,
                used_at REAL
            );
            CREATE TABLE IF NOT EXISTS owned_sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS owned_sessions_user ON owned_sessions(user_id);
            CREATE TABLE IF NOT EXISTS recipes (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                created_at REAL NOT NULL,
                source TEXT NOT NULL DEFAULT '',
                steps TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS recipes_user ON recipes(user_id);
        """
        for statement in statements.split(";"):
            if statement.strip():
                connection.execute(statement)
        if connection.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 0:
            connection.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    _schema_ready.add(key)


# --- Passwords ------------------------------------------------------------------------------------


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, maxmem=_SCRYPT_MAXMEM, dklen=32
    )
    encode = lambda raw: base64.b64encode(raw).decode("ascii")  # noqa: E731
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${encode(salt)}${encode(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, expected = stored.split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=base64.b64decode(salt),
            n=int(n),
            r=int(r),
            p=int(p),
            maxmem=_SCRYPT_MAXMEM,
            dklen=32,
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, base64.b64decode(expected))


# Hashed against when the email is unknown, so a wrong email takes as long as a wrong password and the timing does
# not say which addresses have accounts.
_DUMMY_HASH = hash_password("not-a-real-password-" + secrets.token_hex(8))


def password_problem(password: str) -> Optional[str]:
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"Use at least {MIN_PASSWORD_LENGTH} characters."
    if len(password) > MAX_PASSWORD_LENGTH:
        return f"Use at most {MAX_PASSWORD_LENGTH} characters."
    return None


def normalise_email(email: str) -> str:
    return email.strip().lower()


def email_problem(email: str) -> Optional[str]:
    if len(email) > 254 or not _EMAIL.match(email):
        return "That doesn't look like an email address."
    return None


# --- Users ----------------------------------------------------------------------------------------


def _user(row: sqlite3.Row) -> User:
    return User(
        id=row["id"],
        email=row["email"],
        name=row["name"],
        created_at=row["created_at"],
        email_verified=row["email_verified_at"] is not None,
    )


def create_user(data_dir: str, email: str, password_hash: str, name: str = "") -> User:
    user_id = uuid.uuid4().hex
    now = time.time()
    with connect(data_dir) as db:
        try:
            db.execute(
                "INSERT INTO users (id, email, name, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, normalise_email(email), name.strip(), password_hash, now),
            )
        except sqlite3.IntegrityError as exc:
            raise EmailTakenError() from exc
        row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _user(row)


def get_user(data_dir: str, user_id: str) -> Optional[User]:
    with connect(data_dir) as db:
        row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _user(row) if row else None


def authenticate(data_dir: str, email: str, password: str) -> Optional[User]:
    """The user, if the email and password match; None otherwise, after the same amount of work either way."""
    with connect(data_dir) as db:
        row = db.execute("SELECT * FROM users WHERE email = ?", (normalise_email(email),)).fetchone()
    if row is None:
        verify_password(password, _DUMMY_HASH)
        return None
    return _user(row) if verify_password(password, row["password_hash"]) else None


def user_by_email(data_dir: str, email: str) -> Optional[User]:
    with connect(data_dir) as db:
        row = db.execute("SELECT * FROM users WHERE email = ?", (normalise_email(email),)).fetchone()
    return _user(row) if row else None


def password_matches(data_dir: str, user_id: str, password: str) -> bool:
    with connect(data_dir) as db:
        row = db.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
    return bool(row) and verify_password(password, row["password_hash"])


def set_password(data_dir: str, user_id: str, password_hash: str) -> None:
    with connect(data_dir) as db:
        db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))


def update_name(data_dir: str, user_id: str, name: str) -> None:
    with connect(data_dir) as db:
        db.execute("UPDATE users SET name = ? WHERE id = ?", (name.strip(), user_id))


def mark_verified(data_dir: str, user_id: str) -> None:
    with connect(data_dir) as db:
        db.execute(
            "UPDATE users SET email_verified_at = COALESCE(email_verified_at, ?) WHERE id = ?", (time.time(), user_id)
        )


def delete_user(data_dir: str, user_id: str) -> None:
    with connect(data_dir) as db:
        db.execute("DELETE FROM users WHERE id = ?", (user_id,))


# --- Sign-in sessions -----------------------------------------------------------------------------


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def start_auth_session(data_dir: str, user_id: str, lifetime_seconds: float) -> str:
    """A new sign-in for the user; returns the token for the cookie. Only its hash is stored."""
    token = secrets.token_urlsafe(32)
    now = time.time()
    with connect(data_dir) as db:
        db.execute(
            "INSERT INTO auth_sessions (token_hash, user_id, created_at, expires_at, last_seen) VALUES (?, ?, ?, ?, ?)",
            (_hash(token), user_id, now, now + lifetime_seconds, now),
        )
    return token


def user_for_auth_token(data_dir: str, token: Optional[str], lifetime_seconds: float) -> Optional[User]:
    """The signed-in user behind a cookie, or None. Moves the expiry along, at most once an hour."""
    if not token or len(token) > 200:
        return None
    now = time.time()
    with connect(data_dir) as db:
        row = db.execute(
            "SELECT users.*, auth_sessions.last_seen AS seen FROM auth_sessions JOIN users ON users.id = auth_sessions.user_id"
            " WHERE auth_sessions.token_hash = ? AND auth_sessions.expires_at > ?",
            (_hash(token), now),
        ).fetchone()
        if row is None:
            return None
        if now - row["seen"] > 3600:
            db.execute(
                "UPDATE auth_sessions SET last_seen = ?, expires_at = ? WHERE token_hash = ?",
                (now, now + lifetime_seconds, _hash(token)),
            )
    return _user(row)


def end_auth_session(data_dir: str, token: Optional[str]) -> None:
    if not token:
        return
    with connect(data_dir) as db:
        db.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (_hash(token),))


def end_other_auth_sessions(data_dir: str, user_id: str, keep_token: Optional[str] = None) -> None:
    """Signs the user out everywhere, except the sign-in `keep_token` belongs to (after a password change)."""
    with connect(data_dir) as db:
        if keep_token:
            db.execute(
                "DELETE FROM auth_sessions WHERE user_id = ? AND token_hash != ?", (user_id, _hash(keep_token))
            )
        else:
            db.execute("DELETE FROM auth_sessions WHERE user_id = ?", (user_id,))


# --- One-time email tokens ------------------------------------------------------------------------


def issue_email_token(data_dir: str, user_id: str, purpose: str) -> str:
    """A single-use token for a verification or reset link. Any earlier unused one of the same purpose stops working."""
    token = secrets.token_urlsafe(32)
    now = time.time()
    with connect(data_dir) as db:
        db.execute("DELETE FROM email_tokens WHERE user_id = ? AND purpose = ? AND used_at IS NULL", (user_id, purpose))
        db.execute(
            "INSERT INTO email_tokens (token_hash, user_id, purpose, expires_at) VALUES (?, ?, ?, ?)",
            (_hash(token), user_id, purpose, now + TOKEN_LIFETIMES[purpose]),
        )
    return token


def use_email_token(data_dir: str, token: str, purpose: str) -> Optional[str]:
    """The user id the token was issued to, if it is valid, unused and unexpired; it is used up either way."""
    if not token or len(token) > 200:
        return None
    now = time.time()
    with connect(data_dir) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT user_id FROM email_tokens WHERE token_hash = ? AND purpose = ? AND used_at IS NULL AND expires_at > ?",
            (_hash(token), purpose, now),
        ).fetchone()
        if row is not None:
            db.execute("UPDATE email_tokens SET used_at = ? WHERE token_hash = ?", (now, _hash(token)))
        db.execute("COMMIT")
    return row["user_id"] if row else None


# --- Who owns which session ------------------------------------------------------------------------


def record_owner(data_dir: str, session_id: str, user_id: str) -> None:
    with connect(data_dir) as db:
        db.execute(
            "INSERT INTO owned_sessions (session_id, user_id, created_at) VALUES (?, ?, ?)",
            (session_id, user_id, time.time()),
        )


def owner_of(data_dir: str, session_id: str) -> Optional[str]:
    with connect(data_dir) as db:
        row = db.execute("SELECT user_id FROM owned_sessions WHERE session_id = ?", (session_id,)).fetchone()
    return row["user_id"] if row else None


def sessions_of(data_dir: str, user_id: str) -> list[tuple[str, float]]:
    """(session id, when it was created), newest first."""
    with connect(data_dir) as db:
        rows = db.execute(
            "SELECT session_id, created_at FROM owned_sessions WHERE user_id = ? ORDER BY created_at DESC", (user_id,)
        ).fetchall()
    return [(row["session_id"], row["created_at"]) for row in rows]


def forget_session(data_dir: str, session_id: str) -> None:
    with connect(data_dir) as db:
        db.execute("DELETE FROM owned_sessions WHERE session_id = ?", (session_id,))


# --- Cleaning recipes (#168) ----------------------------------------------------------------------
# A session's applied steps, frozen with what each learned (`replay.freeze`), saved by name for the user to run on
# other files. Deleted with the account (ON DELETE CASCADE).


def save_recipe(data_dir: str, user_id: str, name: str, steps: list[dict], source: str = "") -> dict:
    recipe_id = secrets.token_hex(8)
    created = time.time()
    with connect(data_dir) as db:
        db.execute(
            "INSERT INTO recipes (id, user_id, name, created_at, source, steps) VALUES (?, ?, ?, ?, ?, ?)",
            (recipe_id, user_id, name, created, source, json.dumps(steps)),
        )
    return {"id": recipe_id, "name": name, "created_at": created, "source": source, "steps": steps}


def recipes_of(data_dir: str, user_id: str) -> list[dict]:
    with connect(data_dir) as db:
        rows = db.execute(
            "SELECT id, name, created_at, source, steps FROM recipes WHERE user_id = ? ORDER BY created_at DESC", (user_id,)
        ).fetchall()
    return [{"id": r["id"], "name": r["name"], "created_at": r["created_at"], "source": r["source"],
             "steps": json.loads(r["steps"])} for r in rows]


def recipe(data_dir: str, user_id: str, recipe_id: str) -> dict | None:
    return next((r for r in recipes_of(data_dir, user_id) if r["id"] == recipe_id), None)


def delete_recipe(data_dir: str, user_id: str, recipe_id: str) -> bool:
    with connect(data_dir) as db:
        return db.execute("DELETE FROM recipes WHERE id = ? AND user_id = ?", (recipe_id, user_id)).rowcount > 0
