"""Who is signed in, and the guards that go with cookies (docs/decisions/0005-accounts.md).

The sign-in lives in an HttpOnly cookie, so page scripts cannot read it. A cookie is sent with any request the
browser makes to this site, including a form another site submits, so every state-changing request must also carry
the X-Requested-With header: a plain cross-site form cannot set it, and a cross-site script cannot without passing
CORS, which allows only the frontend's origin. SameSite=Lax on the cookie is the second line.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import defaultdict, deque
from typing import Optional

from fastapi import Depends, Request, Response
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.core.errors import AppError
from app.services import accounts

COOKIE_NAME = "dataclean_auth"
CSRF_HEADER = "x-requested-with"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class NotSignedInError(AppError):
    status_code = 401

    def __init__(self):
        super().__init__("Not signed in", "Sign in to continue.", code="not_signed_in")


def lifetime_seconds(settings: Settings) -> float:
    return settings.auth_session_days * 24 * 3600


def set_auth_cookie(response: Response, settings: Settings, token: str) -> None:
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=int(lifetime_seconds(settings)),
        httponly=True,
        secure=settings.secure_cookies,
        samesite="lax",
        path="/",
    )


def clear_auth_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(COOKIE_NAME, path="/", secure=settings.secure_cookies, httponly=True, samesite="lax")


async def optional_user(request: Request, settings: Settings = Depends(get_settings)) -> Optional[accounts.User]:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    return await asyncio.to_thread(accounts.user_for_auth_token, settings.data_dir, token, lifetime_seconds(settings))


async def current_user(user: Optional[accounts.User] = Depends(optional_user)) -> accounts.User:
    if user is None:
        raise NotSignedInError()
    return user


def csrf_rejection(request: Request, settings: Settings) -> Optional[JSONResponse]:
    """A 403 for a state-changing API request without the header the frontend always sends; None otherwise."""
    if not settings.accounts_required or request.method in SAFE_METHODS:
        return None
    if not request.url.path.startswith("/api/"):
        return None
    if request.headers.get(CSRF_HEADER):
        return None
    return JSONResponse(
        status_code=403,
        content={
            "error": "Request refused",
            "detail": "This request is missing the X-Requested-With header the app sends.",
            "code": "csrf",
        },
    )


# --- Guessing limits ---------------------------------------------------------------------------------

WINDOW_SECONDS = 15 * 60
MAX_FAILURES = 10

_lock = threading.Lock()
_failures: dict[str, deque[float]] = defaultdict(deque)


class TooManyAttemptsError(AppError):
    status_code = 429

    def __init__(self):
        super().__init__(
            "Too many attempts",
            "Too many wrong attempts. Wait 15 minutes and try again, or reset your password.",
            code="too_many_attempts",
        )


def _keys(request: Request, email: str) -> list[str]:
    address = request.client.host if request.client else "unknown"
    return [f"email:{accounts.normalise_email(email)}", f"address:{address}"]


def check_attempts(request: Request, email: str, *, now: float | None = None) -> None:
    """Refuses once an email, or an address, has failed MAX_FAILURES times in the window. Counted in this process."""
    moment = time.monotonic() if now is None else now
    with _lock:
        for key in _keys(request, email):
            recent = _failures[key]
            while recent and moment - recent[0] > WINDOW_SECONDS:
                recent.popleft()
            if len(recent) >= MAX_FAILURES:
                raise TooManyAttemptsError()


def record_failure(request: Request, email: str) -> None:
    moment = time.monotonic()
    with _lock:
        for key in _keys(request, email):
            _failures[key].append(moment)


def reset_attempts() -> None:
    """Forget every failure (tests)."""
    with _lock:
        _failures.clear()
