"""Email links: confirming an address and resetting a forgotten password (docs/decisions/0005-accounts.md).

Links are built from PUBLIC_BASE_URL only, never from the request's Host header, so a forged request cannot make the
app email a reset link pointing at someone else's site. Tokens are single-use, stored hashed, and short-lived (a
reset link lasts an hour). "Forgot password" answers the same whether or not the email has an account.

Without SMTP settings nothing is sent: in development the link is written to the log so the flow can be tried, and
otherwise only a warning is logged -- never the link, which would let anyone who reads the logs take the account.
"""

from __future__ import annotations

import asyncio
import html
import logging
from urllib.parse import quote

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from app.api import auth
from app.api.routes_auth import AccountError
from app.config import Settings, get_settings
from app.services import accounts, mailer

logger = logging.getLogger(__name__)

router = APIRouter()


class EmailOnly(BaseModel):
    email: str = Field(max_length=254)


class TokenOnly(BaseModel):
    token: str = Field(max_length=200)


class PasswordReset(BaseModel):
    token: str = Field(max_length=200)
    password: str = Field(max_length=accounts.MAX_PASSWORD_LENGTH)


def _link(settings: Settings, path: str, token: str) -> str:
    return f"{settings.public_base_url.rstrip('/')}{path}?token={quote(token)}"


def _deliver(settings: Settings, to: str, subject: str, lines: list[str], link: str, button: str, what: str) -> None:
    if not settings.email_configured:
        if settings.app_env.lower() == "development":
            logger.warning("Email is not configured; the %s link for %s is %s", what, to, link)
        else:
            logger.warning("Email is not configured (SMTP_HOST, MAIL_FROM): the %s email was not sent", what)
        return
    text = "\n\n".join([*lines, link, "If you did not ask for this, ignore this email."])
    body = "".join(f"<p>{html.escape(line)}</p>" for line in lines)
    page = (
        '<div style="font-family:system-ui,sans-serif;max-width:480px;margin:auto;color:#111">'
        '<p style="font-weight:600;font-size:16px">DataClean AI</p>'
        f"{body}"
        f'<p><a href="{html.escape(link)}" style="display:inline-block;background:#0f766e;color:#fff;'
        f'padding:10px 18px;border-radius:999px;text-decoration:none">{html.escape(button)}</a></p>'
        '<p style="color:#666;font-size:13px">If you did not ask for this, ignore this email.</p></div>'
    )
    mailer.send_in_background(settings, mailer.build_message(settings, to, subject, text, page), what)


def send_verification(settings: Settings, user: accounts.User) -> None:
    if user.email_verified:
        return
    token = accounts.issue_email_token(settings.data_dir, user.id, accounts.VERIFY)
    _deliver(
        settings,
        user.email,
        "Confirm your email for DataClean AI",
        ["Confirm this is your email address. The link works for three days."],
        _link(settings, "/verify-email", token),
        "Confirm email",
        "verification",
    )


@router.post("/api/auth/verify")
async def verify_email(body: TokenOnly, settings: Settings = Depends(get_settings)) -> dict:
    user_id = await asyncio.to_thread(accounts.use_email_token, settings.data_dir, body.token, accounts.VERIFY)
    if user_id is None:
        raise AccountError("This link has expired or was already used. Send a new one from your account.", "bad_token")
    await asyncio.to_thread(accounts.mark_verified, settings.data_dir, user_id)
    return {"verified": True}


@router.post("/api/auth/verify/resend", status_code=202)
async def resend_verification(
    request: Request,
    user: accounts.User = Depends(auth.current_user),
    settings: Settings = Depends(get_settings),
) -> dict:
    auth.check_attempts(request, user.email)
    auth.record_failure(request, user.email)  # counts toward the limit, so the button cannot be used to spam
    await asyncio.to_thread(send_verification, settings, user)
    return {"sent": True}


@router.post("/api/auth/forgot", status_code=202)
async def forgot_password(body: EmailOnly, request: Request, settings: Settings = Depends(get_settings)) -> dict:
    auth.check_attempts(request, body.email)
    auth.record_failure(request, body.email)  # each request counts, so it cannot be used to flood an inbox
    user = await asyncio.to_thread(accounts.user_by_email, settings.data_dir, body.email)
    if user is not None:
        token = await asyncio.to_thread(accounts.issue_email_token, settings.data_dir, user.id, accounts.RESET)
        _deliver(
            settings,
            user.email,
            "Reset your DataClean AI password",
            ["Someone asked to reset the password for this account. The link works for one hour, once."],
            _link(settings, "/reset-password", token),
            "Choose a new password",
            "password reset",
        )
    return {"sent": True}


@router.post("/api/auth/reset")
async def reset_password(body: PasswordReset, settings: Settings = Depends(get_settings)) -> dict:
    problem = accounts.password_problem(body.password)
    if problem:
        raise AccountError(problem, "invalid")
    user_id = await asyncio.to_thread(accounts.use_email_token, settings.data_dir, body.token, accounts.RESET)
    if user_id is None:
        raise AccountError("This link has expired or was already used. Ask for a new one.", "bad_token")
    password_hash = await asyncio.to_thread(accounts.hash_password, body.password)
    await asyncio.to_thread(accounts.set_password, settings.data_dir, user_id, password_hash)
    # Whoever had the old password is signed out everywhere; the link proved the email, so it counts as confirmed.
    await asyncio.to_thread(accounts.end_other_auth_sessions, settings.data_dir, user_id)
    await asyncio.to_thread(accounts.mark_verified, settings.data_dir, user_id)
    return {"reset": True}
