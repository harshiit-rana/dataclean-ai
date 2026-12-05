"""Accounts: sign up, sign in and out, the signed-in user, password change, deleting the account, and the user's
own projects (docs/decisions/0005-accounts.md). Email links (verify, reset) are in routes_email.py.

Errors never say whether an email has an account where that would help someone guess: a failed sign-in is "email
or password is wrong" whichever was wrong, and takes as long either way (accounts.authenticate).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field

from app.api import auth
from app.api.routes_session import erase_session
from app.config import Settings, get_settings
from app.core.errors import AppError
from app.dependencies import get_graph_if_any
from app.services import accounts
from app.services.session_store import read_session_meta

logger = logging.getLogger(__name__)

router = APIRouter()


class AccountError(AppError):
    status_code = 400

    def __init__(self, detail: str, code: str | None = None, status: int = 400):
        super().__init__("Account", detail, code=code)
        self.status_code = status


class SignUp(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=accounts.MAX_PASSWORD_LENGTH)
    name: str = Field(default="", max_length=80)


class SignIn(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=accounts.MAX_PASSWORD_LENGTH)


class PasswordChange(BaseModel):
    current_password: str = Field(max_length=accounts.MAX_PASSWORD_LENGTH)
    new_password: str = Field(max_length=accounts.MAX_PASSWORD_LENGTH)


class ProfileChange(BaseModel):
    name: str = Field(max_length=80)


class AccountDeletion(BaseModel):
    password: str = Field(max_length=accounts.MAX_PASSWORD_LENGTH)


@router.get("/api/auth/config")
async def auth_config(settings: Settings = Depends(get_settings)) -> dict:
    """What the sign-in pages need to know before anyone is signed in."""
    return {
        "accounts_required": settings.accounts_required,
        "allow_registration": settings.allow_registration,
        "email_enabled": settings.email_configured,
        "min_password_length": accounts.MIN_PASSWORD_LENGTH,
    }


@router.post("/api/auth/register", status_code=201)
async def register(
    body: SignUp,
    request: Request,
    response: Response,
    settings: Settings = Depends(get_settings),
) -> dict:
    if not settings.allow_registration:
        raise AccountError("New accounts are not open here. Ask whoever runs this server.", "registration_closed", 403)
    email = accounts.normalise_email(body.email)
    problem = accounts.email_problem(email) or accounts.password_problem(body.password)
    if problem:
        raise AccountError(problem, "invalid")
    password_hash = await asyncio.to_thread(accounts.hash_password, body.password)
    try:
        user = await asyncio.to_thread(accounts.create_user, settings.data_dir, email, password_hash, body.name)
    except accounts.EmailTakenError:
        raise AccountError("An account with this email already exists. Sign in instead.", "email_taken", 409)
    token = await asyncio.to_thread(accounts.start_auth_session, settings.data_dir, user.id, auth.lifetime_seconds(settings))
    auth.set_auth_cookie(response, settings, token)
    from app.api.routes_email import send_verification  # here, so the email module stays optional to import

    send_verification(settings, user)
    return {"user": user.public()}


@router.post("/api/auth/login")
async def login(
    body: SignIn,
    request: Request,
    response: Response,
    settings: Settings = Depends(get_settings),
) -> dict:
    auth.check_attempts(request, body.email)
    user = await asyncio.to_thread(accounts.authenticate, settings.data_dir, body.email, body.password)
    if user is None:
        auth.record_failure(request, body.email)
        raise AccountError("Email or password is wrong.", "bad_credentials", 401)
    token = await asyncio.to_thread(accounts.start_auth_session, settings.data_dir, user.id, auth.lifetime_seconds(settings))
    auth.set_auth_cookie(response, settings, token)
    return {"user": user.public()}


@router.post("/api/auth/logout")
async def logout(request: Request, response: Response, settings: Settings = Depends(get_settings)) -> dict:
    await asyncio.to_thread(accounts.end_auth_session, settings.data_dir, request.cookies.get(auth.COOKIE_NAME))
    auth.clear_auth_cookie(response, settings)
    return {"signed_out": True}


@router.get("/api/auth/me")
async def me(user: accounts.User = Depends(auth.current_user)) -> dict:
    return {"user": user.public()}


@router.patch("/api/auth/me")
async def update_profile(
    body: ProfileChange,
    user: accounts.User = Depends(auth.current_user),
    settings: Settings = Depends(get_settings),
) -> dict:
    await asyncio.to_thread(accounts.update_name, settings.data_dir, user.id, body.name)
    updated = await asyncio.to_thread(accounts.get_user, settings.data_dir, user.id)
    return {"user": (updated or user).public()}


@router.post("/api/auth/password")
async def change_password(
    body: PasswordChange,
    request: Request,
    user: accounts.User = Depends(auth.current_user),
    settings: Settings = Depends(get_settings),
) -> dict:
    """Needs the current password. Every other sign-in of this user ends; this one stays."""
    auth.check_attempts(request, user.email)
    if not await asyncio.to_thread(accounts.password_matches, settings.data_dir, user.id, body.current_password):
        auth.record_failure(request, user.email)
        raise AccountError("Your current password is wrong.", "bad_credentials", 401)
    problem = accounts.password_problem(body.new_password)
    if problem:
        raise AccountError(problem, "invalid")
    password_hash = await asyncio.to_thread(accounts.hash_password, body.new_password)
    await asyncio.to_thread(accounts.set_password, settings.data_dir, user.id, password_hash)
    await asyncio.to_thread(
        accounts.end_other_auth_sessions, settings.data_dir, user.id, request.cookies.get(auth.COOKIE_NAME)
    )
    return {"changed": True}


@router.delete("/api/auth/account")
async def delete_account(
    body: AccountDeletion,
    request: Request,
    response: Response,
    user: accounts.User = Depends(auth.current_user),
    settings: Settings = Depends(get_settings),
    graph=Depends(get_graph_if_any),
) -> dict:
    """Deletes the account and every session and project it owns, files and checkpoints included. Needs the
    password again. Irreversible."""
    auth.check_attempts(request, user.email)
    if not await asyncio.to_thread(accounts.password_matches, settings.data_dir, user.id, body.password):
        auth.record_failure(request, user.email)
        raise AccountError("That password is wrong.", "bad_credentials", 401)
    removed = 0
    for session_id, _created in await asyncio.to_thread(accounts.sessions_of, settings.data_dir, user.id):
        if read_session_meta(settings.upload_dir, session_id) is not None:
            await erase_session(settings, session_id, graph)
            removed += 1
    await asyncio.to_thread(accounts.delete_user, settings.data_dir, user.id)
    auth.clear_auth_cookie(response, settings)
    return {"deleted": True, "sessions_removed": removed}


@router.get("/api/projects")
async def my_projects(
    user: accounts.User = Depends(auth.current_user),
    settings: Settings = Depends(get_settings),
) -> dict:
    """The signed-in user's sessions and projects, newest first. A session whose files were swept is left out."""
    projects: list[dict] = []
    for session_id, created_at in await asyncio.to_thread(accounts.sessions_of, settings.data_dir, user.id):
        meta: Optional[dict] = read_session_meta(settings.upload_dir, session_id)
        if meta is None:
            continue
        projects.append(
            {
                "session_id": session_id,
                "file_name": meta.get("file_name"),
                "row_count": meta.get("row_count"),
                "column_count": meta.get("column_count"),
                "kept": bool(meta.get("kept")),
                "name": meta.get("project_name"),
                "created_at": created_at,
                "target_column": (meta.get("goal_context") or {}).get("target_column"),
            }
        )
    return {"projects": projects}


class Claim(BaseModel):
    session_id: str = Field(max_length=64)
    key: str = Field(max_length=200)


@router.post("/api/projects/claim")
async def claim_project(
    body: Claim,
    request: Request,
    user: accounts.User = Depends(auth.current_user),
    settings: Settings = Depends(get_settings),
) -> dict:
    """Moves a project kept before accounts existed into the signed-in user's account, once, given its project key
    (#154). Without this, turning accounts on would lock every such project away for good. A project that already
    has an owner cannot be claimed, and a wrong key gets the same answer as a missing project."""
    from app.services.session_access import META_KEY, token_matches
    from app.services.session_store import is_session_id

    auth.check_attempts(request, user.email)
    not_found = AccountError("No unclaimed project matches that id and key.", "not_found", 404)
    if not is_session_id(body.session_id):
        raise not_found
    meta = read_session_meta(settings.upload_dir, body.session_id)
    owner = await asyncio.to_thread(accounts.owner_of, settings.data_dir, body.session_id)
    if meta is None or owner is not None or not token_matches(body.key, meta.get(META_KEY)):
        auth.record_failure(request, user.email)
        raise not_found
    await asyncio.to_thread(accounts.record_owner, settings.data_dir, body.session_id, user.id)
    return {"claimed": body.session_id}
