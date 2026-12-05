"""FastAPI dependency providers."""

from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import Annotated, Optional

import redis.asyncio as redis_asyncio
from fastapi import Depends, Header, Request
from langchain_core.language_models.chat_models import BaseChatModel

from app.api.auth import NotSignedInError, optional_user
from app.config import Settings, get_settings
from app.core.errors import AppError
from app.services import accounts
from app.core.errors import SessionAccessDeniedError, SessionNotFoundError
from app.services.llm_client import get_llm_client as _get_llm_client
from app.services.session_access import META_KEY, token_matches
from app.services.session_store import KEPT_KEY, is_session_id, read_session_meta, session_dir, touch_session


@lru_cache
def _redis_pool(redis_url: str) -> redis_asyncio.ConnectionPool:
    return redis_asyncio.ConnectionPool.from_url(redis_url)


def get_redis(settings: Settings = Depends(get_settings)) -> redis_asyncio.Redis:
    pool = _redis_pool(settings.redis_url)
    return redis_asyncio.Redis(connection_pool=pool)


def get_llm_client(settings: Settings = Depends(get_settings)) -> BaseChatModel:
    return _get_llm_client(settings, streaming=True)


def get_session_dir(session_id: str, settings: Settings = Depends(get_settings)):
    return session_dir(settings.upload_dir, session_id)


def get_graph(request: Request):
    """The compiled LangGraph workflow, built once at startup (see main.py's lifespan)
    with a Redis checkpointer whose lifecycle spans the whole app -- not per-request."""
    return request.app.state.graph


def get_graph_if_any(request: Request):
    """The workflow if the app has one, else None.

    For routes that can do their job without it and use it only to say more -- the model
    routes read the action log to flag whole-file fixes, but training must never depend on
    Redis being reachable. `get_graph` is for routes that cannot work without it.
    """
    return getattr(request.app.state, "graph", None)


async def verify_session_access(
    session_id: str,
    request: Request,
    x_session_token: Annotated[str | None, Header()] = None,
    settings: Settings = Depends(get_settings),
) -> str:
    """Guards every route scoped to a single session.

    Knowing the session id must not be enough to read the data behind it -- see
    services/session_access.py. Attached at the router in main.py rather than per-route, so a
    session route added later cannot ship without it.

    A session created before tokens were switched on has no stored hash. Those are allowed
    through rather than locked out, so enabling the setting doesn't strand work in progress.

    It is also where a session is kept alive and where an expired one is turned away. Every guarded request
    touches the session's activity marker, so reading a session keeps its files for the retention period, in step
    with its checkpoint (#118). A session whose files are gone -- swept after the retention period, while its
    checkpoint may live on -- gets the same expired-session answer from every route, instead of some routes working
    from the checkpoint and the downloads failing.
    """
    # Before anything touches the disk: only an id shaped like the ones the server makes can name a session (#114).
    if not is_session_id(session_id):
        raise SessionNotFoundError("that")
    meta = read_session_meta(settings.upload_dir, session_id)
    if meta is None:
        raise SessionNotFoundError(session_id)

    # With accounts (docs/decisions/0005-accounts.md) the only question is whether the signed-in user owns the
    # session; tokens are not used. A session owned by someone else, or by nobody (made before accounts), is "not
    # found": saying "forbidden" would confirm to a stranger that the id exists. Checked before the session is
    # touched, so a stranger's request cannot keep someone else's files alive.
    if settings.accounts_required:
        user = await active_user(await optional_user(request, settings), settings)
        owner = await asyncio.to_thread(accounts.owner_of, settings.data_dir, session_id)
        if owner != user.id:
            raise SessionNotFoundError(session_id)
        touch_session(session_dir(settings.upload_dir, session_id))
        return session_id

    touch_session(session_dir(settings.upload_dir, session_id))

    # A kept project always needs its token, whatever APP_ENV says (#120): it lives until deleted, so the
    # development convenience of open sessions would leave it readable for as long as it exists.
    kept = bool(meta.get(KEPT_KEY))
    if not settings.session_tokens_required and not kept:
        return session_id

    expected = meta.get(META_KEY)
    if not expected and not kept:
        return session_id
    if not token_matches(x_session_token, expected):
        raise SessionAccessDeniedError()
    return session_id


class EmailNotVerifiedError(AppError):
    status_code = 403

    def __init__(self):
        super().__init__(
            "Email not confirmed",
            "Confirm your email address first: open the link we sent you, or send a new one from your account.",
            code="email_unverified",
        )


async def active_user(user: Optional[accounts.User], settings: Settings) -> accounts.User:
    """The signed-in user, allowed to work: signed in, and with a confirmed email if the server requires one."""
    if user is None:
        raise NotSignedInError()
    if settings.require_email_verification and not user.email_verified:
        raise EmailNotVerifiedError()
    return user


async def require_active_user(request: Request, settings: Settings = Depends(get_settings)) -> Optional[accounts.User]:
    """For routes that start something new (the upload): the active user with accounts on, None without."""
    if not settings.accounts_required:
        return None
    return await active_user(await optional_user(request, settings), settings)
