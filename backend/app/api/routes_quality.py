"""GET /api/quality/{session_id} -- the file's health in four measured parts (#157).

Computed on demand from the file as it stands, like the readiness verdict: undo and chat edits rewrite cleaned.csv
after the graph has finished, so a stored score would go stale exactly when someone is looking at it. Once cleaning
has run, the original file is scored too, so the page can show what the cleaning changed.
"""

from __future__ import annotations

import asyncio

import pandas as pd
from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.core.errors import SessionNotFoundError, UnparseableCSVError
from app.services import data_health
from app.services.session_store import read_session_meta, session_dir

router = APIRouter()


def _score(path) -> dict:
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise UnparseableCSVError() from exc
    return data_health.assess(frame)


@router.get("/api/quality/{session_id}")
async def get_quality(session_id: str, settings: Settings = Depends(get_settings)) -> dict:
    if read_session_meta(settings.upload_dir, session_id) is None:
        raise SessionNotFoundError(session_id)
    directory = session_dir(settings.upload_dir, session_id)
    cleaned = directory / "cleaned.csv"
    original = await asyncio.to_thread(_score, directory / "original.csv")
    if not cleaned.exists():
        return {"session_id": session_id, "current": original, "original": None}
    current = await asyncio.to_thread(_score, cleaned)
    return {"session_id": session_id, "current": current, "original": original}


def _sensitive(path) -> list[dict]:
    from app.services import sensitive_data

    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise UnparseableCSVError() from exc
    return [finding.as_dict() for finding in sensitive_data.scan(frame)]


@router.get("/api/privacy/{session_id}")
async def get_privacy(session_id: str, settings: Settings = Depends(get_settings)) -> dict:
    """Columns that look personal (#159), and what the AI provider is sent about the file, from this server's own
    settings rather than a claim: whether quoted values of those columns are masked, and which provider it is."""
    if read_session_meta(settings.upload_dir, session_id) is None:
        raise SessionNotFoundError(session_id)
    findings = await asyncio.to_thread(_sensitive, session_dir(settings.upload_dir, session_id) / "original.csv")
    return {
        "session_id": session_id,
        "sensitive_columns": findings,
        "masking": settings.mask_sensitive_values,
        "provider": settings.llm_provider,
        "sent_to_provider": [
            "the file name and its column names",
            "your stated goal",
            "the issues found, with their counts and the few values they quote"
            + (" (masked for the columns listed here)" if settings.mask_sensitive_values else ""),
            "the fixes applied, and anything you type into the cleaning chat",
        ],
        "never_sent": ["the file itself or its rows", "anything during training, evaluation or applying a model"],
    }


def _current_frame(settings: Settings, session_id: str) -> pd.DataFrame:
    directory = session_dir(settings.upload_dir, session_id)
    cleaned = directory / "cleaned.csv"
    try:
        return pd.read_csv(cleaned if cleaned.exists() else directory / "original.csv")
    except Exception as exc:
        raise UnparseableCSVError() from exc


@router.get("/api/columns/{session_id}")
async def get_columns(session_id: str, settings: Settings = Depends(get_settings)) -> dict:
    """Every column's suspected meaning and counts (#158), over the file as it stands."""
    from app.services import column_profiles

    if read_session_meta(settings.upload_dir, session_id) is None:
        raise SessionNotFoundError(session_id)
    frame = await asyncio.to_thread(_current_frame, settings, session_id)
    return {"session_id": session_id, "rows": len(frame), "columns": await asyncio.to_thread(column_profiles.overview, frame)}


@router.get("/api/columns/{session_id}/profile")
async def get_column_profile(session_id: str, column: str, settings: Settings = Depends(get_settings)) -> dict:
    """One column over the whole file (#158): meaning, top values, spread, histogram, where its gaps are."""
    from app.core.errors import AppError
    from app.services import column_profiles

    if read_session_meta(settings.upload_dir, session_id) is None:
        raise SessionNotFoundError(session_id)
    frame = await asyncio.to_thread(_current_frame, settings, session_id)
    if column not in frame.columns:
        error = AppError("No such column", f"The file has no column named {column!r}.", code="no_such_column")
        error.status_code = 404
        raise error
    return await asyncio.to_thread(column_profiles.profile, frame, column)


@router.get("/api/whatif/{session_id}")
async def get_whatif(session_id: str, column: str, issue_type: str, settings: Settings = Depends(get_settings)) -> dict:
    """Each alternative fix for one finding, run on a copy of the file (#165). Nothing is written."""
    from app.core.errors import AppError
    from app.services import whatif

    meta = read_session_meta(settings.upload_dir, session_id)
    if meta is None:
        raise SessionNotFoundError(session_id)
    frame = await asyncio.to_thread(_current_frame, settings, session_id)
    if column not in frame.columns:
        error = AppError("No such column", f"The file has no column named {column!r}.", code="no_such_column")
        error.status_code = 404
        raise error
    target = ((meta.get("goal_context") or {}).get("target_column") or "").strip() or None
    return await asyncio.to_thread(whatif.simulate, frame, column, issue_type, target)
