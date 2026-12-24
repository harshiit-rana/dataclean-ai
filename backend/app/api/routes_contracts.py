"""Data contracts (#162): save what the session's file looks like, and check new files against it.

- POST /api/contract/{id}: build the contract from the file as it stands (cleaned if cleaning ran) and the session's
  approved rules, and keep it in the session's folder (`contract.json`), so it is deleted with the session.
- GET  /api/contract/{id}: the saved contract, as JSON anyone can keep beside the data.
- POST /api/contract/{id}/check: a CSV or .xlsx file checked against it; nothing is stored.
"""

from __future__ import annotations

import asyncio
import json

import pandas as pd
from fastapi import APIRouter, Depends, UploadFile

from app.config import Settings, get_settings
from app.core.errors import AppError, FileTooLargeError, SessionNotFoundError, UnparseableCSVError, UnsupportedFileTypeError
from app.services import contracts
from app.services.encoding import read_csv_bytes
from app.services.session_store import read_session_meta, session_dir

router = APIRouter()
FILE = "contract.json"


class NoContractError(AppError):
    status_code = 404

    def __init__(self):
        super().__init__("No contract yet", "Save a contract from this session first.", code="no_contract")


def _meta(settings: Settings, session_id: str) -> dict:
    meta = read_session_meta(settings.upload_dir, session_id)
    if meta is None:
        raise SessionNotFoundError(session_id)
    return meta


@router.post("/api/contract/{session_id}")
async def save_contract(session_id: str, settings: Settings = Depends(get_settings)) -> dict:
    from app.api.routes_rules import stored_rules

    meta = _meta(settings, session_id)
    directory = session_dir(settings.upload_dir, session_id)
    cleaned = directory / "cleaned.csv"
    source = cleaned if cleaned.exists() else directory / "original.csv"
    try:
        frame = await asyncio.to_thread(pd.read_csv, source)
    except Exception as exc:
        raise UnparseableCSVError() from exc
    contract = contracts.build(
        frame, rules=stored_rules(meta), name=str(meta.get("project_name") or meta.get("file_name") or ""),
        source="the cleaned file" if cleaned.exists() else "the uploaded file",
    )
    (directory / FILE).write_text(json.dumps(contract, indent=2), encoding="utf-8")
    return contract


@router.get("/api/contract/{session_id}")
async def get_contract(session_id: str, settings: Settings = Depends(get_settings)) -> dict:
    _meta(settings, session_id)
    path = session_dir(settings.upload_dir, session_id) / FILE
    if not path.exists():
        raise NoContractError()
    return json.loads(path.read_text(encoding="utf-8"))


@router.post("/api/contract/{session_id}/check")
async def check_against_contract(session_id: str, file: UploadFile, settings: Settings = Depends(get_settings)) -> dict:
    contract = await get_contract(session_id, settings)
    name = (file.filename or "").lower()
    if not (name.endswith(".csv") or name.endswith(".xlsx")):
        raise UnsupportedFileTypeError()
    raw = await file.read()
    if len(raw) > settings.max_file_size_bytes:
        raise FileTooLargeError(settings.max_file_size_mb)
    if name.endswith(".xlsx"):
        from app.services import spreadsheet_import

        converted = await asyncio.to_thread(
            spreadsheet_import.to_csv, raw, max_rows=settings.max_rows, max_columns=settings.max_columns
        )
        raw = converted.csv_bytes
    frame = read_csv_bytes(raw)
    report = await asyncio.to_thread(contracts.check, contract, frame)
    return {"session_id": session_id, "file_name": file.filename, **report}
