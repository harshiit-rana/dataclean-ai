"""POST /api/upload -- REAL. PRD FR-01..09, NFR-01, NFR-12, NFR-13."""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, UploadFile

from app.api import limits
from app.config import Settings, get_settings
from app.core.errors import FileTooLargeError, UnsupportedFileTypeError
from app.dependencies import require_active_user
from app.services import accounts
from app.models.api_schemas import UploadResponse
from app.services.encoding import read_csv_bytes
from app.services.session_access import META_KEY, issue_token
from app.services.session_store import (
    new_session_id,
    record_dataset_version,
    save_uploaded_csv,
    write_session_meta,
)

router = APIRouter()


@router.post("/api/upload", response_model=UploadResponse, dependencies=[Depends(limits.limit_uploads)])
async def upload_csv(
    file: UploadFile,
    settings: Settings = Depends(get_settings),
    user: Optional[accounts.User] = Depends(require_active_user),
) -> UploadResponse:
    name = (file.filename or "").lower()
    is_workbook = name.endswith(".xlsx")
    is_json = name.endswith(".json") or name.endswith(".jsonl")
    if not (name.endswith(".csv") or is_workbook or is_json):
        raise UnsupportedFileTypeError()

    raw_bytes = await file.read()
    if len(raw_bytes) > settings.max_file_size_bytes:
        raise FileTooLargeError(settings.max_file_size_mb)

    converted_from = None
    if is_workbook:
        # The workbook becomes the CSV a CSV upload would have been, before anything else sees it (#163): the stored
        # original.csv, the shape limits and every later step are then the same.
        from app.services import spreadsheet_import

        converted = await asyncio.to_thread(
            spreadsheet_import.to_csv, raw_bytes, max_rows=settings.max_rows, max_columns=settings.max_columns
        )
        raw_bytes = converted.csv_bytes
        converted_from = {
            "format": "xlsx",
            "sheet": converted.sheet,
            "sheets": converted.sheets,
            "formulas_without_values": converted.formulas_without_values,
        }

    if is_json:
        # Records or JSON Lines, flattened one level and turned into CSV the same way (#169).
        from app.services import spreadsheet_import

        converted = await asyncio.to_thread(
            spreadsheet_import.json_to_csv, raw_bytes, max_rows=settings.max_rows, max_columns=settings.max_columns,
            lines=name.endswith(".jsonl"),
        )
        raw_bytes = converted.csv_bytes
        converted_from = {"format": "jsonl" if name.endswith(".jsonl") else "json", "sheet": "", "sheets": [],
                          "formulas_without_values": 0}

    df = read_csv_bytes(raw_bytes)  # raises EmptyFileError / UnparseableCSVError / HeaderOnlyFileError

    session_id = new_session_id()
    save_uploaded_csv(settings.upload_dir, session_id, raw_bytes)
    # The owner is recorded before the id is returned, so there is no moment when the session exists unowned (#154).
    if user is not None:
        await asyncio.to_thread(accounts.record_owner, settings.data_dir, session_id, user.id)

    # Issued unconditionally, enforced only when configured. Handing it out either way means
    # turning enforcement on is a config change rather than a migration.
    token, token_hash = issue_token()

    row_count, column_count = df.shape
    write_session_meta(
        settings.upload_dir,
        session_id,
        {
            "file_name": file.filename,
            "file_size_bytes": len(raw_bytes),
            "row_count": row_count,
            "column_count": column_count,
            "goal_context": None,
            "converted_from": converted_from,
            META_KEY: token_hash,  # the hash only -- the token itself is never stored
        },
    )

    # Version 1 is the upload itself. Everything later -- a cleaning run, an undo, a chat
    # instruction -- appends to this list, and a model or a test-set look names the version it
    # was made on.
    record_dataset_version(settings.upload_dir, session_id, "upload", actions=[])

    return UploadResponse(
        session_id=session_id,
        session_token=token,
        file_name=file.filename or name,
        row_count=row_count,
        column_count=column_count,
        columns=[str(col) for col in df.columns],
        converted_from=converted_from,
    )
