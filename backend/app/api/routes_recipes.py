"""Cleaning recipes (#168): a session's steps saved by name, and run on any new file.

- POST   /api/recipes            {session_id, name}: freeze the session's applied steps with what each learned
                                 (`replay.freeze`) and save them in the user's account. Only from a session they own.
- GET    /api/recipes            the user's recipes, newest first.
- DELETE /api/recipes/{id}
- POST   /api/recipes/{id}/run   a CSV or .xlsx file cleaned with the recipe (`replay.apply`): the cleaned file and what
                                 each step did, including every row a step dropped. Nothing is stored.

Account routes: every one needs a signed-in user (test_route_access.py), and a recipe is reached only by its owner.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, Request, UploadFile
from pydantic import BaseModel, Field

from app.api import auth
from app.config import Settings, get_settings
from app.core.errors import AppError, FileTooLargeError, UnparseableCSVError, UnsupportedFileTypeError
from app.dependencies import get_graph_if_any
from app.services import accounts, replay
from app.services.encoding import read_csv_bytes
from app.services.session_store import is_session_id, read_session_meta, session_dir

router = APIRouter()


class RecipeError(AppError):
    def __init__(self, detail: str, code: str, status: int = 400):
        super().__init__("Recipe", detail, code=code)
        self.status_code = status


class NewRecipe(BaseModel):
    session_id: str = Field(max_length=64)
    name: str = Field(min_length=1, max_length=80)


def _steps_of(entries: list[dict]) -> list[replay.Step]:
    return [replay.Step(**{k: v for k, v in e.items() if k in {f.name for f in dataclasses.fields(replay.Step)}})
            for e in entries]


@router.post("/api/recipes", status_code=201)
async def save_recipe(
    body: NewRecipe, request: Request, user: accounts.User = Depends(auth.current_user),
    settings: Settings = Depends(get_settings), graph=Depends(get_graph_if_any),
) -> dict:
    not_found = RecipeError("No session of yours has that id.", "not_found", 404)
    if not is_session_id(body.session_id):
        raise not_found
    owner = await asyncio.to_thread(accounts.owner_of, settings.data_dir, body.session_id)
    meta = read_session_meta(settings.upload_dir, body.session_id)
    if meta is None or owner != user.id:
        raise not_found
    action_log: list[dict] = []
    if graph is not None:
        from app.graph.checkpointer import thread_config

        state = await graph.aget_state(thread_config(body.session_id))
        action_log = list((state.values or {}).get("action_log", []))
    if not any(a.get("status") == "applied" for a in action_log):
        raise RecipeError("This session has no applied cleaning steps to save yet.", "no_steps")
    try:
        original = await asyncio.to_thread(pd.read_csv, session_dir(settings.upload_dir, body.session_id) / "original.csv")
    except Exception as exc:
        raise UnparseableCSVError() from exc
    steps, _ = await asyncio.to_thread(replay.freeze, original, action_log)
    saved = await asyncio.to_thread(
        accounts.save_recipe, settings.data_dir, user.id, body.name.strip(),
        [dataclasses.asdict(s) for s in steps], str(meta.get("file_name") or ""),
    )
    return {"recipe": saved}


@router.get("/api/recipes")
async def list_recipes(user: accounts.User = Depends(auth.current_user), settings: Settings = Depends(get_settings)) -> dict:
    return {"recipes": await asyncio.to_thread(accounts.recipes_of, settings.data_dir, user.id)}


@router.delete("/api/recipes/{recipe_id}")
async def delete_recipe(recipe_id: str, user: accounts.User = Depends(auth.current_user),
                        settings: Settings = Depends(get_settings)) -> dict:
    if not await asyncio.to_thread(accounts.delete_recipe, settings.data_dir, user.id, recipe_id[:64]):
        raise RecipeError("You have no recipe with that id.", "not_found", 404)
    return {"deleted": recipe_id}


@router.post("/api/recipes/{recipe_id}/run")
async def run_recipe(
    recipe_id: str, file: UploadFile, target_column: Optional[str] = None,
    user: accounts.User = Depends(auth.current_user), settings: Settings = Depends(get_settings),
) -> dict:
    found = await asyncio.to_thread(accounts.recipe, settings.data_dir, user.id, recipe_id[:64])
    if found is None:
        raise RecipeError("You have no recipe with that id.", "not_found", 404)
    name = (file.filename or "").lower()
    if not (name.endswith(".csv") or name.endswith(".xlsx")):
        raise UnsupportedFileTypeError()
    raw = await file.read()
    if len(raw) > settings.max_file_size_bytes:
        raise FileTooLargeError(settings.max_file_size_mb)
    if name.endswith(".xlsx"):
        from app.services import spreadsheet_import

        raw = (await asyncio.to_thread(
            spreadsheet_import.to_csv, raw, max_rows=settings.max_rows, max_columns=settings.max_columns
        )).csv_bytes
    new = read_csv_bytes(raw)
    applied = await asyncio.to_thread(replay.apply, new, _steps_of(found["steps"]), target_column=target_column)
    from app.services import spreadsheet_safe

    # A download a spreadsheet will open, neutralised like every other (#112).
    cleaned_csv = spreadsheet_safe.frame_csv_text(applied.frame)
    return {
        "recipe": {"id": found["id"], "name": found["name"]},
        "file_name": file.filename,
        "rows_in": int(len(new)),
        "rows_out": int(len(applied.frame)),
        "steps": [s.as_dict() for s in applied.steps],
        "dropped": [{"row": int(r) + 2, "why": why} for r, why in list(applied.dropped.items())[:50]],
        "dropped_count": len(applied.dropped),
        "cleaned_csv": cleaned_csv,
    }
