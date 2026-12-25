"""Trying the app without Redis: CHECKPOINTER=memory."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.graph.checkpointer import MemoryCheckpointerError, build_checkpointer


@pytest.fixture
def memory(monkeypatch):
    monkeypatch.setenv("CHECKPOINTER", "memory")
    monkeypatch.setenv("JOB_RUNNER", "inline")
    monkeypatch.setenv("REDIS_PORT", "1")  # nothing listens there: Redis must not be needed
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_the_app_starts_and_is_ready_with_no_redis(memory):
    from app.main import app

    with TestClient(app) as client:
        body = client.get("/health/ready").json()
        assert body == {"status": "ready", "redis": "not used", "graph": "ok"}


def test_it_keeps_a_threads_checkpoints_between_calls(memory):
    from langgraph.checkpoint.base import empty_checkpoint

    async def roundtrip():
        async with build_checkpointer(get_settings()) as saver:
            config = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
            await saver.aput(config, empty_checkpoint(), {"source": "input", "step": 0}, {})
            return await saver.aget_tuple(config)

    assert asyncio.run(roundtrip()) is not None


def test_a_separate_worker_cannot_share_memory_and_is_refused(monkeypatch):
    monkeypatch.setenv("CHECKPOINTER", "memory")
    monkeypatch.setenv("JOB_RUNNER", "worker")
    get_settings.cache_clear()

    async def enter():
        async with build_checkpointer(get_settings()):
            pass

    with pytest.raises(MemoryCheckpointerError, match="JOB_RUNNER=inline"):
        asyncio.run(enter())
    get_settings.cache_clear()


def test_a_local_run_from_backend_reads_the_repos_env(tmp_path, monkeypatch):
    """The README has you create .env at the repo root and run the backend from backend/."""
    from app.config import Settings

    root, backend = tmp_path, tmp_path / "backend"
    backend.mkdir()
    (root / ".env").write_text("LLM_PROVIDER=groq\nGROQ_API_KEY=from-root\n", encoding="utf-8")
    monkeypatch.chdir(backend)
    for name in ("LLM_PROVIDER", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", ("../.env", ".env"))  # conftest turns them off
    settings = Settings()
    assert settings.llm_provider == "groq" and settings.groq_api_key == "from-root"
    (backend / ".env").write_text("GROQ_API_KEY=from-backend\n", encoding="utf-8")
    assert Settings().groq_api_key == "from-backend"  # a backend/.env wins


def test_a_retired_model_is_explained_as_a_setting_to_change():
    from app.graph.nodes.explanation_agent import _readable_failure

    class NotFoundError(Exception):
        pass

    error = NotFoundError("Error code: 404 - {'error': {'message': 'The model `old` does not exist', 'code': 'model_not_found'}}")
    message = _readable_failure(error, 0, 7)
    assert "GROQ_MODEL" in message and "No suggestions were written." in message
