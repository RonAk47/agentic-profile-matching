"""Opt-in SQLite cache for LLM responses, used to make repeat scenario runs fast."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core._api import LangChainBetaWarning
from langchain_core.caches import BaseCache
from langchain_core.globals import set_llm_cache
from langchain_core.load import dumps, loads
from langchain_core.outputs import ChatGeneration, Generation
from pydantic import BaseModel

log = logging.getLogger(__name__)


def _storable(gen: Generation) -> Generation:
    # OpenAI-style structured output keeps the parsed Pydantic object on the message, which
    # LangChain can't revive. Its parser also accepts a plain dict, so store that instead.
    if not isinstance(gen, ChatGeneration):
        return gen
    parsed = gen.message.additional_kwargs.get("parsed")
    if not isinstance(parsed, BaseModel):
        return gen
    kwargs = {**gen.message.additional_kwargs, "parsed": parsed.model_dump(mode="json")}
    return gen.model_copy(
        update={"message": gen.message.model_copy(update={"additional_kwargs": kwargs})}
    )


class SQLiteLLMCache(BaseCache):
    """Keyed on a hash of (prompt, model config); stores generations as LangChain JSON."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        with self._lock, self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )

    @staticmethod
    def _key(prompt: str, llm_string: str) -> str:
        return hashlib.sha256(f"{llm_string}\x00{prompt}".encode()).hexdigest()

    def lookup(self, prompt: str, llm_string: str) -> Sequence[Generation] | None:
        key = self._key(prompt, llm_string)
        with self._lock:
            row = self._conn.execute("SELECT value FROM llm_cache WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        try:
            # Only langchain_core message/output classes may be revived from the file.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", LangChainBetaWarning)
                return loads(row[0], allowed_objects="core")
        except Exception as exc:
            log.warning("llm_cache_unreadable error=%s", type(exc).__name__)
            return None

    def update(self, prompt: str, llm_string: str, return_val: Sequence[Generation]) -> None:
        key = self._key(prompt, llm_string)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache (key, value) VALUES (?, ?)",
                (key, dumps([_storable(g) for g in return_val])),
            )

    def clear(self, **kwargs: Any) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM llm_cache")


def enable_llm_cache(path: Path) -> SQLiteLLMCache:
    cache = SQLiteLLMCache(path)
    set_llm_cache(cache)
    log.info("llm_cache_enabled")
    return cache
