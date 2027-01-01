"""Conversation checkpoints: SQLite for the app, in-memory for tests and one-off scripts."""

from __future__ import annotations

import contextlib
import inspect
import logging
import os
import sqlite3
import uuid
from datetime import UTC, datetime, timedelta

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from matcher import schemas
from matcher.config import Settings

log = logging.getLogger(__name__)

_UUID_EPOCH = datetime(1582, 10, 15, tzinfo=UTC)


def _serializer() -> JsonPlusSerializer:
    # Only our own schema classes (plus LangGraph's safe types) may be deserialized.
    allowed = [
        (schemas.__name__, name)
        for name, obj in vars(schemas).items()
        if inspect.isclass(obj) and obj.__module__ == schemas.__name__
    ]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


def memory_checkpointer() -> InMemorySaver:
    return InMemorySaver(serde=_serializer())


def open_checkpointer(settings: Settings) -> SqliteSaver:
    path = settings.checkpoint_path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Create it owner-only first; SQLite gives the -wal and -shm files the same mode.
    os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
    path.chmod(0o600)
    # SqliteSaver has its own lock, so sharing the connection across threads is safe.
    conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
    conn.execute("PRAGMA secure_delete=ON")
    saver = SqliteSaver(conn, serde=_serializer())
    saver.setup()
    purge_expired(saver, settings.checkpoint_retention_days)
    return saver


def checkpoint_time(checkpoint_id: str) -> datetime:
    # Checkpoint ids are UUIDv6, so they carry their creation time.
    return _UUID_EPOCH + timedelta(microseconds=uuid.UUID(checkpoint_id).time // 10)


def purge_expired(saver: SqliteSaver, days: int, now: datetime | None = None) -> int:
    """Delete conversations idle for more than `days`."""
    cutoff = (now or datetime.now(UTC)) - timedelta(days=days)
    with saver.cursor(transaction=False) as cur:
        rows = cur.execute(
            "SELECT thread_id, MAX(checkpoint_id) FROM checkpoints GROUP BY thread_id"
        ).fetchall()
    expired = [thread for thread, latest in rows if checkpoint_time(latest) < cutoff]
    for thread in expired:
        saver.delete_thread(thread)
    if expired:
        _truncate_wal(saver)
    log.info("event=checkpoints_purged expired=%d kept=%d", len(expired), len(rows) - len(expired))
    return len(expired)


def delete_conversation(saver: SqliteSaver, thread_id: str) -> None:
    saver.delete_thread(thread_id)
    _truncate_wal(saver)
    log.info("event=conversation_deleted")


def _truncate_wal(saver: SqliteSaver) -> None:
    # Deleted text would otherwise stay readable in the -wal file until the next checkpoint.
    with (
        contextlib.suppress(sqlite3.OperationalError),
        saver.cursor(transaction=False) as cur,
    ):
        cur.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def parse_thread_id(value: str | None) -> str | None:
    """Accept only the UUID4 ids the app creates."""
    try:
        parsed = uuid.UUID(value or "")
    except ValueError:
        return None
    return str(parsed) if parsed.version == 4 else None
