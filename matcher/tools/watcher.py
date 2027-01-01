"""Detects added, changed and removed resumes by polling the folder."""

from __future__ import annotations

import logging
import secrets
from collections import OrderedDict
from dataclasses import dataclass, field

import anyio
from anyio import to_thread

from matcher.tools.fs_tools import FileSandbox, NotFoundError

log = logging.getLogger(__name__)

_MAX_CURSORS = 20

Signature = tuple[str, int, int]  # file name, mtime, size


@dataclass(frozen=True)
class _Snapshot:
    known: dict[str, Signature]
    # Unreported differences: signature (None = removed) and when it was first seen.
    pending: dict[str, tuple[Signature | None, float]] = field(default_factory=dict)


class ResumeWatcher:
    def __init__(self, sandbox: FileSandbox) -> None:
        self._sandbox = sandbox
        self._snapshots: OrderedDict[str, _Snapshot] = OrderedDict()

    async def watch(self, cursor: str | None, timeout_seconds: float) -> dict:
        settings = self._sandbox.settings
        deadline = anyio.current_time() + min(max(0.0, timeout_seconds), settings.watch_max_seconds)
        if cursor is None:
            known, pending = await to_thread.run_sync(self._scan), {}
        else:
            snapshot = self._restore(cursor)
            known, pending = snapshot.known, snapshot.pending

        while True:
            current = await to_thread.run_sync(self._scan)
            now = anyio.current_time()
            pending = _differences(known, current, pending, now)
            # A file still being copied keeps changing, so it never settles.
            ready = {
                cid: signature
                for cid, (signature, since) in pending.items()
                if now - since >= settings.watch_settle_seconds
            }
            timed_out = now >= deadline
            if timed_out or (ready and len(ready) == len(pending)):
                break
            await anyio.sleep(min(settings.watch_poll_seconds, deadline - now))

        return self._report(known, pending, ready, timed_out)

    def _report(self, known, pending, ready, timed_out) -> dict:
        removed = sorted(cid for cid, signature in ready.items() if signature is None)
        added = sorted(cid for cid in ready if cid not in known)
        changed = sorted(ready.keys() - set(removed) - set(added))
        updated = {cid: sig for cid, sig in {**known, **ready}.items() if sig is not None}
        waiting = {cid: entry for cid, entry in pending.items() if cid not in ready}
        log.info(
            "event=watch_directory added=%d changed=%d removed=%d pending=%d",
            len(added),
            len(changed),
            len(removed),
            len(waiting),
        )
        return {
            "added": added,
            "changed": changed,
            "removed": removed,
            "pending": len(waiting),
            "timed_out": timed_out,
            "cursor": self._save(_Snapshot(updated, waiting)),
        }

    def _scan(self) -> dict[str, Signature]:
        # An unmounted folder must not look like every resume was deleted.
        if not self._sandbox.resumes_dir.is_dir():
            raise NotFoundError("the resumes folder does not exist")
        found = {}
        for cid, path in self._sandbox.resume_files(log_skips=False).items():
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            found[cid] = (path.name, stat.st_mtime_ns, stat.st_size)
        return found

    def _save(self, snapshot: _Snapshot) -> str:
        cursor = secrets.token_hex(8)
        self._snapshots[cursor] = snapshot
        while len(self._snapshots) > _MAX_CURSORS:
            self._snapshots.popitem(last=False)
        return cursor

    def _restore(self, cursor: str) -> _Snapshot:
        # Used cursors are kept, so a client that lost a response can ask again.
        if cursor not in self._snapshots:
            raise NotFoundError("unknown or expired cursor; call again without one")
        self._snapshots.move_to_end(cursor)
        return self._snapshots[cursor]


def _differences(known, current, pending, now):
    result = {}
    for cid in known.keys() | current.keys():
        signature = current.get(cid)
        if signature == known.get(cid):
            continue
        seen = pending.get(cid)
        result[cid] = seen if seen and seen[0] == signature else (signature, now)
    return result
