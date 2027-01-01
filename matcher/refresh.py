"""Keeps candidate profiles and the search index in step with the resume folder, over MCP."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from matcher.candidate_db import write_candidate_db
from matcher.config import Settings
from matcher.loaders import ExtractedDocument, unwrap_untrusted
from matcher.mcp_client import McpCallError, McpClient, McpUnavailableError
from matcher.profiles import (
    CachedProfile,
    extract_profile,
    load_profile_cache,
    save_profile_cache,
)
from matcher.schemas import CandidateProfile
from matcher.telemetry import observe

log = logging.getLogger(__name__)

INDEX_URI = "resumes://index"


class RefreshError(RuntimeError):
    pass


class ProfileStore(Mapping[str, CandidateProfile]):
    """Profiles shared by the graph and the refresher. Updates swap the whole dict, so a
    reader iterating over it never sees a half-applied change."""

    def __init__(self, profiles: dict[str, CandidateProfile]):
        self._profiles = dict(profiles)

    def replace(self, profiles: dict[str, CandidateProfile]) -> None:
        self._profiles = dict(profiles)

    def __getitem__(self, key: str) -> CandidateProfile:
        return self._profiles[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._profiles)

    def __len__(self) -> int:
        return len(self._profiles)

    def items(self):
        return self._profiles.items()

    def values(self):
        return self._profiles.values()


@dataclass(frozen=True)
class RefreshResult:
    added: int = 0
    changed: int = 0
    removed: int = 0
    failed: int = 0
    total: int = 0

    @property
    def any_change(self) -> bool:
        return bool(self.added or self.changed or self.removed)


class ResumeRefresher:
    def __init__(self, settings: Settings, files: McpClient, index: Any, store: ProfileStore):
        self._settings = settings
        self._files = files
        self._index = index
        self._store = store
        self._lock = threading.Lock()

    def refresh(self) -> RefreshResult:
        """Compare every resume with the cached profiles and apply the differences."""
        with self._lock, observe("resume_refresh"):
            result = self._refresh()
        counts = " ".join(f"{k}={v}" for k, v in asdict(result).items())
        log.info("event=resumes_refreshed %s", counts)
        return result

    def _refresh(self) -> RefreshResult:
        listed = {
            r["candidate_id"]: r["file"] for r in json.loads(self._files.read_resource(INDEX_URI))
        }
        cache = load_profile_cache(self._settings.profiles_path)
        # An empty folder is far more likely a bad mount than everyone leaving at once.
        if not listed and cache:
            raise RefreshError("the resume folder is empty, so the existing profiles were kept")

        fresh = {cid: cache[cid] for cid in listed if cid in cache}
        outcomes = self._batch(list(listed), include_text=False)
        stale = [
            cid
            for cid, item in outcomes.items()
            if item["status"] == "ok"
            and (cid not in cache or cache[cid].text_sha != item["text_sha"])
        ]
        texts = self._batch(stale, include_text=True)
        # A file that can't be read right now keeps its last good profile.
        failed = sum(item["status"] != "ok" for item in outcomes.values())
        updated = []
        for cid, item in texts.items():
            if item["status"] != "ok" or "text" not in item:
                failed += 1
                continue
            doc = self._document(cid, listed[cid], item)
            profile = extract_profile(doc, listed[cid])
            fresh[cid] = CachedProfile(profile, item["text_sha"], "heuristic")
            updated.append(cid)

        removed = cache.keys() - fresh.keys()
        if updated or removed:
            save_profile_cache(self._settings.profiles_path, fresh)
        profiles = {cid: c.profile for cid, c in fresh.items()}
        # Always synced: repairs both stores if an earlier run stopped after saving the cache.
        if profiles:
            self._index.sync(profiles)
            write_candidate_db(self._settings.candidate_db_path, profiles)
        self._store.replace(profiles)
        added = sum(cid not in cache for cid in updated)
        return RefreshResult(added, len(updated) - added, len(removed), failed, len(profiles))

    def _batch(self, ids: list[str], *, include_text: bool) -> dict[str, dict]:
        size = self._settings.batch_max_files
        pending = [ids[i : i + size] for i in range(0, len(ids), size)]
        done: dict[str, dict] = {}
        while pending:
            group = pending.pop(0)
            reply = self._files.call_tool(
                "batch_process", {"candidate_ids": group, "include_text": include_text}
            )
            results = {r["candidate_id"]: r for r in json.loads(reply)["results"]}
            omitted = [cid for cid, r in results.items() if r.get("text_omitted")]
            # Over the response budget: ask again, unless nothing at all fitted.
            if omitted and len(omitted) < len(group):
                pending.append(omitted)
                results = {cid: r for cid, r in results.items() if cid not in omitted}
            done.update(results)
        return done

    def _document(self, cid: str, file: str, item: dict) -> ExtractedDocument:
        quality = item["quality"]
        return ExtractedDocument(
            doc_id=cid,
            fmt=file.rsplit(".", 1)[-1].lower(),
            text=unwrap_untrusted("resume", item["text"]),
            quality=quality,
            low_quality=quality < self._settings.low_quality_threshold,
            warnings=tuple(item["warnings"]),
        )


class ResumeWatcher:
    """Background loop: wait on watch_directory, refresh when something changes."""

    def __init__(self, files: McpClient, refresher: ResumeRefresher, *, wait: float = 30):
        self._files = files
        self._refresher = refresher
        self._wait = wait
        self._cursor: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="resume-watcher", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def step(self) -> RefreshResult | None:
        """One wait. Returns the refresh it triggered, or None if nothing changed."""
        first = self._cursor is None
        try:
            reply = json.loads(
                self._files.call_tool(
                    "watch_directory",
                    {"cursor": self._cursor, "timeout_seconds": 0 if first else self._wait},
                )
            )
            # No cursor means changes may have been missed, so compare everything.
            changed = first or reply["added"] or reply["changed"] or reply["removed"]
            result = self._refresher.refresh() if changed else None
        except Exception:
            self._cursor = None
            raise
        self._cursor = reply["cursor"]
        return result

    def _run(self) -> None:
        delay = 1.0
        while not self._stop.is_set():
            try:
                self.step()
                delay = 1.0
            except Exception as exc:  # the loop must outlive any single failure
                level = (
                    logging.WARNING
                    if isinstance(exc, (McpCallError, McpUnavailableError, RefreshError))
                    else logging.ERROR
                )
                log.log(level, "event=resume_watch_failed error=%s", type(exc).__name__)
                self._stop.wait(delay)
                delay = min(delay * 2, 60.0)
