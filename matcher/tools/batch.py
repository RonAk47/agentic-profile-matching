"""Extract many resumes in one call."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any, NamedTuple

import anyio
from anyio import to_thread

from matcher.loaders import ExtractedDocument, text_hash
from matcher.mcp_runtime import describe_error
from matcher.tools.fs_tools import FileSandbox, SandboxError

log = logging.getLogger(__name__)

Progress = Callable[[int, int], Awaitable[None]]


class _Extracted(NamedTuple):
    doc: ExtractedDocument
    text_sha: str
    rendered: str | None


async def process_batch(
    sandbox: FileSandbox, candidate_ids: list[str], include_text: bool, on_progress: Progress
) -> dict[str, Any]:
    settings = sandbox.settings
    ids = list(dict.fromkeys(candidate_ids))
    if not 1 <= len(ids) <= settings.batch_max_files:
        raise SandboxError(f"pass 1-{settings.batch_max_files} candidate_ids, got {len(ids)}")

    files = await to_thread.run_sync(sandbox.resume_files)
    limiter = anyio.CapacityLimiter(settings.batch_concurrency)
    outcomes: dict[str, _Extracted | Exception] = {}

    def extract(cid: str) -> _Extracted:
        doc = sandbox.load(cid, files)
        return _Extracted(doc, text_hash(doc.text), sandbox.render(doc) if include_text else None)

    async def process(cid: str) -> None:
        try:
            outcomes[cid] = await to_thread.run_sync(extract, cid, limiter=limiter)
        except Exception as exc:  # one bad file must not fail the batch
            outcomes[cid] = exc
        await on_progress(len(outcomes), len(ids))

    async with anyio.create_task_group() as group:
        for cid in ids:
            group.start_soon(process, cid)

    results = []
    failed = 0
    budget = settings.batch_max_chars
    for cid in ids:
        outcome = outcomes[cid]
        if isinstance(outcome, Exception):
            failed += 1
            code, message = describe_error(outcome)
            results.append(
                {"candidate_id": cid, "status": "error", "error_code": code, "message": message}
            )
            continue
        item: dict[str, Any] = {
            "candidate_id": cid,
            "status": "ok",
            "chars": len(outcome.doc.text),
            "text_sha": outcome.text_sha,
            "quality": outcome.doc.quality,
            "warnings": list(outcome.doc.warnings),
        }
        if outcome.rendered is not None:
            if len(outcome.rendered) <= budget:
                budget -= len(outcome.rendered)
                item["text"] = outcome.rendered
            else:
                item["text_omitted"] = True
        results.append(item)

    log.info("event=batch_process files=%d failed=%d", len(ids), failed)
    return {"succeeded": len(ids) - failed, "failed": failed, "results": results}
