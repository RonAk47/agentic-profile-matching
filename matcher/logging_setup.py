"""key=value logging. Never log resume text or secrets, only ids and counts."""

from __future__ import annotations

import logging
import sys

_FORMAT = "ts=%(asctime)s level=%(levelname)s logger=%(name)s msg=%(message)s"
_NOISY = ("httpx", "httpcore", "openai", "groq", "chromadb", "urllib3", "mcp")


class _WithholdMcpPayloads(logging.Filter):
    """The MCP SDK logs raw message bodies when validation fails, and they can hold resume text or
    search queries. Keep the event, its source and the exception type; drop the content."""

    def filter(self, record: logging.LogRecord) -> bool:
        # mcp.shared.session logs through the root logger, so the name alone is not enough.
        from_sdk = record.name.split(".")[0] == "mcp" or (
            record.name == "root" and record.module == "session"
        )
        if from_sdk:
            error = record.exc_info[0].__name__ if record.exc_info and record.exc_info[0] else "-"
            record.msg = "mcp_sdk_event source=%s:%d error=%s detail=withheld"
            record.args = (record.module, record.lineno, error)
            record.exc_info = record.exc_text = record.stack_info = None
        return True


def configure_logging(level: str | None = None) -> None:
    from matcher.config import get_settings

    resolved = (level or get_settings().log_level).upper()
    logging.basicConfig(level=resolved, format=_FORMAT, stream=sys.stderr, force=True)
    for handler in logging.getLogger().handlers:
        handler.addFilter(_WithholdMcpPayloads())
    # Third-party HTTP clients log full request lines at INFO; keep them quiet.
    for name in _NOISY:
        logging.getLogger(name).setLevel(max(logging.WARNING, logging.getLevelName(resolved)))
