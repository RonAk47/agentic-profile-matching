"""Telemetry and logging: outcomes are recorded, content never is."""

import logging

import pytest

from matcher.logging_setup import _WithholdMcpPayloads
from matcher.telemetry import observe


def test_success_records_duration_and_fields(caplog):
    with caplog.at_level(logging.INFO), observe("thing", count=3):
        pass
    assert "event=thing outcome=ok error=- duration_ms=" in caplog.text
    assert "count=3" in caplog.text


def test_failure_logs_type_not_message_and_reraises(caplog):
    with pytest.raises(ValueError, match="private text"), observe("thing"):
        raise ValueError("private text")
    assert "outcome=error error=ValueError" in caplog.text
    assert "private text" not in caplog.text


@pytest.mark.parametrize(
    ("name", "path", "withheld"),
    [
        ("root", "mcp/shared/session.py", True),
        ("mcp.server.lowlevel.server", "server.py", True),
        ("matcher.rag", "rag.py", False),
        ("mcpherson", "x.py", False),
    ],
)
def test_sdk_payloads_are_withheld(name, path, withheld):
    record = logging.LogRecord(name, logging.ERROR, path, 7, "body: %s", ("private text",), None)
    assert _WithholdMcpPayloads().filter(record)
    assert ("private text" not in record.getMessage()) is withheld
