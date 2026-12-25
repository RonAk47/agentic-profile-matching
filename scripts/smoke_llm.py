"""Phase 0 smoke check: does each configured provider answer, return structured output,
and call tools? Run:  .venv/bin/python scripts/smoke_llm.py

Prints only provider/model names and pass/fail. Never prints keys. Exits non-zero if the
primary provider fails any capability, since the agent depends on all three.
"""

from __future__ import annotations

import sys
import time

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from matcher.config import get_settings
from matcher.llm import provider_models
from matcher.logging_setup import configure_logging


class SkillSplit(BaseModel):
    must_have: list[str] = Field(description="Required skills")
    nice_to_have: list[str] = Field(description="Optional skills")


@tool
def lookup_candidate(candidate_id: str) -> str:
    """Look up a candidate profile by id."""
    return f"profile for {candidate_id}"


JD = "We need a backend engineer. Python and PostgreSQL are required; Kubernetes is a plus."


def _check(name: str, fn) -> bool:
    start = time.perf_counter()
    try:
        detail = fn()
        print(f"    PASS  {name:<18} {time.perf_counter() - start:5.1f}s  {detail}")
        return True
    except Exception as exc:  # smoke script: report any failure, keep going
        print(f"    FAIL  {name:<18} {type(exc).__name__}: {str(exc)[:160]}")
        return False


def main() -> int:
    configure_logging("WARNING")
    settings = get_settings()
    results: list[bool] = []

    for i, model in enumerate(provider_models(settings)):
        label = getattr(model, "model_name", None) or getattr(model, "model", "?")
        print(f"[{'primary' if i == 0 else 'fallback'}] {type(model).__name__} / {label}")

        ok = [
            _check("chat", lambda m=model: m.invoke("Reply with exactly: OK").content.strip()[:40]),
            _check(
                "structured_output",
                lambda m=model: m.with_structured_output(SkillSplit).invoke(
                    f"Split the skills in this job description.\n{JD}"
                ),
            ),
            _check(
                "tool_calling",
                lambda m=model: _tool_call(m),
            ),
        ]
        results.append(all(ok))

    if not results or not results[0]:
        print("Primary provider failed a required capability.")
        return 1
    if not all(results):
        print("WARNING: a fallback provider failed; the agent works but without that fallback.")
    return 0


def _tool_call(model) -> str:
    msg = model.bind_tools([lookup_candidate]).invoke("Look up candidate cand_042.")
    if not msg.tool_calls:
        raise AssertionError("model answered without calling the tool")
    call = msg.tool_calls[0]
    return f"{call['name']}({call['args']})"


if __name__ == "__main__":
    sys.exit(main())
