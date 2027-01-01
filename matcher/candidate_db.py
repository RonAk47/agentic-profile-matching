"""Read-only SQLite copy of the candidate profiles, rebuilt whenever the profiles change."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

from matcher.schemas import CandidateProfile, Seniority, canonical_skill
from matcher.tools.fs_tools import NotFoundError, SandboxError

MAX_RESULTS = 50
MAX_SKILLS = 10

_SCHEMA = """
CREATE TABLE candidates (
    candidate_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    years REAL NOT NULL,
    seniority TEXT,
    location TEXT
);
CREATE TABLE skills (
    candidate_id TEXT NOT NULL REFERENCES candidates,
    skill TEXT NOT NULL,
    PRIMARY KEY (candidate_id, skill)
);
CREATE INDEX skills_by_name ON skills (skill);
"""


def write_candidate_db(path: Path, profiles: Mapping[str, CandidateProfile]) -> None:
    """Build a new file and swap it in, so a reader never sees a half-built one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".candidates-", suffix=".tmp")
    os.close(fd)
    rows = list(profiles.values())
    try:
        with closing(sqlite3.connect(tmp)) as db, db:
            db.executescript(_SCHEMA)
            db.executemany(
                "INSERT INTO candidates VALUES (?, ?, ?, ?, ?)",
                [
                    (p.candidate_id, p.name, p.total_years_experience, p.seniority, p.location)
                    for p in rows
                ],
            )
            db.executemany(
                "INSERT INTO skills VALUES (?, ?)",
                [(p.candidate_id, s) for p in rows for s in sorted(set(p.skills))],
            )
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


class CandidateDatabase:
    """Fixed, parameterized queries only. Callers never supply SQL."""

    def __init__(self, path: Path):
        self._path = path

    def query(
        self,
        skills: list[str] | None = None,
        min_years: float | None = None,
        max_years: float | None = None,
        seniority: Seniority | None = None,
        location: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        if not 1 <= limit <= MAX_RESULTS:
            raise SandboxError(f"limit must be between 1 and {MAX_RESULTS}")
        wanted = sorted({canonical_skill(s) for s in skills or []} - {""})
        if len(wanted) > MAX_SKILLS:
            raise SandboxError(f"at most {MAX_SKILLS} skills per query")

        clauses, params = ["1 = 1"], []
        for skill in wanted:
            clauses.append("candidate_id IN (SELECT candidate_id FROM skills WHERE skill = ?)")
            params.append(skill)
        for clause, value in (
            ("years >= ?", min_years),
            ("years <= ?", max_years),
            ("seniority = ?", seniority),
            ("instr(lower(location), lower(?)) > 0", (location or "").strip() or None),
        ):
            if value is not None:
                clauses.append(clause)
                params.append(value)
        where = " AND ".join(clauses)
        with closing(self._connect()) as db:
            # Only the fixed clauses above reach the SQL text; values are bound.
            total = db.execute(
                f"SELECT count(*) FROM candidates WHERE {where}",  # noqa: S608
                params,
            ).fetchone()[0]
            rows = db.execute(
                f"SELECT * FROM candidates WHERE {where} "  # noqa: S608
                "ORDER BY years DESC, candidate_id LIMIT ?",
                [*params, limit],
            ).fetchall()
            return {"total": total, "candidates": [self._record(db, row) for row in rows]}

    def get(self, candidate_id: str) -> dict[str, Any]:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT * FROM candidates WHERE candidate_id = ?", (candidate_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError("no such candidate")
            return self._record(db, row)

    def skill_counts(self, seniority: Seniority | None = None, limit: int = 20) -> dict[str, Any]:
        if not 1 <= limit <= MAX_RESULTS:
            raise SandboxError(f"limit must be between 1 and {MAX_RESULTS}")
        with closing(self._connect()) as db:
            total = db.execute(
                "SELECT count(*) FROM candidates WHERE ?1 IS NULL OR seniority = ?1", (seniority,)
            ).fetchone()[0]
            rows = db.execute(
                "SELECT skill, count(*) AS candidates FROM skills JOIN candidates "
                "USING (candidate_id) WHERE ?1 IS NULL OR seniority = ?1 "
                "GROUP BY skill ORDER BY candidates DESC, skill LIMIT ?2",
                (seniority, limit),
            ).fetchall()
        return {"candidates": total, "skills": [dict(r) for r in rows]}

    def summary(self) -> dict[str, Any]:
        with closing(self._connect()) as db:
            total, average = db.execute(
                "SELECT count(*), round(avg(years), 1) FROM candidates"
            ).fetchone()
            levels = db.execute(
                "SELECT coalesce(seniority, 'unknown'), count(*) FROM candidates GROUP BY 1"
            ).fetchall()
        return {
            "candidates": total,
            "average_years": average,
            "by_seniority": {level: count for level, count in levels},
        }

    def _connect(self) -> sqlite3.Connection:
        if not self._path.is_file():
            raise NotFoundError("the candidate database has not been built yet")
        # mode=ro: even a bug here cannot change the data.
        db = sqlite3.connect(f"{self._path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _record(db: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        skills = db.execute(
            "SELECT skill FROM skills WHERE candidate_id = ? ORDER BY skill",
            (row["candidate_id"],),
        )
        return {**dict(row), "skills": [s["skill"] for s in skills]}
