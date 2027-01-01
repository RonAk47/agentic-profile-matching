"""The candidate database: queries, read-only access, and the server over real stdio."""

import json
import sqlite3
from contextlib import closing

import pytest

from matcher.candidate_db import CandidateDatabase, write_candidate_db
from matcher.mcp_client import CANDIDATE_DB_SERVER, McpCallError, McpClient
from matcher.schemas import CandidateProfile
from matcher.tools.fs_tools import NotFoundError, SandboxError


def person(cid, years, skills, seniority=None, location=None):
    return CandidateProfile(
        candidate_id=cid,
        name=f"Person {cid}",
        source_file=f"{cid}.txt",
        total_years_experience=years,
        skills=skills,
        seniority=seniority,
        location=location,
        summary="PRIVATE free text",
    )


PEOPLE = {
    p.candidate_id: p
    for p in (
        person("a", 9, ["Python", "Kafka"], "senior", "Pune, India"),
        person("b", 4, ["Python"], "mid", "Berlin"),
        person("c", 1, ["React"], "junior"),
        person("d", 6, ["Kafka", "Python"], "senior", "100% remote"),
    )
}


@pytest.fixture
def path(settings):
    write_candidate_db(settings.candidate_db_path, PEOPLE)
    return settings.candidate_db_path


@pytest.fixture
def db(path):
    return CandidateDatabase(path)


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({}, "adbc"),
        ({"skills": ["python", "KAFKA"]}, "ad"),
        ({"min_years": 4, "max_years": 6}, "db"),
        ({"seniority": "senior", "location": "INDIA"}, "a"),
        ({"location": "%"}, "d"),  # not a wildcard
        ({"skills": ["cobol"]}, ""),
        ({"location": "' OR 1=1 --"}, ""),
        ({"skills": ["x'); DROP TABLE candidates; --"]}, ""),
    ],
)
def test_filters(db, filters, expected):
    result = db.query(**filters)
    assert "".join(c["candidate_id"] for c in result["candidates"]) == expected
    assert result["total"] == len(expected)


def test_total_counts_matches_beyond_the_limit(db):
    result = db.query(limit=1)
    assert (result["total"], len(result["candidates"])) == (4, 1)


@pytest.mark.parametrize("limit", [0, -1, 51])
def test_limits_are_bounded(db, limit):
    with pytest.raises(SandboxError):
        db.query(limit=limit)
    with pytest.raises(SandboxError):
        db.skill_counts(limit=limit)


def test_statistics(db):
    assert db.skill_counts("senior")["candidates"] == 2
    assert db.skill_counts(limit=1)["skills"] == [{"skill": "python", "candidates": 3}]
    assert db.summary()["by_seniority"] == {"junior": 1, "mid": 1, "senior": 2}


def test_connection_cannot_write(db):
    with closing(db._connect()) as raw, pytest.raises(sqlite3.OperationalError, match="readonly"):
        raw.execute("DELETE FROM candidates")


def test_rebuild_replaces_everything_and_leaves_no_temp_files(db, path):
    write_candidate_db(path, {"b": PEOPLE["b"]})
    assert db.query()["total"] == 1
    assert not list(path.parent.glob(".candidates-*"))


def test_missing_database_is_not_created(settings):
    with pytest.raises(NotFoundError):
        CandidateDatabase(settings.candidate_db_path).query()
    assert not settings.candidate_db_path.exists()


def test_server_tools_resources_and_errors(settings, path):
    with McpClient(settings, CANDIDATE_DB_SERVER) as client:
        found = json.loads(client.call_tool("query_candidates", {"skills": ["Kafka"]}))
        assert found["total"] == 2
        assert json.loads(client.call_tool("skill_statistics", {}))["candidates"] == 4
        assert json.loads(client.read_resource("candidates://summary"))["candidates"] == 4
        profile = client.read_resource("candidates://profile/a")
        assert json.loads(profile)["skills"] == ["kafka", "python"]
        assert "PRIVATE" not in profile

        with pytest.raises(McpCallError) as error:
            client.read_resource("candidates://profile/nobody")
        assert error.value.code == "not_found"
        for bad in ({"limit": 999}, {"seniority": "wizard"}, {"sql": "SELECT 1"}):
            with pytest.raises(McpCallError) as error:
                client.call_tool("query_candidates", bad)
            assert error.value.code == "invalid_input"
