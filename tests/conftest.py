"""Fixtures shared by the graph and scenario tests."""

import pytest

from matcher.config import Settings
from matcher.matching_agent import build_graph
from tests.fakes import FakeIndex, FakeLLMs, Session, make_profiles


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path / "data", shortlist_size=10)


@pytest.fixture
def profiles():
    return make_profiles()


@pytest.fixture
def llms():
    return FakeLLMs()


@pytest.fixture
def index(profiles):
    return FakeIndex(profiles)


@pytest.fixture
def make_session(settings, profiles, index, llms):
    def _make(**overrides) -> Session:
        kwargs = {
            "settings": settings,
            "profiles": profiles,
            "index": index,
            "chat": llms.chat,
            "structured": llms.structured,
            "tool_model": llms.tool_model,
        }
        kwargs.update(overrides)
        return Session(build_graph(**kwargs))

    return _make
