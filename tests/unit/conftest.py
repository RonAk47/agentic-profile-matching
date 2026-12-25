"""Shared fixtures for unit tests."""

import pytest

from matcher.config import Settings
from tests.generator import load_generator


@pytest.fixture(scope="session")
def gen():
    return load_generator()


@pytest.fixture
def make_settings(tmp_path):
    """Settings isolated from the real .env, with data_dir in a temp folder."""

    def _make(**overrides) -> Settings:
        overrides.setdefault("data_dir", tmp_path / "data")
        return Settings(_env_file=None, **overrides)

    return _make
