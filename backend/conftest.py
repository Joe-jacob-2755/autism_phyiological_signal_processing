"""Shared pytest fixtures for the backend."""
import pytest


@pytest.fixture
def rng_seed() -> int:
    return 42
