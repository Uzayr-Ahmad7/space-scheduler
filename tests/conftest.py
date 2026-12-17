from datetime import UTC, datetime
from pathlib import Path

import pytest
from hypothesis import settings

from orbsched import load_omm_csv, propagate, walker_delta

# Propagation-backed property tests are slow-ish; keep example counts modest.
settings.register_profile("default", deadline=None, max_examples=40)
settings.register_profile("thorough", deadline=None, max_examples=300)
settings.load_profile("default")

DATA = Path(__file__).parent / "data"
START = datetime(2026, 10, 29, tzinfo=UTC)


@pytest.fixture(scope="session")
def start() -> datetime:
    return START


@pytest.fixture(scope="session")
def sample_constellation():
    return load_omm_csv(DATA / "starlink_sample.csv")


@pytest.fixture(scope="session")
def sample_track(sample_constellation):
    return propagate(sample_constellation, START, hours=24, step_s=60)


@pytest.fixture(scope="session")
def walker_track():
    """A small Walker shell: 6 planes x 4 satellites at 53 deg, 550 km."""
    return propagate(walker_delta(24, 6, 1, 53.0, 550.0, START), START, hours=24, step_s=30)
