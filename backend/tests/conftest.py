from pathlib import Path

import pytest

from prf_agent.data import Dataset

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    """A data directory with ``datatran2019.csv``: 300 real rows of the 2019 PRF file."""
    return FIXTURES


@pytest.fixture
def dataset(fixtures_dir: Path) -> Dataset:
    return Dataset(fixtures_dir)
