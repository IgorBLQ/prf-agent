import zipfile
from pathlib import Path

import pytest

from prf_agent.data import Dataset

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE = FIXTURES / "datatran2019.csv"


@pytest.fixture
def fixtures_dir() -> Path:
    """A data directory with ``datatran2019.csv``: 300 real rows of the 2019 PRF file."""
    return FIXTURES


@pytest.fixture
def dataset(fixtures_dir: Path) -> Dataset:
    return Dataset(fixtures_dir)


@pytest.fixture
def two_years(tmp_path: Path) -> Dataset:
    """2019 as the CSV fixture and 2020 as the same rows a year later, zipped as the PRF does.

    Only the dates move, so nothing but the weekdays should drift.
    """
    (tmp_path / "datatran2019.csv").write_bytes(SAMPLE.read_bytes())
    with zipfile.ZipFile(tmp_path / "datatran2020.zip", "w") as archive:
        archive.writestr("datatran2020.csv", SAMPLE.read_bytes().replace(b";2019-", b";2020-"))
    return Dataset(tmp_path)
