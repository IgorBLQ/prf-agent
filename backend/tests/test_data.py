import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from prf_agent.data import Dataset, YearNotAvailableError


class CountingLoader:
    """A fake loader that records which years were read."""

    def __init__(self, delay: float = 0.0) -> None:
        self.calls: list[int] = []
        self.delay = delay
        self._lock = threading.Lock()

    def __call__(self, year: int, data_dir: Path) -> pd.DataFrame:
        with self._lock:
            self.calls.append(year)
        time.sleep(self.delay)
        return pd.DataFrame({"ano": [year, year]})


def touch(data_dir: Path, *names: str) -> Path:
    for name in names:
        (data_dir / name).write_bytes(b"")
    return data_dir


def test_loads_the_fixture_with_prf_qa(dataset: Dataset) -> None:
    frame = dataset.year(2019)

    assert len(frame) == 300
    assert {"data_hora", "uf", "mortos", "latitude"} <= set(frame.columns)
    assert (frame["data_hora"].dt.year == 2019).all()


def test_available_years_reads_the_file_names(tmp_path: Path) -> None:
    touch(tmp_path, "datatran2018.zip", "datatran2017.csv", "datatran2019.txt", "notes.csv")

    assert Dataset(tmp_path).available_years() == [2017, 2018]


def test_available_years_of_a_missing_directory_is_empty(tmp_path: Path) -> None:
    assert Dataset(tmp_path / "nowhere").available_years() == []


def test_a_year_is_read_only_once(tmp_path: Path) -> None:
    loader = CountingLoader()
    dataset = Dataset(touch(tmp_path, "datatran2020.zip"), load=loader)

    dataset.year(2020)
    dataset.year(2020)

    assert loader.calls == [2020]


def test_years_loads_each_year_once_in_order(tmp_path: Path) -> None:
    loader = CountingLoader()
    dataset = Dataset(touch(tmp_path, "datatran2020.zip", "datatran2021.zip"), load=loader)

    frames = dataset.years([2021, 2020, 2021])

    assert list(frames) == [2020, 2021]
    assert loader.calls == [2020, 2021]


def test_a_missing_year_names_the_available_ones(tmp_path: Path) -> None:
    loader = CountingLoader()
    dataset = Dataset(touch(tmp_path, "datatran2020.zip", "datatran2021.zip"), load=loader)

    with pytest.raises(YearNotAvailableError, match="available years: 2020, 2021") as error:
        dataset.year(1999)

    assert error.value.year == 1999
    assert error.value.available == [2020, 2021]
    assert loader.calls == []


def test_a_missing_year_in_an_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(YearNotAvailableError, match="available years: none"):
        Dataset(tmp_path).year(2020)


def test_changing_a_returned_frame_does_not_change_the_cache(tmp_path: Path) -> None:
    dataset = Dataset(touch(tmp_path, "datatran2020.zip"), load=CountingLoader())

    first = dataset.year(2020)
    first.loc[0, "ano"] = 0

    assert dataset.year(2020)["ano"].tolist() == [2020, 2020]


def test_concurrent_requests_read_the_year_once(tmp_path: Path) -> None:
    loader = CountingLoader(delay=0.05)
    dataset = Dataset(touch(tmp_path, "datatran2020.zip"), load=loader)

    with ThreadPoolExecutor(max_workers=8) as pool:
        frames = list(pool.map(lambda _: dataset.year(2020), range(8)))

    assert loader.calls == [2020]
    assert all(len(frame) == 2 for frame in frames)
