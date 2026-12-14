"""Load the PRF yearly files once and keep the cleaned frames in memory.

Reading, validating and cleaning one year takes seconds, and the agent asks for the same years
again and again, so each year is loaded at most once per process.
"""

import re
import threading
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd
from prf_qa import report

Loader = Callable[[int, Path], pd.DataFrame]

FILE_NAME = re.compile(r"datatran(?P<year>[0-9]{4})\.(?:zip|csv)")


class YearNotAvailableError(LookupError):
    """There is no file for the year in the data directory."""

    def __init__(self, year: int, available: list[int]) -> None:
        self.year = year
        self.available = available
        listed = ", ".join(map(str, available)) or "none"
        super().__init__(f"no PRF file for {year}; available years: {listed}")


class Dataset:
    """The cleaned accident frames of a data directory, loaded on first use."""

    def __init__(self, data_dir: Path, load: Loader = report.load_year) -> None:
        self.data_dir = data_dir
        self._load = load
        self._frames: dict[int, pd.DataFrame] = {}
        self._lock = threading.Lock()

    def available_years(self) -> list[int]:
        """Years with a ``datatranYYYY.zip`` or ``datatranYYYY.csv`` file, oldest first."""
        if not self.data_dir.is_dir():
            return []
        years = {
            int(match["year"])
            for path in self.data_dir.iterdir()
            if (match := FILE_NAME.fullmatch(path.name))
        }
        return sorted(years)

    def year(self, year: int) -> pd.DataFrame:
        """The cleaned frame of ``year``, read from disk only the first time."""
        with self._lock:
            if year not in self._frames:
                available = self.available_years()
                if year not in available:
                    raise YearNotAvailableError(year, available)
                self._frames[year] = self._load(year, self.data_dir)
            # A shallow copy is free under copy-on-write and keeps callers from changing the cache.
            return self._frames[year].copy(deep=False)

    def years(self, years: Iterable[int]) -> dict[int, pd.DataFrame]:
        """The cleaned frames of several years, keyed by year."""
        return {year: self.year(year) for year in sorted(set(years))}
