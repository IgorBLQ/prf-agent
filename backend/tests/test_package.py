import tomllib
from pathlib import Path

import prf_agent

PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"


def test_version_matches_pyproject() -> None:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    assert prf_agent.__version__ == project["version"]


def test_prf_qa_is_importable() -> None:
    from prf_qa import checks, drift

    assert callable(checks.run_checks)
    assert callable(drift.compare)
