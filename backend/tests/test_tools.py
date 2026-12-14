import json
from typing import Any

import pandas as pd
import pytest
from prf_qa import adwin, drift, report
from prf_qa.checks import run_checks

from prf_agent.data import Dataset
from prf_agent.tools import TOOLS, Registry, as_level

NAMES = ["quality_check", "drift_between", "change_points", "quality_report", "query"]


def keys(schema: Any) -> set[str]:
    """Every key used anywhere in a JSON schema."""
    if isinstance(schema, dict):
        return set(schema) | {key for value in schema.values() for key in keys(value)}
    if isinstance(schema, list):
        return {key for value in schema for key in keys(value)}
    return set()


def optional(parameters: dict[str, Any]) -> set[str]:
    return set(parameters["properties"]) - set(parameters["required"])


@pytest.fixture
def registry(two_years: Dataset) -> Registry:
    return Registry(two_years)


def test_the_registry_offers_every_tool(registry: Registry) -> None:
    assert registry.names == NAMES


def test_schemas_lists_one_schema_per_tool(registry: Registry) -> None:
    assert [schema["function"]["name"] for schema in registry.schemas()] == NAMES


@pytest.mark.parametrize(
    ("level", "expected"),
    [(drift.Level.NONE, "none"), (drift.Level.MODERATE, "moderate"), (drift.Level.HIGH, "high")],
)
def test_drift_levels_become_plain_strings(level: drift.Level, expected: str) -> None:
    assert as_level(level) == expected


@pytest.mark.parametrize("tool", TOOLS, ids=lambda tool: tool.name)
def test_schemas_have_the_ollama_shape(tool: Any) -> None:
    schema = tool.schema()

    assert schema["type"] == "function"
    assert schema["function"]["name"] == tool.name
    assert len(schema["function"]["description"]) > 40
    parameters = schema["function"]["parameters"]
    assert parameters["type"] == "object"
    assert parameters["additionalProperties"] is False
    assert set(parameters["required"]) <= set(parameters["properties"])
    assert all("default" in parameters["properties"][name] for name in optional(parameters))
    assert "title" not in keys(schema)
    assert "$ref" not in keys(schema)


def test_quality_check_matches_prf_qa(registry: Registry, two_years: Dataset) -> None:
    result = registry.call("quality_check", {"years": [2019]})

    expected = run_checks(two_years.year(2019), 2019)
    [year] = result["years"]
    assert year["year"] == 2019
    assert year["rows"] == 300
    assert [rule["rule"] for rule in year["rules"]] == [r.rule.name for r in expected]
    assert [rule["failures"] for rule in year["rules"]] == [r.failures for r in expected]
    assert [rule["share"] for rule in year["rules"]] == [round(r.share, 4) for r in expected]


def test_quality_check_sees_the_shifted_weekdays(registry: Registry) -> None:
    result = registry.call("quality_check", {"years": [2020, 2019]})

    failures = {
        year["year"]: {rule["rule"]: rule["failures"] for rule in year["rules"]}
        for year in result["years"]
    }
    assert list(failures) == [2019, 2020]
    assert failures[2019]["weekday_mismatch"] == 0
    assert failures[2020]["weekday_mismatch"] > 0


def test_drift_between_matches_prf_qa(registry: Registry, two_years: Dataset) -> None:
    result = registry.call("drift_between", {"before": 2019, "after": 2020})

    expected = drift.compare(two_years.year(2019), two_years.year(2020))
    assert result["before"] == 2019
    assert result["after"] == 2020
    assert [(c["column"], c["method"], c["value"], c["level"]) for c in result["columns"]] == [
        (e.column, e.method, round(e.value, 4), str(e.level)) for e in expected
    ]


def test_drift_between_lists_only_the_drifted_columns(registry: Registry) -> None:
    result = registry.call("drift_between", {"before": 2019, "after": 2020})

    levels = {column["column"]: column["level"] for column in result["columns"]}
    assert result["drifted"] == [name for name, level in levels.items() if level != "none"]
    assert "uf" not in result["drifted"]


def test_change_points_matches_prf_qa(registry: Registry, two_years: Dataset) -> None:
    result = registry.call("change_points", {"years": [2019, 2020]})

    frames = two_years.years([2019, 2020])
    expected = adwin.detect_all(pd.concat(list(frames.values()), ignore_index=True))
    assert result["years"] == [2019, 2020]
    assert [(c["series"], c["date"]) for c in result["changes"]] == [
        (e.series, e.at.date().isoformat()) for e in expected
    ]
    assert [c["mean_after"] for c in result["changes"]] == [
        round(e.mean_after, 4) for e in expected
    ]


def test_quality_report_is_the_prf_qa_report(registry: Registry, two_years: Dataset) -> None:
    result = registry.call("quality_report", {"years": [2019, 2020]})

    expected = report.render(report.build(two_years.years([2019, 2020])))
    assert result == {"years": [2019, 2020], "markdown": expected}


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("quality_check", {"years": [2019]}),
        ("drift_between", {"before": 2020, "after": 2019}),
        ("change_points", {"years": [2019]}),
        ("quality_report", {"years": [2019]}),
        ("query", {"years": [2019, 2020], "group_by": ["year", "uf"]}),
    ],
)
def test_results_are_json(registry: Registry, name: str, arguments: dict[str, Any]) -> None:
    result = registry.call(name, arguments)

    assert "error" not in result
    assert json.loads(json.dumps(result)) == result


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("forecast", {}, "unknown tool 'forecast'; available tools: quality_check"),
        ("quality_check", {}, "years: Field required"),
        ("quality_check", {"years": []}, "years: List should have at least 1 item"),
        ("quality_check", {"years": [1990]}, "years.0: Input should be greater than or equal"),
        ("quality_check", {"years": ["last"]}, "years.0: Input should be a valid integer"),
        ("quality_check", {"years": [2019], "uf": "PE"}, "uf: Extra inputs are not permitted"),
        ("drift_between", {"before": 2019, "after": 2019}, "must be different years"),
        ("drift_between", {"before": 2019, "after": 2021}, "no PRF file for 2021"),
    ],
)
def test_mistakes_come_back_as_errors(
    registry: Registry, name: str, arguments: dict[str, Any], message: str
) -> None:
    result = registry.call(name, arguments)

    assert list(result) == ["error"]
    assert message in result["error"]
