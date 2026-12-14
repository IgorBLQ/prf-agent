"""Contract tests for the tool schemas: the promise the code makes to the chat model.

The model only sees the schemas. If one changes by accident, the model calls tools with
arguments that no longer exist, so every change has to be made on purpose:

    UPDATE_SNAPSHOTS=1 uv run pytest tests/test_contract.py

rewrites ``tests/snapshots/tool_schemas.json``, and the diff shows up in the pull request.
"""

import json
import os
import re
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from schema_strategies import from_schema

from prf_agent.data import Dataset
from prf_agent.tools import TOOLS, Registry, Tool

SNAPSHOT = Path(__file__).parent / "snapshots" / "tool_schemas.json"
SAMPLE = Path(__file__).parent / "fixtures" / "datatran2019.csv"
YEARS = [2019, 2020]

#: Types that Ollama's tool properties understand.
OLLAMA_TYPES = {"string", "integer", "number", "boolean", "array", "object"}

Rule = Callable[[dict[str, Any]], bool]


def different_years(args: dict[str, Any]) -> bool:
    return bool(args["before"] != args["after"])


def no_rule(args: dict[str, Any]) -> bool:
    return True


#: The one rule the JSON schema cannot say: drift needs two different years.
RULES_BEYOND_THE_SCHEMA: dict[str, Rule] = {"drift_between": different_years}

EXAMPLES = settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


def current() -> list[dict[str, Any]]:
    return [tool.schema() for tool in TOOLS]


def parameters(tool: Tool) -> dict[str, Any]:
    schema: dict[str, Any] = tool.schema()["function"]["parameters"]
    return schema


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> Registry:
    """2019 and 2020 (the 2019 rows a year later), shared by every example of this module."""
    data_dir = tmp_path_factory.mktemp("data")
    (data_dir / "datatran2019.csv").write_bytes(SAMPLE.read_bytes())
    with zipfile.ZipFile(data_dir / "datatran2020.zip", "w") as archive:
        archive.writestr("datatran2020.csv", SAMPLE.read_bytes().replace(b";2019-", b";2020-"))
    return Registry(Dataset(data_dir))


def test_schemas_match_the_snapshot() -> None:
    if os.environ.get("UPDATE_SNAPSHOTS"):
        SNAPSHOT.write_text(json.dumps(current(), indent=2, ensure_ascii=False) + "\n", "utf-8")
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))

    assert current() == expected, (
        "The tool schemas changed. If on purpose, run "
        "`UPDATE_SNAPSHOTS=1 uv run pytest tests/test_contract.py` and commit the snapshot."
    )


@pytest.mark.parametrize("tool", TOOLS, ids=lambda tool: tool.name)
def test_parameters_are_valid_json_schema(tool: Tool) -> None:
    Draft202012Validator.check_schema(parameters(tool))


@pytest.mark.parametrize("tool", TOOLS, ids=lambda tool: tool.name)
def test_schemas_fit_the_ollama_tools_format(tool: Tool) -> None:
    schema = tool.schema()

    assert set(schema) == {"type", "function"}
    assert set(schema["function"]) == {"name", "description", "parameters"}
    assert re.fullmatch(r"[a-z][a-z_]*", schema["function"]["name"])
    for name, prop in parameters(tool)["properties"].items():
        assert prop["type"] in OLLAMA_TYPES, name
        assert prop["description"].strip(), f"{name} has no description for the model"
        if prop["type"] == "array":
            assert prop["items"]["type"] in OLLAMA_TYPES, name


def test_tool_names_are_unique() -> None:
    names = [tool.name for tool in TOOLS]

    assert len(names) == len(set(names))


def with_available_years(args: dict[str, Any], data: st.DataObject) -> dict[str, Any]:
    """Point the year arguments at years the test data has; everything else stays as drawn."""
    args = dict(args)
    if "years" in args:
        args["years"] = [data.draw(st.sampled_from(YEARS)) for _ in args["years"]]
    if "before" in args:
        args["before"], args["after"] = data.draw(st.permutations(YEARS))
    return args


@pytest.mark.parametrize("tool", TOOLS, ids=lambda tool: tool.name)
def test_the_generator_only_makes_valid_arguments(tool: Tool) -> None:
    validator = Draft202012Validator(parameters(tool))

    @EXAMPLES
    @given(from_schema(parameters(tool)))
    def check(args: dict[str, Any]) -> None:
        assert validator.is_valid(args), args

    check()


@pytest.mark.parametrize("tool", TOOLS, ids=lambda tool: tool.name)
def test_arguments_from_the_schema_are_accepted(tool: Tool, registry: Registry) -> None:
    @EXAMPLES
    @given(st.data())
    def check(data: st.DataObject) -> None:
        args = with_available_years(data.draw(from_schema(parameters(tool))), data)
        result = registry.call(tool.name, args)

        assert json.loads(json.dumps(result)) == result
        if "error" in result:
            # Only the data can say no now: a filter value that never appears, for instance.
            assert not result["error"].startswith("invalid arguments"), result["error"]

    check()


@pytest.mark.parametrize("tool", TOOLS, ids=lambda tool: tool.name)
def test_the_schema_and_the_validation_agree(tool: Tool, registry: Registry) -> None:
    """Any JSON object: the call never raises, and it is refused exactly when the schema says so."""
    validator = Draft202012Validator(parameters(tool))
    scalars = st.none() | st.booleans() | st.integers(1990, 2030) | st.text(max_size=5)
    values = st.recursive(scalars, lambda inner: st.lists(inner, max_size=3), max_leaves=5)
    names = st.sampled_from([*parameters(tool)["properties"], "sql", "limit"])
    fields = st.dictionaries(names, values, max_size=4)
    schema_valid = from_schema(parameters(tool))

    @EXAMPLES
    @given(fields | schema_valid)
    def check(args: dict[str, Any]) -> None:
        result = registry.call(tool.name, args)
        refused = result.get("error", "").startswith("invalid arguments")
        rule = RULES_BEYOND_THE_SCHEMA.get(tool.name, no_rule)

        assert refused == (not validator.is_valid(args) or not rule(args)), (args, result)

    check()
