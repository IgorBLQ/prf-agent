from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from prf_agent.data import Dataset
from prf_agent.tools import Registry, fold


@pytest.fixture
def registry(dataset: Dataset) -> Registry:
    return Registry(dataset)


def ask(registry: Registry, **arguments: Any) -> dict[str, Any]:
    result = registry.call("query", {"years": [2019], **arguments})
    assert "error" not in result, result
    return result


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ("accidents", 300),
        ("deaths", 27),
        ("injured", 358),
        ("seriously_injured", 69),
        ("people", 761),
        ("vehicles", 599),
    ],
)
def test_totals_of_the_fixture(registry: Registry, metric: str, expected: int) -> None:
    result = ask(registry, metric=metric)

    assert result["total"] == expected
    assert result["rows"] == [{"group": {}, "value": expected}]
    assert result["groups"] == 1
    assert result["truncated"] is False


def test_group_by_keeps_the_largest_groups_with_ties_in_order(registry: Registry) -> None:
    result = ask(registry, group_by=["uf"], top=3)

    assert result["rows"] == [
        {"group": {"uf": "MG"}, "value": 39},
        {"group": {"uf": "PR"}, "value": 30},
        {"group": {"uf": "SC"}, "value": 30},
    ]
    assert result["groups"] == 27
    assert result["truncated"] is True
    assert result["total"] == 300


def test_every_group_adds_up_to_the_total(registry: Registry) -> None:
    result = ask(registry, metric="deaths", group_by=["fase_dia"], top=50)

    assert result["truncated"] is False
    assert sum(row["value"] for row in result["rows"]) == result["total"] == 27


def test_filters_ignore_case_and_accents(registry: Registry) -> None:
    exact = ask(registry, filters={"classificacao_acidente": "com vítimas fatais"})
    loose = ask(registry, filters={"classificacao_acidente": "  COM VITIMAS   FATAIS "})

    assert exact["total"] == loose["total"] == 22


def test_filters_combine(registry: Registry) -> None:
    result = ask(registry, filters={"uf": "mg", "tipo_pista": "simples"})

    assert 0 < result["total"] < 39


def test_numeric_columns_filter_by_their_text(registry: Registry) -> None:
    assert ask(registry, filters={"br": "101"})["total"] == 54


def test_group_by_two_columns(registry: Registry) -> None:
    result = ask(registry, group_by=["classificacao_acidente", "sentido_via"], top=50)

    assert {tuple(row["group"]) for row in result["rows"]} == {
        ("classificacao_acidente", "sentido_via")
    }
    assert sum(row["value"] for row in result["rows"]) == 300


def test_a_repeated_group_by_column_counts_once(registry: Registry) -> None:
    result = ask(registry, group_by=["uf", "uf"], top=1)

    assert result["group_by"] == ["uf"]
    assert result["rows"] == [{"group": {"uf": "MG"}, "value": 39}]


def test_group_by_parts_of_the_time(registry: Registry) -> None:
    by_month = ask(registry, group_by=["month"], top=12)
    by_hour = ask(registry, group_by=["hour"], top=24)

    assert {row["group"]["month"] for row in by_month["rows"]} <= set(range(1, 13))
    assert {row["group"]["hour"] for row in by_hour["rows"]} <= set(range(24))
    assert sum(row["value"] for row in by_hour["rows"]) == 300


def test_group_by_year_over_two_years(two_years: Dataset) -> None:
    result = Registry(two_years).call("query", {"years": [2020, 2019], "group_by": ["year"]})

    assert result["years"] == [2019, 2020]
    assert result["rows"] == [
        {"group": {"year": 2019}, "value": 300},
        {"group": {"year": 2020}, "value": 300},
    ]


def test_missing_values_form_a_group_of_their_own(tmp_path: Path) -> None:
    def load(year: int, data_dir: Path) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "data_hora": pd.to_datetime(["2019-01-01 10:00"] * 3),
                "uf": ["PE", None, "PE"],
                "mortos": [1, 2, 0],
            }
        )

    (tmp_path / "datatran2019.csv").write_bytes(b"")
    result = Registry(Dataset(tmp_path, load=load)).call(
        "query", {"years": [2019], "metric": "deaths", "group_by": ["uf"]}
    )

    assert result["rows"] == [
        {"group": {"uf": None}, "value": 2},
        {"group": {"uf": "PE"}, "value": 1},
    ]


def test_an_unknown_value_lists_the_common_ones(registry: Registry) -> None:
    result = registry.call("query", {"years": [2019], "filters": {"uf": "XX"}})

    assert result["error"].startswith("no rows where uf is 'XX'; common values: MG, PR, SC")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"metric": "speed"}, "metric: Input should be 'accidents'"),
        ({"group_by": ["placa"]}, "group_by.0: Input should be 'uf'"),
        ({"group_by": ["uf", "br", "year"]}, "group_by: List should have at most 2 items"),
        ({"filters": {"placa": "ABC1234"}}, "filters.placa.[key]: Input should be 'uf'"),
        ({"filters": {"uf": 26}}, "filters.uf: Input should be a valid string"),
        ({"top": 0}, "top: Input should be greater than or equal to 1"),
        ({"top": 500}, "top: Input should be less than or equal to 50"),
        ({"sql": "DROP TABLE"}, "sql: Extra inputs are not permitted"),
    ],
)
def test_arguments_outside_the_whitelist_are_refused(
    registry: Registry, arguments: dict[str, Any], message: str
) -> None:
    result = registry.call("query", {"years": [2019], **arguments})

    assert message in result["error"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Com Vítimas Fatais", "com vitimas fatais"), ("  céu   claro ", "ceu claro"), ("PE", "pe")],
)
def test_fold(text: str, expected: str) -> None:
    assert fold(text) == expected
