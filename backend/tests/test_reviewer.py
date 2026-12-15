from typing import Any

import pytest

from prf_agent.analyst import ToolRun
from prf_agent.data import Dataset
from prf_agent.reviewer import Reviewer, check, readings
from prf_agent.tools import Registry
from prf_agent.trace import Trace

QUESTION = "How many accidents were there in 2019?"


def runs(registry: Registry, *calls: tuple[str, dict[str, Any]]) -> list[ToolRun]:
    return [ToolRun(name, arguments, registry.call(name, arguments)) for name, arguments in calls]


@pytest.fixture
def registry(dataset: Dataset) -> Registry:
    return Registry(dataset)


@pytest.fixture
def evidence(registry: Registry) -> list[ToolRun]:
    """2019 has 300 accidents and 27 deaths; 10 rows (3.33%) have a missing value."""
    return runs(
        registry,
        ("query", {"years": [2019]}),
        ("query", {"years": [2019], "metric": "deaths", "group_by": ["uf"], "top": 3}),
        ("quality_check", {"years": [2019]}),
    )


def verdict(answer: str, evidence: list[ToolRun], question: str = QUESTION) -> list[str] | None:
    """None when approved, otherwise the numbers that did not match."""
    review = check(question, answer, evidence, [run.result for run in evidence])
    return None if review.approved else review.unmatched


@pytest.mark.parametrize(
    "answer",
    [
        "There were 300 accidents in 2019.",
        "Foram 300 acidentes e 27 mortes em 2019.",
        "3.33% of the rows have a missing field.",
        "3,3% das linhas têm campo vazio.",
        "The share is 0.0333.",
        "The three states with most deaths are listed.",
        "No numbers at all.",
    ],
)
def test_numbers_from_the_tools_are_approved(answer: str, evidence: list[ToolRun]) -> None:
    assert verdict(answer, evidence) is None


@pytest.mark.parametrize(
    ("answer", "wrong"),
    [
        ("There were 301 accidents in 2019.", ["301"]),
        ("27 deaths and 3.9% missing fields.", ["3.9%"]),
        ("There were 1,500 accidents.", ["1,500"]),
    ],
)
def test_made_up_numbers_are_rejected(
    answer: str, wrong: list[str], evidence: list[ToolRun]
) -> None:
    assert verdict(answer, evidence) == wrong


def test_numbers_of_the_question_are_allowed(evidence: list[ToolRun]) -> None:
    assert verdict("Between 2010 and 2019 there were 300.", evidence, "From 2010 to 2019?") is None


def test_dates_in_the_results_are_not_read_as_numbers() -> None:
    result = {"changes": [{"series": "deaths", "date": "2019-03-15", "mean_after": 1.5}]}
    evidence = [ToolRun("change_points", {"years": [2019]}, result)]

    assert verdict("Deaths rose to 1.5 a day on 2019-03-15.", evidence) is None


def test_numbers_without_any_tool_are_rejected() -> None:
    review = check(QUESTION, "There were 300 accidents.", [], [])

    assert not review.approved
    assert review.reason == "the answer has numbers but no tool call succeeded"


def test_a_tool_that_answers_differently_the_second_time_is_rejected(
    evidence: list[ToolRun],
) -> None:
    second = [run.result for run in evidence]
    second[0] = {**second[0], "total": 299}

    review = check(QUESTION, "300 accidents.", evidence, second)

    assert not review.approved
    assert "different results on a second run: ['query']" in review.reason


@pytest.mark.parametrize(
    ("token", "values"),
    [
        ("300", {300.0}),
        ("1,234", {1234.0, 1.234}),
        ("1.234", {1234.0, 1.234}),
        ("3,3%", {3.3}),
        ("1,2,3", set()),
        ("1,234.5", {1234.5}),
        ("1.234,5", {1234.5}),
    ],
)
def test_readings(token: str, values: set[float]) -> None:
    assert readings(token) == values


def test_the_reviewer_runs_the_tools_again_and_traces_its_verdict(
    registry: Registry, evidence: list[ToolRun]
) -> None:
    trace = Trace()

    review = Reviewer(registry).run(QUESTION, "There were 301 accidents.", evidence, trace)

    assert not review.approved
    assert [(step.role, step.kind) for step in trace.steps] == [
        ("reviewer", "tool"),
        ("reviewer", "tool"),
        ("reviewer", "tool"),
        ("reviewer", "review"),
    ]
    assert trace.steps[-1].content == "rejected: 1 numbers checked"
    assert trace.steps[-1].error == "numbers not found in the tool results: 301"


def test_the_years_of_a_drift_comparison_are_allowed() -> None:
    evidence = [ToolRun("drift_between", {"before": 2019, "after": 2020}, {"changed": []})]

    assert verdict("No column changed from 2019 to 2020.", evidence) is None


def test_failed_calls_are_not_run_again(registry: Registry, evidence: list[ToolRun]) -> None:
    failed = runs(registry, ("forecast", {"years": [2019]}), ("query", {"years": [2030]}))
    trace = Trace()

    review = Reviewer(registry).run(QUESTION, "300 in 2019.", [*failed, *evidence], trace)

    assert review.approved
    assert [step.arguments for step in trace.steps if step.kind == "tool"] == [
        run.arguments for run in evidence
    ]


def test_an_answer_backed_only_by_failed_calls_is_rejected(registry: Registry) -> None:
    failed = runs(registry, ("query", {"years": [2030]}))

    review = Reviewer(registry).run(QUESTION, "There were 300.", failed, Trace())

    assert review.reason == "the answer has numbers but no tool call succeeded"
