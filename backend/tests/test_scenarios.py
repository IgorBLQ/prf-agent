"""Whole questions driven by the scripted model: what the issue calls the agent's scenarios.

Each scenario is a script of replies, the way a real model could answer, and the test checks the
outcome and the trace step by step. The last test lets Hypothesis write the scripts.
"""

import json
from collections.abc import Iterator
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from prf_agent.data import Dataset
from prf_agent.llm import Message, ScriptedChat, ToolCall, call, say
from prf_agent.orchestrator import MAX_ATTEMPTS, Orchestrator, Outcome
from prf_agent.tools import Registry

MAX_STEPS = 4
REGISTRY = Registry(Dataset(Path(__file__).parent / "fixtures"))
PLAN = say("1. query years=[2019] metric=deaths group_by=[uf] top=1\n2. answer with the state")
QUESTION = "Which state had most deaths in 2019?"


def ticking() -> Iterator[float]:
    now = 0.0
    while True:
        yield now
        now += 0.01


def run(script: list[Message], max_steps: int = MAX_STEPS) -> tuple[Outcome, ScriptedChat]:
    model = ScriptedChat(script)
    clock = ticking()
    orchestrator = Orchestrator(model, REGISTRY, max_steps, clock=lambda: next(clock))
    return orchestrator.run(QUESTION), model


def top_state() -> tuple[str, int]:
    result = REGISTRY.call(
        "query", {"years": [2019], "metric": "deaths", "group_by": ["uf"], "top": 1}
    )
    [row] = result["rows"]
    return row["group"]["uf"], row["value"]


def test_happy_path_plan_tool_and_reviewed_answer() -> None:
    state, deaths = top_state()
    script = [
        PLAN,
        call("query", years=[2019], metric="deaths", group_by=["uf"], top=1),
        say(f"{state} had the most deaths in 2019: {deaths}."),
    ]

    outcome, model = run(script)

    assert outcome.status == "approved"
    assert outcome.answer == f"{state} had the most deaths in 2019: {deaths}."
    assert outcome.attempts == 1
    assert len(model.requests) == 3
    assert [(step.index, step.role, step.kind, step.tool) for step in outcome.trace.steps] == [
        (1, "planner", "model", None),
        (2, "analyst", "model", None),
        (3, "analyst", "tool", "query"),
        (4, "analyst", "model", None),
        (5, "reviewer", "tool", "query"),
        (6, "reviewer", "review", None),
    ]


def test_the_trace_says_what_each_step_did() -> None:
    state, deaths = top_state()
    arguments = {"years": [2019], "metric": "deaths", "group_by": ["uf"], "top": 1}
    script = [PLAN, call("query", **arguments), say(f"{state}: {deaths} deaths.")]

    steps = run(script)[0].trace.as_dicts()

    assert steps[0]["content"].startswith("1. query")
    assert steps[1]["tool_calls"] == ["query"]
    assert steps[2]["arguments"] == arguments
    assert steps[2]["result_chars"] > 0
    assert steps[3]["content"] == f"{state}: {deaths} deaths."
    assert steps[4]["arguments"] == arguments
    assert steps[5]["content"] == "approved: 1 numbers checked"
    assert all(step["duration_ms"] == 10.0 for step in steps)
    assert all(step["error"] is None for step in steps)
    json.dumps(steps)


def test_an_unknown_tool_and_bad_arguments_are_corrected() -> None:
    state, deaths = top_state()
    script = [
        PLAN,
        call("deaths_by_state", year=2019),
        call("query", years="2019", metric="fatalities"),
        call("query", years=[2019], metric="deaths", group_by=["uf"], top=1),
        say(f"{state}, with {deaths} deaths."),
    ]

    outcome, model = run(script)

    assert outcome.status == "approved"
    errors = [step.error for step in outcome.trace.steps if step.kind == "tool"]
    assert errors[0] == "unknown tool 'deaths_by_state'; available tools: " + ", ".join(
        REGISTRY.names
    )
    assert errors[1] is not None
    assert "years" in errors[1]
    assert "metric" in errors[1]
    assert errors[2:] == [None, None]  # the reviewer runs only the call that worked
    sent_back = json.loads(model.requests[2][0][-1].content)
    assert sent_back == {"error": errors[0]}


def test_the_reviewer_catches_a_wrong_number_and_forces_a_retry() -> None:
    state, deaths = top_state()
    query = call("query", years=[2019], metric="deaths", group_by=["uf"], top=1)
    script = [PLAN, query, say(f"{state}: {deaths + 5} deaths."), query, say(f"{state}: {deaths}.")]

    outcome, model = run(script)

    assert (outcome.status, outcome.attempts) == ("approved", 2)
    reviews = [(step.content, step.error) for step in outcome.trace.steps if step.kind == "review"]
    assert reviews == [
        ("rejected: 1 numbers checked", f"numbers not found in the tool results: {deaths + 5}"),
        ("approved: 1 numbers checked", None),
    ]
    retry_messages = model.requests[3][0]
    assert f"{deaths + 5}" in retry_messages[-1].content
    assert retry_messages[-1].role == "user"


def test_the_step_limit_ends_a_model_that_never_answers() -> None:
    script = [PLAN] + [call("query", years=[2019])] * 10

    outcome, model = run(script, max_steps=3)

    assert outcome.status == "step_limit"
    assert len(model.requests) == 1 + 3
    assert [step.kind for step in outcome.trace.steps] == ["model"] + ["model", "tool"] * 3


# --- Any script ends within the step limit -----------------------------------------------------

NUMBERS = st.integers(min_value=0, max_value=400).map(str)
TEXT = st.lists(st.sampled_from(["deaths", "in", "2019", "MG", "were", "."]) | NUMBERS, max_size=6)
GOOD_CALLS = st.sampled_from(
    [
        ToolCall("query", {"years": [2019]}),
        ToolCall("query", {"years": [2019], "metric": "deaths", "group_by": ["uf"], "top": 3}),
        ToolCall("quality_check", {"years": [2019]}),
    ]
)
BAD_CALLS = st.sampled_from(
    [
        ToolCall("forecast", {"years": [2019]}),
        ToolCall("query", {"years": [2030]}),
        ToolCall("query", {"years": "all"}),
        ToolCall("query", {}),
    ]
)
REPLIES = st.one_of(
    TEXT.map(lambda words: say(" ".join(words))),
    st.lists(GOOD_CALLS | BAD_CALLS, min_size=1, max_size=2).map(
        lambda calls: Message("assistant", tool_calls=tuple(calls))
    ),
)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(script=st.lists(REPLIES, max_size=12), max_steps=st.integers(min_value=1, max_value=4))
def test_any_script_ends_within_the_step_limit(script: list[Message], max_steps: int) -> None:
    outcome, model = run(script, max_steps)

    assert outcome.status in {"approved", "rejected", "step_limit", "model_error"}
    assert 1 <= outcome.attempts <= MAX_ATTEMPTS
    assert len(model.requests) <= 1 + MAX_ATTEMPTS * max_steps
    for result in outcome.results:
        assert result.steps <= max_steps
    steps = outcome.trace.steps
    assert [step.index for step in steps] == list(range(1, len(steps) + 1))
    assert steps[0].role == "planner"
    model_steps = [step for step in steps if step.kind == "model"]
    assert len(model_steps) == len(model.requests)
    if outcome.status == "approved":
        assert outcome.answer
        assert outcome.review is not None
        assert outcome.review.approved
        assert steps[-1].kind == "review"
    if outcome.status in {"step_limit", "model_error"}:
        assert outcome.answer == ""
        assert outcome.error
