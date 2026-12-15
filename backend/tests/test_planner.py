from collections.abc import Sequence
from typing import Any

from prf_agent.data import Dataset
from prf_agent.llm import LLMUnavailableError, Message, ScriptedChat, call, say
from prf_agent.planner import MAX_PLAN_STEPS, Planner, as_note, parse_plan
from prf_agent.tools import Registry
from prf_agent.trace import Trace


class Down:
    def chat(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> Message:
        raise LLMUnavailableError("cannot reach Ollama")


def test_the_plan_comes_from_the_reply(dataset: Dataset) -> None:
    model = ScriptedChat([say("1. query years=[2019] group_by=[uf]\n2) answer with the top state")])
    trace = Trace()

    plan = Planner(model, Registry(dataset)).run("Which state had most accidents?", trace)

    assert plan == ["query years=[2019] group_by=[uf]", "answer with the top state"]
    assert [(step.role, step.kind) for step in trace.steps] == [("planner", "model")]


def test_the_planner_sees_the_tools_but_cannot_call_them(dataset: Dataset) -> None:
    model = ScriptedChat([say("1. query")])

    Planner(model, Registry(dataset)).run("Q", Trace())

    [(messages, tools)] = model.requests
    assert tools == []
    for name in Registry(dataset).names:
        assert f"- {name}: " in messages[0].content
    assert "Years with data: 2019." in messages[0].content


def test_a_planner_that_calls_a_tool_gives_no_plan(dataset: Dataset) -> None:
    assert (
        Planner(ScriptedChat([call("query", years=[2019])]), Registry(dataset)).run("Q", Trace())
        == []
    )


def test_a_failing_model_gives_no_plan(dataset: Dataset) -> None:
    trace = Trace()

    assert Planner(Down(), Registry(dataset)).run("Q", trace) == []
    assert trace.steps[0].error == "cannot reach Ollama"


def test_parse_plan_drops_numbers_bullets_and_blank_lines() -> None:
    text = "\n1. first\n- second\n\n* third\n• fourth\n5. fifth\n"

    assert parse_plan(text) == ["first", "second", "third", "fourth"][:MAX_PLAN_STEPS]


def test_as_note_numbers_the_steps() -> None:
    assert as_note(["query", "answer"]).endswith("\n1. query\n2. answer")
