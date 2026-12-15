import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from prf_agent.analyst import MAX_RESULT_CHARS, NUDGE, Analyst, shorten
from prf_agent.data import Dataset
from prf_agent.llm import LLMTimeoutError, Message, ScriptedChat, ToolCall, call, say
from prf_agent.tools import Registry
from prf_agent.trace import Trace


def ticking() -> Iterator[float]:
    """A clock that moves 0.25 s each time it is read."""
    now = 0.0
    while True:
        yield now
        now += 0.25


def analyst(model: Any, dataset: Dataset, max_steps: int = 6) -> Analyst:
    clock = ticking()
    return Analyst(model, Registry(dataset), max_steps=max_steps, clock=lambda: next(clock))


class TimingOut:
    def chat(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> Message:
        raise LLMTimeoutError("qwen2.5:3b did not answer in time")


def test_a_direct_answer_takes_one_step(dataset: Dataset) -> None:
    model = ScriptedChat([say("  Hello.  ")])
    trace = Trace()

    result = analyst(model, dataset).run("Hi", trace)

    assert (result.status, result.answer, result.steps) == ("answered", "Hello.", 1)
    assert result.tool_runs == []
    assert [step.kind for step in trace.steps] == ["model"]


def test_the_model_gets_the_question_the_years_and_the_tools(dataset: Dataset) -> None:
    model = ScriptedChat([say("ok")])

    analyst(model, dataset).run("How many accidents in 2019?", Trace())

    [(messages, tools)] = model.requests
    assert [message.role for message in messages] == ["system", "user"]
    assert "Years with data: 2019." in messages[0].content
    assert messages[1].content == "How many accidents in 2019?"
    assert [tool["function"]["name"] for tool in tools] == Registry(dataset).names


def test_notes_follow_the_question(dataset: Dataset) -> None:
    model = ScriptedChat([say("ok")])

    analyst(model, dataset).run("Q", Trace(), notes=["Plan: call query."])

    [(messages, _)] = model.requests
    assert [message.content for message in messages[1:]] == ["Q", "Plan: call query."]


def test_a_tool_result_goes_back_to_the_model(dataset: Dataset) -> None:
    model = ScriptedChat([call("query", years=[2019]), say("There were 300 accidents.")])
    trace = Trace()

    result = analyst(model, dataset).run("How many accidents in 2019?", trace)

    assert (result.status, result.answer, result.steps) == (
        "answered",
        "There were 300 accidents.",
        2,
    )
    [run] = result.tool_runs
    assert (run.name, run.arguments, run.result["total"]) == ("query", {"years": [2019]}, 300)
    tool_message = model.requests[1][0][-1]
    assert tool_message.role == "tool"
    assert tool_message.tool_name == "query"
    assert json.loads(tool_message.content)["total"] == 300
    assert [(step.kind, step.tool) for step in trace.steps] == [
        ("model", None),
        ("tool", "query"),
        ("model", None),
    ]


def test_every_tool_of_a_reply_runs_in_order(dataset: Dataset) -> None:
    both = Message(
        "assistant",
        tool_calls=(
            ToolCall("query", {"years": [2019], "metric": "deaths"}),
            ToolCall("quality_check", {"years": [2019]}),
        ),
    )
    model = ScriptedChat([both, say("27 deaths.")])

    result = analyst(model, dataset).run("Q", Trace())

    assert [run.name for run in result.tool_runs] == ["query", "quality_check"]
    assert [message.tool_name for message in model.requests[1][0][-2:]] == [
        "query",
        "quality_check",
    ]


@pytest.mark.parametrize(
    ("bad_call", "error"),
    [
        (call("forecast", years=[2019]), "unknown tool 'forecast'"),
        (call("query", years=[2019], sql="DROP TABLE"), "sql: Extra inputs are not permitted"),
        (call("query", years=[2030]), "no PRF file for 2030"),
    ],
)
def test_mistakes_go_back_to_the_model_as_tool_errors(
    dataset: Dataset, bad_call: Message, error: str
) -> None:
    model = ScriptedChat([bad_call, call("query", years=[2019]), say("300.")])
    trace = Trace()

    result = analyst(model, dataset).run("Q", trace)

    assert result.status == "answered"
    assert error in json.loads(model.requests[1][0][-1].content)["error"]
    assert error in (trace.steps[1].error or "")
    assert trace.steps[3].error is None


def test_the_loop_stops_at_the_step_limit(dataset: Dataset) -> None:
    model = ScriptedChat([call("query", years=[2019])] * 10)
    trace = Trace()

    result = analyst(model, dataset, max_steps=3).run("Q", trace)

    assert result.status == "step_limit"
    assert result.answer == ""
    assert result.error == "no answer after 3 steps"
    assert len(model.requests) == 3
    assert len(result.tool_runs) == 3
    assert [step.kind for step in trace.steps] == ["model", "tool"] * 3


def test_an_empty_reply_gets_a_nudge(dataset: Dataset) -> None:
    model = ScriptedChat([say(""), say("300 accidents.")])

    result = analyst(model, dataset).run("Q", Trace())

    assert (result.status, result.steps) == ("answered", 2)
    assert model.requests[1][0][-1] == Message("user", NUDGE)


def test_empty_replies_also_count_towards_the_limit(dataset: Dataset) -> None:
    result = analyst(ScriptedChat([say("")] * 5), dataset, max_steps=2).run("Q", Trace())

    assert result.status == "step_limit"


def test_a_model_error_ends_the_run(dataset: Dataset) -> None:
    trace = Trace()

    result = analyst(TimingOut(), dataset).run("Q", trace)

    assert result.status == "model_error"
    assert result.error == "qwen2.5:3b did not answer in time"
    assert trace.steps[0].error == "qwen2.5:3b did not answer in time"


def test_steps_are_timed(dataset: Dataset) -> None:
    trace = Trace()

    analyst(ScriptedChat([call("query", years=[2019]), say("ok")]), dataset).run("Q", trace)

    assert [step.duration_ms for step in trace.steps] == [250.0, 250.0, 250.0]


def test_a_long_tool_result_is_cut_before_it_reaches_the_model(dataset: Dataset) -> None:
    model = ScriptedChat([call("quality_report", years=[2019]), say("ok")])
    trace = Trace()

    analyst(model, dataset).run("Q", trace)

    sent = model.requests[1][0][-1].content
    assert len(sent) <= MAX_RESULT_CHARS + 50
    assert trace.steps[1].result_chars >= len(sent) - 50


def test_shorten() -> None:
    assert shorten("abcdef", limit=10) == "abcdef"
    assert shorten("abcdef", limit=4) == "abcd... [2 more characters cut]"


def test_max_steps_must_be_positive(dataset: Dataset) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        Analyst(ScriptedChat([]), Registry(dataset), max_steps=0)


def test_an_empty_data_directory_says_so(tmp_path: Path) -> None:
    model = ScriptedChat([say("ok")])

    analyst(model, Dataset(tmp_path)).run("Q", Trace())

    assert "Years with data: none." in model.requests[0][0][0].content
