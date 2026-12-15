from collections.abc import Iterator, Sequence
from typing import Any

from prf_agent.data import Dataset
from prf_agent.llm import LLMTimeoutError, Message, ScriptedChat, call, say
from prf_agent.orchestrator import Orchestrator, Outcome
from prf_agent.tools import Registry

PLAN = say("1. query years=[2019]\n2. answer with the total")


def ticking() -> Iterator[float]:
    now = 0.0
    while True:
        yield now
        now += 0.1


def orchestrator(model: ScriptedChat, dataset: Dataset, max_steps: int = 4) -> Orchestrator:
    clock = ticking()
    return Orchestrator(model, Registry(dataset), max_steps, clock=lambda: next(clock))


def roles(outcome: Outcome) -> list[tuple[str, str]]:
    return [(step.role, step.kind) for step in outcome.trace.steps]


def test_a_checked_answer_is_approved(dataset: Dataset) -> None:
    model = ScriptedChat([PLAN, call("query", years=[2019]), say("There were 300 in 2019.")])

    outcome = orchestrator(model, dataset).run("How many accidents in 2019?")

    assert (outcome.status, outcome.answer, outcome.attempts) == (
        "approved",
        "There were 300 in 2019.",
        1,
    )
    assert outcome.plan == ["query years=[2019]", "answer with the total"]
    assert outcome.review is not None
    assert outcome.review.checked == ["300", "2019"]
    assert roles(outcome) == [
        ("planner", "model"),
        ("analyst", "model"),
        ("analyst", "tool"),
        ("analyst", "model"),
        ("reviewer", "tool"),
        ("reviewer", "review"),
    ]


def test_the_analyst_reads_the_plan(dataset: Dataset) -> None:
    model = ScriptedChat([PLAN, say("No numbers here.")])

    orchestrator(model, dataset).run("Q")

    analyst_messages = model.requests[1][0]
    assert analyst_messages[2].content.startswith("Suggested plan")
    assert "1. query years=[2019]" in analyst_messages[2].content


def test_a_wrong_number_gets_one_retry(dataset: Dataset) -> None:
    model = ScriptedChat(
        [
            PLAN,
            call("query", years=[2019]),
            say("There were 301 accidents."),
            call("query", years=[2019]),
            say("There were 300 accidents."),
        ]
    )

    outcome = orchestrator(model, dataset).run("Q")

    assert (outcome.status, outcome.answer, outcome.attempts) == (
        "approved",
        "There were 300 accidents.",
        2,
    )
    retry = model.requests[3][0][3]
    assert retry.role == "user"
    assert "rejected your previous answer: 'There were 301 accidents.'" in retry.content
    assert "numbers not found in the tool results: 301" in retry.content
    assert [step.content for step in outcome.trace.steps if step.kind == "review"] == [
        "rejected: 1 numbers checked",
        "approved: 1 numbers checked",
    ]


def test_two_wrong_answers_are_rejected(dataset: Dataset) -> None:
    model = ScriptedChat(
        [PLAN, call("query", years=[2019]), say("301."), call("query", years=[2019]), say("302.")]
    )

    outcome = orchestrator(model, dataset).run("Q")

    assert (outcome.status, outcome.answer, outcome.attempts) == ("rejected", "302.", 2)
    assert outcome.error == "numbers not found in the tool results: 302"
    assert len(outcome.results) == 2


def test_a_made_up_number_without_tools_is_rejected(dataset: Dataset) -> None:
    model = ScriptedChat([PLAN, say("There were 300."), say("There were 300.")])

    outcome = orchestrator(model, dataset).run("Q")

    assert outcome.status == "rejected"
    assert outcome.error == "the answer has numbers but no tool call succeeded"


def test_the_step_limit_stops_the_run_without_a_review(dataset: Dataset) -> None:
    model = ScriptedChat([PLAN] + [call("query", years=[2019])] * 4)

    outcome = orchestrator(model, dataset, max_steps=2).run("Q")

    assert (outcome.status, outcome.answer) == ("step_limit", "")
    assert outcome.error == "no answer after 2 steps"
    assert "reviewer" not in {role for role, _ in roles(outcome)}


def test_a_model_error_stops_the_run(dataset: Dataset) -> None:
    class Flaky(ScriptedChat):
        def chat(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> Message:
            if self.requests:
                raise LLMTimeoutError("qwen2.5:3b did not answer in time")
            return super().chat(messages, tools)

    clock = ticking()
    outcome = Orchestrator(Flaky([PLAN]), Registry(dataset), clock=lambda: next(clock)).run("Q")

    assert outcome.status == "model_error"
    assert outcome.error == "qwen2.5:3b did not answer in time"


def test_without_a_plan_the_analyst_still_works(dataset: Dataset) -> None:
    model = ScriptedChat([say(""), call("query", years=[2019]), say("300 in 2019.")])

    outcome = orchestrator(model, dataset).run("Q")

    assert outcome.plan == []
    assert outcome.status == "approved"
    assert [message.role for message in model.requests[1][0]] == ["system", "user"]
