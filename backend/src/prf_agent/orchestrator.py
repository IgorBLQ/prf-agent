"""The orchestrator: planner, analyst and reviewer, written by hand, in this order.

1. The planner turns the question into a few tool steps.
2. The analyst runs the tool loop, with the plan as a note, and writes the answer.
3. The reviewer runs the same tools again and checks every number of the answer.
4. If the reviewer rejects the answer, the analyst gets one more try, told which numbers were
   wrong. The second answer is reviewed too, and stands or falls on that review.

Every step of every role goes into one trace.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from prf_agent.analyst import DEFAULT_MAX_STEPS, Analyst, AnalystResult
from prf_agent.llm import ChatModel
from prf_agent.planner import Planner, as_note
from prf_agent.reviewer import Review, Reviewer
from prf_agent.tools import Registry
from prf_agent.trace import Trace

MAX_ATTEMPTS = 2

Status = Literal["approved", "rejected", "step_limit", "model_error"]


@dataclass
class Outcome:
    status: Status
    answer: str
    plan: list[str]
    attempts: int
    trace: Trace
    review: Review | None = None
    error: str | None = None
    results: list[AnalystResult] = field(default_factory=list)


class Orchestrator:
    def __init__(
        self,
        model: ChatModel,
        registry: Registry,
        max_steps: int = DEFAULT_MAX_STEPS,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.planner = Planner(model, registry, clock)
        self.analyst = Analyst(model, registry, max_steps, clock)
        self.reviewer = Reviewer(registry, clock)

    def run(self, question: str) -> Outcome:
        trace = Trace()
        plan = self.planner.run(question, trace)
        notes = [as_note(plan)] if plan else []
        results: list[AnalystResult] = []
        review: Review | None = None

        for attempt in range(1, MAX_ATTEMPTS + 1):
            result = self.analyst.run(question, trace, notes)
            results.append(result)
            if result.status != "answered":
                return Outcome(
                    result.status, "", plan, attempt, trace, review, result.error, results
                )
            review = self.reviewer.run(question, result.answer, result.tool_runs, trace)
            if review.approved:
                return Outcome(
                    "approved", result.answer, plan, attempt, trace, review, None, results
                )
            notes = [*notes, retry_note(result.answer, review)]

        assert review is not None
        return Outcome(
            "rejected", result.answer, plan, MAX_ATTEMPTS, trace, review, review.reason, results
        )


def retry_note(answer: str, review: Review) -> str:
    """What the analyst is told after a rejected answer."""
    return (
        f"A reviewer rejected your previous answer: {answer!r}. "
        f"Reason: {review.reason}. Call the tools again and use only numbers they return."
    )
