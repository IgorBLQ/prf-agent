"""The planner: turns the question into a short list of tool steps before any tool runs.

A small model answers better when it is told which tools to call first. The planner sees the
tool names and descriptions but cannot call them; its plan goes to the analyst as a note. A plan
is advice: when the planner fails, the analyst works without one.
"""

import re
import time
from collections.abc import Callable

from prf_agent.llm import ChatModel, LLMError, Message
from prf_agent.tools import Registry
from prf_agent.trace import Trace

MAX_PLAN_STEPS = 4

SYSTEM_PROMPT = """You plan how to answer questions about the open accident data of the \
Brazilian Federal Highway Police (PRF) with these tools:
{tools}
Years with data: {years}.
Reply only with a numbered list of at most {limit} short steps, each naming the tool to call \
and its arguments. Do not answer the question."""

NUMBERING = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")


class Planner:
    role = "planner"

    def __init__(
        self, model: ChatModel, registry: Registry, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self.model = model
        self.registry = registry
        self._clock = clock

    def system_prompt(self) -> str:
        tools = "\n".join(
            f"- {schema['function']['name']}: {schema['function']['description']}"
            for schema in self.registry.schemas()
        )
        years = ", ".join(map(str, self.registry.dataset.available_years())) or "none"
        return SYSTEM_PROMPT.format(tools=tools, years=years, limit=MAX_PLAN_STEPS)

    def run(self, question: str, trace: Trace) -> list[str]:
        messages = [Message("system", self.system_prompt()), Message("user", question)]
        start = self._clock()
        try:
            reply = self.model.chat(messages, [])
        except LLMError as error:
            trace.model(self.role, self._since(start), error=str(error))
            return []
        trace.model(self.role, self._since(start), reply.content)
        return parse_plan(reply.content)

    def _since(self, start: float) -> float:
        return round((self._clock() - start) * 1000, 1)


def parse_plan(text: str) -> list[str]:
    """The steps of a plan, without their numbers or bullets, at most ``MAX_PLAN_STEPS``."""
    steps = [NUMBERING.sub("", line).strip() for line in text.splitlines()]
    return [step for step in steps if step][:MAX_PLAN_STEPS]


def as_note(plan: list[str]) -> str:
    """The plan as the note the analyst reads."""
    lines = "\n".join(f"{number}. {step}" for number, step in enumerate(plan, start=1))
    return f"Suggested plan (follow it unless the tool results show it is wrong):\n{lines}"
