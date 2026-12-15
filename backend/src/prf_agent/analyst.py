"""The analyst: the tool loop that turns a question into an answer.

Send the conversation and the tool schemas to the model. If it asks for tools, run them and send
the results back as ``tool`` messages; if it answers in text, stop. A step is one model call, and
the loop stops after ``max_steps`` of them, so a model that keeps calling tools cannot run
forever.
"""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from prf_agent.llm import ChatModel, LLMError, Message
from prf_agent.tools import Registry
from prf_agent.trace import Trace

DEFAULT_MAX_STEPS = 6
#: Tool results longer than this are cut before they go to the model, to fit its context.
MAX_RESULT_CHARS = 12_000

SYSTEM_PROMPT = """You are a data analyst for the open accident data of the Brazilian Federal \
Highway Police (PRF). Answer with numbers that come from the tools, never from memory. \
Years with data: {years}. Call the tools you need, then answer in one short paragraph, in the \
language of the question, giving the numbers and the years they refer to."""

NUDGE = "Answer the question in text now, or call a tool."

Status = Literal["answered", "step_limit", "model_error"]


@dataclass(frozen=True)
class ToolRun:
    """A tool the analyst ran, with what it returned: the reviewer checks answers against these."""

    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass
class AnalystResult:
    status: Status
    answer: str
    steps: int
    tool_runs: list[ToolRun] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    error: str | None = None


class Analyst:
    role = "analyst"

    def __init__(
        self,
        model: ChatModel,
        registry: Registry,
        max_steps: int = DEFAULT_MAX_STEPS,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.model = model
        self.registry = registry
        self.max_steps = max_steps
        self._clock = clock

    def system_prompt(self) -> str:
        years = self.registry.dataset.available_years()
        listed = ", ".join(map(str, years)) if years else "none"
        return SYSTEM_PROMPT.format(years=listed)

    def run(self, question: str, trace: Trace, notes: Sequence[str] = ()) -> AnalystResult:
        """Answer ``question``; ``notes`` are extra instructions, such as a plan or a review."""
        messages = [Message("system", self.system_prompt()), Message("user", question)]
        messages += [Message("user", note) for note in notes]
        tool_runs: list[ToolRun] = []
        schemas = self.registry.schemas()

        for step in range(1, self.max_steps + 1):
            start = self._clock()
            try:
                reply = self.model.chat(messages, schemas)
            except LLMError as error:
                trace.model(self.role, self._since(start), error=str(error))
                return AnalystResult("model_error", "", step, tool_runs, messages, error=str(error))
            names = [call.name for call in reply.tool_calls]
            trace.model(self.role, self._since(start), reply.content, names)
            messages.append(reply)

            if not reply.tool_calls:
                if reply.content.strip():
                    return AnalystResult(
                        "answered", reply.content.strip(), step, tool_runs, messages
                    )
                messages.append(Message("user", NUDGE))
                continue

            for call in reply.tool_calls:
                start = self._clock()
                result = self.registry.call(call.name, call.arguments)
                text = json.dumps(result, ensure_ascii=False)
                trace.tool(
                    self.role,
                    self._since(start),
                    call.name,
                    call.arguments,
                    len(text),
                    result.get("error"),
                )
                tool_runs.append(ToolRun(call.name, call.arguments, result))
                messages.append(Message("tool", shorten(text), tool_name=call.name))

        return AnalystResult(
            "step_limit",
            "",
            self.max_steps,
            tool_runs,
            messages,
            error=f"no answer after {self.max_steps} steps",
        )

    def _since(self, start: float) -> float:
        return round((self._clock() - start) * 1000, 1)


def shorten(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    """Cut a tool result to ``limit`` characters, saying how much was left out."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [{len(text) - limit} more characters cut]"
