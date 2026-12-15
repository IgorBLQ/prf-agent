"""The trace of a run: one entry for each model call and each tool call, in order.

The front-end shows it next to the answer, and every entry is also written to the log, so a
wrong answer can be followed back to the call that went wrong.
"""

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

logger = logging.getLogger("prf_agent.trace")

Kind = Literal["model", "tool", "review"]


@dataclass(frozen=True)
class Step:
    index: int
    #: Which part of the orchestrator acted, such as ``analyst``.
    role: str
    kind: Kind
    duration_ms: float
    #: For model steps: the text of the reply and the tools it asked for. For review steps: the
    #: verdict.
    content: str = ""
    tool_calls: list[str] = field(default_factory=list)
    #: For tool steps: what was called and how big the result was.
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    result_chars: int = 0
    error: str | None = None


class Trace:
    def __init__(self) -> None:
        self.steps: list[Step] = []

    def model(
        self,
        role: str,
        duration_ms: float,
        content: str = "",
        tool_calls: list[str] | None = None,
        error: str | None = None,
    ) -> Step:
        return self._add(
            role=role,
            kind="model",
            duration_ms=duration_ms,
            content=content,
            tool_calls=tool_calls or [],
            error=error,
        )

    def tool(
        self,
        role: str,
        duration_ms: float,
        tool: str,
        arguments: dict[str, Any],
        result_chars: int,
        error: str | None = None,
    ) -> Step:
        return self._add(
            role=role,
            kind="tool",
            duration_ms=duration_ms,
            tool=tool,
            arguments=arguments,
            result_chars=result_chars,
            error=error,
        )

    def review(self, role: str, duration_ms: float, verdict: str, error: str | None = None) -> Step:
        """A check made in code, such as the reviewer's verdict on an answer."""
        return self._add(
            role=role, kind="review", duration_ms=duration_ms, content=verdict, error=error
        )

    def as_dicts(self) -> list[dict[str, Any]]:
        """The steps as JSON data, for the API."""
        return [asdict(step) for step in self.steps]

    def _add(self, **fields: Any) -> Step:
        step = Step(index=len(self.steps) + 1, **fields)
        self.steps.append(step)
        logger.info("%s", _describe(step))
        return step


def _describe(step: Step) -> str:
    head = f"step {step.index} {step.role} {step.kind} {step.duration_ms:.0f} ms"
    if step.kind == "tool":
        body = f"{step.tool}({step.arguments}) -> {step.result_chars} chars"
    elif step.kind == "review":
        body = step.content
    elif step.tool_calls:
        body = "calls " + ", ".join(step.tool_calls)
    else:
        body = f"says {step.content[:80]!r}"
    return f"{head}: {body}" + (f" ERROR {step.error}" if step.error else "")
