"""The reviewer: checks every number of an answer against the tools, in code.

It runs again each tool call of the analyst that succeeded and collects every number in the
results. A number of the answer must be one of them (allowing the rounding of the answer, and
shares written as percentages), a year of the arguments, or a number of the question. Anything
else is a number the model made up, and the answer is rejected. No model takes part: the check is
the same every time.
"""

import math
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from prf_agent.analyst import ToolRun
from prf_agent.tools import Registry
from prf_agent.trace import Trace

#: A number as people write it: 300, 1,234, 1.234, 3.3, 3,3 or 3.3%.
NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*%?")


@dataclass(frozen=True)
class Review:
    approved: bool
    checked: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    reason: str = ""


class Reviewer:
    role = "reviewer"

    def __init__(self, registry: Registry, clock: Callable[[], float] = time.perf_counter) -> None:
        self.registry = registry
        self._clock = clock

    def run(self, question: str, answer: str, tool_runs: list[ToolRun], trace: Trace) -> Review:
        # A call that failed returned no numbers, so it is no evidence and is not run again.
        evidence = [run for run in tool_runs if "error" not in run.result]
        results = []
        for run in evidence:
            start = self._clock()
            result = self.registry.call(run.name, run.arguments)
            trace.tool(
                self.role,
                self._since(start),
                run.name,
                run.arguments,
                len(str(result)),
                result.get("error"),
            )
            results.append(result)
        start = self._clock()
        review = check(question, answer, evidence, results)
        verdict = "approved" if review.approved else "rejected"
        trace.review(
            self.role,
            self._since(start),
            f"{verdict}: {len(review.checked)} numbers checked",
            None if review.approved else review.reason,
        )
        return review

    def _since(self, start: float) -> float:
        return round((self._clock() - start) * 1000, 1)


def check(
    question: str, answer: str, tool_runs: list[ToolRun], results: list[dict[str, Any]]
) -> Review:
    """Compare the numbers of ``answer`` with the ``results`` of running ``tool_runs`` again."""
    changed = [
        run.name for run, result in zip(tool_runs, results, strict=True) if run.result != result
    ]
    if changed:
        return Review(False, reason=f"the tools gave different results on a second run: {changed}")

    text = answer
    for value in _walk(results):
        if isinstance(value, str) and any(char.isdigit() for char in value):
            text = text.replace(value, " ")
    numbers = NUMBER.findall(text)
    if numbers and not tool_runs:
        return Review(False, numbers, numbers, "the answer has numbers but no tool call succeeded")

    known = [value for value in _walk(results) if _is_number(value)]
    allowed: set[float] = set(_years(tool_runs))
    allowed |= {len(value) for value in _walk(results) if isinstance(value, list)}
    for token in NUMBER.findall(question):
        allowed |= readings(token)
    unmatched = [
        token for token in numbers if not _matches(token, known) and not readings(token) & allowed
    ]
    if unmatched:
        reason = f"numbers not found in the tool results: {', '.join(unmatched)}"
        return Review(False, numbers, unmatched, reason)
    return Review(True, numbers)


def readings(token: str) -> set[float]:
    """The values a written number can mean: ``1,234`` is 1234 in English, 1.234 in Portuguese."""
    return {value for value, _ in _readings(token)}


def _readings(token: str) -> list[tuple[float, int]]:
    """Each reading of ``token`` with its number of decimals, in English and Portuguese style."""
    digits = token.rstrip("%")
    found = []
    for thousands, decimal in ((",", "."), (".", ",")):
        whole, _, fraction = digits.partition(decimal)
        groups = whole.split(thousands)
        if not all(part.isdigit() for part in [*groups, fraction or "0"]):
            continue
        if len(groups) > 1 and (len(groups[0]) > 3 or any(len(g) != 3 for g in groups[1:])):
            continue
        found.append((float("".join(groups) + "." + (fraction or "0")), len(fraction)))
    return found


def _matches(token: str, known: list[float]) -> bool:
    scale = 100 if token.endswith("%") else 1
    for reading, decimals in _readings(token):
        tolerance = 0.5 * 10**-decimals + 1e-9
        for value in known:
            if math.isclose(reading, value * scale, abs_tol=tolerance) or math.isclose(
                reading, value, abs_tol=tolerance
            ):
                return True
    return False


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _years(tool_runs: list[ToolRun]) -> Iterator[int]:
    for run in tool_runs:
        for key in ("years", "before", "after"):
            value = run.arguments.get(key)
            if isinstance(value, int):
                yield value
            elif isinstance(value, list):
                yield from (year for year in value if isinstance(year, int))


def _walk(value: Any) -> Iterator[Any]:
    """Every value inside nested lists and dicts, containers included."""
    yield value
    if isinstance(value, dict):
        for item in value.values():
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)
