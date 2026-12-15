"""A fake model that answers any question without Ollama, for demos and the compose smoke test.

Unlike ``ScriptedChat``, it needs no script: it plays each role by rule. As the planner it
suggests counting accidents in the latest year; as the analyst it calls ``query`` and then
answers with the total it got back. The reviewer approves that answer, so a whole run goes
through the real orchestrator, tools and data, only without a language model.
"""

import json
import re
from collections.abc import Sequence
from typing import Any

from prf_agent.llm import Message, ToolCall

YEARS = re.compile(r"Years with data: ([0-9, ]+)\.")


class DemoChat:
    name = "demo"

    def chat(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> Message:
        year = _latest_year(messages[0].content) if messages else None
        if year is None:
            return Message("assistant", "There is no PRF data to answer with.")
        if not tools:
            return Message("assistant", f"1. query years=[{year}]\n2. answer with the total")
        last = messages[-1]
        if last.role == "tool":
            return Message("assistant", _answer(last.content, year))
        return Message("assistant", tool_calls=(ToolCall("query", {"years": [year]}),))


def _latest_year(system_prompt: str) -> int | None:
    found = YEARS.search(system_prompt)
    if found is None:
        return None
    return max(int(year) for year in found.group(1).split(","))


def _answer(tool_result: str, year: int) -> str:
    result = json.loads(tool_result)
    if "error" in result:
        return f"The query failed: {result['error']}"
    return f"The PRF recorded {result['total']} accidents on federal highways in {year}."
