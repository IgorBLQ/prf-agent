"""Record real ``/api/chat`` replies from a running Ollama, for the tests of ``OllamaChat``.

The tests replay these files through ``httpx.MockTransport``, so they check the client against
what Ollama really sends, without needing Ollama. Re-record after an Ollama upgrade:

    uv run python scripts/record_ollama.py --model qwen2.5:0.5b

Each file holds the request body, the HTTP status and the JSON reply.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import httpx

from prf_agent.llm import Message, OllamaChat, ToolCall
from prf_agent.tools import TOOLS

FIXTURES = Path(__file__).parents[1] / "tests" / "fixtures" / "ollama"

SYSTEM = "You answer questions about Brazilian federal highway accident data. Use the tools."

SCENARIOS: dict[str, tuple[str, list[Message], bool]] = {
    # name: (which model, conversation, send the tool schemas)
    "text_reply": ("model", [Message("user", "Reply with one short sentence: hello.")], False),
    "tool_call": (
        "model",
        [
            Message("system", SYSTEM),
            Message("user", "How many accidents were there in each state in 2019?"),
        ],
        True,
    ),
    "after_tool_result": (
        "model",
        [
            Message("system", SYSTEM),
            Message("user", "How many accidents were there in each state in 2019?"),
            Message(
                "assistant",
                tool_calls=(ToolCall("query", {"years": [2019], "group_by": ["uf"], "top": 2}),),
            ),
            Message(
                "tool",
                '{"total": 300, "rows": [{"group": {"uf": "MG"}, "value": 39}, '
                '{"group": {"uf": "PR"}, "value": 30}]}',
                tool_name="query",
            ),
        ],
        True,
    ),
    "unknown_model": ("missing", [Message("user", "Hello.")], False),
}


def record(base_url: str, model: str) -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    schemas = [tool.schema() for tool in TOOLS]
    with httpx.Client(base_url=base_url, timeout=300) as client:
        for name, (which, messages, with_tools) in SCENARIOS.items():
            chat = OllamaChat(model if which == "model" else "no-such-model:latest")
            body: dict[str, Any] = chat.request(messages, schemas if with_tools else [])
            response = client.post("/api/chat", json=body)
            reply = {"request": body, "status": response.status_code, "response": response.json()}
            path = FIXTURES / f"{name}.json"
            path.write_text(json.dumps(reply, indent=2, ensure_ascii=False) + "\n", "utf-8")
            print(f"{path.name}: HTTP {response.status_code}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://localhost:11434")
    args = parser.parse_args()
    record(args.url, args.model)


if __name__ == "__main__":
    main()
