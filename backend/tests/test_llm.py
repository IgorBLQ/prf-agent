import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from record_ollama import SCENARIOS

from prf_agent.llm import (
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    Message,
    OllamaChat,
    ScriptedChat,
    ScriptExhaustedError,
    ToolCall,
    call,
    say,
)
from prf_agent.tools import TOOLS

RECORDED = Path(__file__).parent / "fixtures" / "ollama"
SCHEMAS = [tool.schema() for tool in TOOLS]
QUESTION = [Message("user", "How many accidents were there in each state in 2019?")]


def recorded(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((RECORDED / f"{name}.json").read_text(encoding="utf-8"))
    return data


def replaying(name: str, seen: list[httpx.Request] | None = None) -> OllamaChat:
    """An OllamaChat whose HTTP calls get the recorded reply instead of reaching Ollama."""
    reply = recorded(name)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(reply["status"], json=reply["response"])

    client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))
    return OllamaChat(reply["request"]["model"], client=client)


def failing(error: Exception) -> OllamaChat:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error

    client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))
    return OllamaChat("qwen2.5:3b", client=client)


def answering(status: int, body: bytes) -> OllamaChat:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=body)

    client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))
    return OllamaChat("qwen2.5:3b", client=client)


# The request


def test_the_request_has_the_ollama_shape() -> None:
    seen: list[httpx.Request] = []
    conversation = [
        Message("system", "Use the tools."),
        *QUESTION,
        Message("assistant", tool_calls=(ToolCall("query", {"years": [2019]}),)),
        Message("tool", '{"total": 300}', tool_name="query"),
    ]

    replaying("text_reply", seen).chat(conversation, SCHEMAS)

    [request] = seen
    assert request.method == "POST"
    assert request.url.path == "/api/chat"
    body = json.loads(request.content)
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0}
    assert body["tools"] == SCHEMAS
    assert body["messages"] == [
        {"role": "system", "content": "Use the tools."},
        {"role": "user", "content": QUESTION[0].content},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "query", "arguments": {"years": [2019]}}}],
        },
        {"role": "tool", "content": '{"total": 300}', "tool_name": "query"},
    ]


def test_options_can_be_changed() -> None:
    chat = OllamaChat("qwen2.5:3b", options={"temperature": 0.7, "num_ctx": 8192})

    assert chat.request(QUESTION, [])["options"] == {"temperature": 0.7, "num_ctx": 8192}
    chat.close()


# Recorded replies of a real Ollama


def test_a_recorded_text_reply() -> None:
    reply = replaying("text_reply").chat(QUESTION, [])

    assert reply.role == "assistant"
    assert reply.content.strip()
    assert reply.tool_calls == ()


def test_a_recorded_tool_call() -> None:
    reply = replaying("tool_call").chat(QUESTION, SCHEMAS)

    assert reply.tool_calls
    names = {tool.name for tool in TOOLS}
    for tool_call in reply.tool_calls:
        assert tool_call.name in names
        assert isinstance(tool_call.arguments, dict)


def test_a_recorded_answer_after_a_tool_result() -> None:
    """Ollama took the tool message in this client's format and answered from it."""
    _, conversation, _ = SCENARIOS["after_tool_result"]
    reply = replaying("after_tool_result").chat(conversation, SCHEMAS)

    assert "39" in reply.content
    assert reply.tool_calls == ()


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_client_still_sends_what_was_recorded(name: str) -> None:
    """If the request format changes, the recordings are stale: re-record them."""
    _, conversation, with_tools = SCENARIOS[name]
    reply = recorded(name)
    chat = OllamaChat(reply["request"]["model"])

    assert chat.request(conversation, SCHEMAS if with_tools else []) == reply["request"]
    chat.close()


def test_a_recorded_unknown_model_is_a_response_error() -> None:
    with pytest.raises(LLMResponseError, match=r"Ollama answered 404: model .* not found"):
        replaying("unknown_model").chat(QUESTION, [])


# Replies written by hand, for the cases a recording cannot provoke


def test_arguments_sent_as_a_json_string_are_parsed() -> None:
    body = {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "query", "arguments": '{"years": [2019]}'}}],
        }
    }
    reply = answering(200, json.dumps(body).encode()).chat(QUESTION, SCHEMAS)

    assert reply.tool_calls == (ToolCall("query", {"years": [2019]}),)


def test_missing_content_and_arguments_become_empty() -> None:
    body = {"message": {"role": "assistant", "tool_calls": [{"function": {"name": "query"}}]}}
    reply = answering(200, json.dumps(body).encode()).chat(QUESTION, SCHEMAS)

    assert reply == Message("assistant", "", (ToolCall("query", {}),))


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b'{"done": true}',
        b'{"message": {"tool_calls": [{"function": {}}]}}',
        b'{"message": {"tool_calls": [{"function": {"name": "query", "arguments": "{oops"}}]}}',
        b'{"message": {"tool_calls": [{"function": {"name": "query", "arguments": [2019]}}]}}',
    ],
    ids=["not json", "no message", "no tool name", "bad json arguments", "list arguments"],
)
def test_a_reply_that_is_not_a_chat_reply_is_a_response_error(body: bytes) -> None:
    with pytest.raises(LLMResponseError, match="not a chat reply"):
        answering(200, body).chat(QUESTION, [])


def test_a_server_error_without_json_keeps_the_text() -> None:
    with pytest.raises(LLMResponseError, match="Ollama answered 502: Bad Gateway"):
        answering(502, b"Bad Gateway").chat(QUESTION, [])


# Network failures


def test_a_timeout_is_a_timeout_error() -> None:
    with pytest.raises(LLMTimeoutError, match=r"qwen2\.5:3b did not answer in time"):
        failing(httpx.ReadTimeout("timed out")).chat(QUESTION, [])


def test_an_unreachable_server_is_an_unavailable_error() -> None:
    with pytest.raises(LLMUnavailableError, match="cannot reach Ollama"):
        failing(httpx.ConnectError("connection refused")).chat(QUESTION, [])


# The scripted fake


def test_the_script_replays_its_replies_in_order_and_records_the_requests() -> None:
    model = ScriptedChat([call("query", years=[2019]), say("300 accidents.")])

    first = model.chat(QUESTION, SCHEMAS)
    second = model.chat([*QUESTION, first], SCHEMAS)

    assert first == Message("assistant", tool_calls=(ToolCall("query", {"years": [2019]}),))
    assert second == Message("assistant", "300 accidents.")
    assert [len(messages) for messages, _ in model.requests] == [1, 2]
    assert all(tools == SCHEMAS for _, tools in model.requests)


def test_the_script_runs_out() -> None:
    model = ScriptedChat([say("only one")])
    model.chat(QUESTION, [])

    with pytest.raises(ScriptExhaustedError, match="has 1 replies and was asked for another"):
        model.chat(QUESTION, [])


def _raise(error: Exception) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error

    return handler


def models_client(handler: Callable[[httpx.Request], httpx.Response]) -> OllamaChat:
    transport = httpx.MockTransport(handler)
    return OllamaChat(
        "qwen2.5:3b", client=httpx.Client(base_url="http://ollama", transport=transport)
    )


def test_models_lists_the_pulled_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.path) == ("GET", "/api/tags")
        return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b", "size": 1}]})

    assert models_client(handler).models() == ["qwen2.5:3b"]


@pytest.mark.parametrize(
    ("handler", "error", "message"),
    [
        (lambda request: httpx.Response(200, text="<html>"), LLMResponseError, "not a model list"),
        (
            lambda request: httpx.Response(500, json={"error": "boom"}),
            LLMResponseError,
            "500: boom",
        ),
        (_raise(httpx.ReadTimeout("slow")), LLMTimeoutError, "in time"),
        (_raise(httpx.ConnectError("refused")), LLMUnavailableError, "cannot reach Ollama"),
    ],
)
def test_models_failures_are_typed(
    handler: Callable[[httpx.Request], httpx.Response], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        models_client(handler).models()
