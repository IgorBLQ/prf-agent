"""Chat models: Ollama's ``/api/chat`` with tools, and a scripted fake for the tests.

The orchestrator only knows the ``ChatModel`` protocol: send the conversation and the tool
schemas, get the next assistant message back. Ollama answers either with text or with tool calls;
the caller runs the tools and sends their results back as ``tool`` messages.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx

Role = Literal["system", "user", "assistant", "tool"]

DEFAULT_URL = "http://localhost:11434"
DEFAULT_TIMEOUT = 120.0


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    #: For ``tool`` messages: which tool produced the content.
    tool_name: str | None = None

    def to_ollama(self) -> dict[str, Any]:
        """The message as Ollama's ``messages`` list expects it."""
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = [
                {"function": {"name": call.name, "arguments": call.arguments}}
                for call in self.tool_calls
            ]
        if self.tool_name is not None:
            data["tool_name"] = self.tool_name
        return data


class ChatModel(Protocol):
    def chat(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> Message:
        """The model's next message for the conversation so far."""
        ...


class LLMError(RuntimeError):
    """The model could not give an answer."""


class LLMTimeoutError(LLMError):
    """The model took longer than the timeout."""


class LLMUnavailableError(LLMError):
    """The model server could not be reached."""


class LLMResponseError(LLMError):
    """The model server answered with an error or with something that is not a chat reply."""


class OllamaChat:
    """A model served by Ollama, called through ``POST /api/chat`` without streaming."""

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_URL,
        timeout: float = DEFAULT_TIMEOUT,
        options: dict[str, Any] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        #: Temperature 0 by default: the same question should call the same tools.
        self.options = {"temperature": 0} if options is None else options
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout)

    def request(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> dict[str, Any]:
        """The body sent to ``/api/chat``."""
        return {
            "model": self.model,
            "messages": [message.to_ollama() for message in messages],
            "tools": list(tools),
            "stream": False,
            "options": self.options,
        }

    def chat(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> Message:
        try:
            response = self._client.post("/api/chat", json=self.request(messages, tools))
            response.raise_for_status()
        except httpx.TimeoutException as error:
            raise LLMTimeoutError(f"{self.model} did not answer in time") from error
        except httpx.HTTPStatusError as error:
            raise LLMResponseError(
                f"Ollama answered {error.response.status_code}: {_error_text(error.response)}"
            ) from error
        except httpx.TransportError as error:
            raise LLMUnavailableError(f"cannot reach Ollama: {error}") from error
        return parse_reply(response)

    def models(self) -> list[str]:
        """The models the Ollama server has pulled, from ``GET /api/tags``."""
        try:
            response = self._client.get("/api/tags")
            response.raise_for_status()
        except httpx.TimeoutException as error:
            raise LLMTimeoutError("Ollama did not list its models in time") from error
        except httpx.HTTPStatusError as error:
            raise LLMResponseError(
                f"Ollama answered {error.response.status_code}: {_error_text(error.response)}"
            ) from error
        except httpx.TransportError as error:
            raise LLMUnavailableError(f"cannot reach Ollama: {error}") from error
        try:
            return [str(model["name"]) for model in response.json()["models"]]
        except (ValueError, KeyError, TypeError) as error:
            raise LLMResponseError(f"not a model list: {response.text[:200]!r}") from error

    def close(self) -> None:
        self._client.close()


def parse_reply(response: httpx.Response) -> Message:
    """The assistant message of an ``/api/chat`` reply."""
    try:
        message = response.json()["message"]
        calls = tuple(_tool_call(call["function"]) for call in message.get("tool_calls") or [])
        return Message(role="assistant", content=message.get("content") or "", tool_calls=calls)
    except (ValueError, KeyError, TypeError) as error:
        raise LLMResponseError(f"not a chat reply: {response.text[:200]!r}") from error


def _tool_call(function: dict[str, Any]) -> ToolCall:
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        # Some models send the arguments as a JSON string instead of an object.
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise TypeError(f"tool arguments must be an object, not {arguments!r}")
    return ToolCall(name=str(function["name"]), arguments=arguments)


def _error_text(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"])
    except (ValueError, KeyError, TypeError):
        return response.text[:200]


class ScriptExhaustedError(LLMError):
    """The scripted model was asked for more replies than it has."""


class ScriptedChat:
    """A fake model that replays a fixed list of replies, one per call, and records the calls.

    It makes the orchestrator's tests deterministic: no network, no sampling, and every request
    the orchestrator made can be checked afterwards.
    """

    def __init__(self, replies: Iterable[Message]) -> None:
        self.replies = list(replies)
        #: Every conversation and tool list the model was sent, in order.
        self.requests: list[tuple[list[Message], list[dict[str, Any]]]] = []

    def chat(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> Message:
        self.requests.append((list(messages), list(tools)))
        if len(self.requests) > len(self.replies):
            raise ScriptExhaustedError(
                f"the script has {len(self.replies)} replies and was asked for another"
            )
        return self.replies[len(self.requests) - 1]


def say(text: str) -> Message:
    """A scripted assistant reply with text only."""
    return Message(role="assistant", content=text)


def call(name: str, **arguments: Any) -> Message:
    """A scripted assistant reply that calls one tool."""
    return Message(role="assistant", tool_calls=(ToolCall(name, arguments),))
