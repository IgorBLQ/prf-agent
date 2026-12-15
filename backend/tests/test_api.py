import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from prf_agent.api import (
    MAX_QUESTION_CHARS,
    Agent,
    ChatRequest,
    ChatResponse,
    Health,
    create_app,
)
from prf_agent.config import Settings
from prf_agent.demo import DemoChat
from prf_agent.llm import ChatModel, OllamaChat, ScriptedChat, call, say

FIXTURES = Path(__file__).parent / "fixtures"
SNAPSHOT = Path(__file__).parent / "snapshots" / "openapi.json"


def client_for(model: ChatModel, data_dir: Path = FIXTURES, llm: str = "fake") -> TestClient:
    settings = Settings(llm=llm, data_dir=data_dir, max_steps=4)  # type: ignore[arg-type]
    return TestClient(create_app(Agent(settings, model)))


@pytest.fixture
def client() -> Iterator[TestClient]:
    with client_for(DemoChat()) as test_client:
        yield test_client


def ollama(handler: Callable[[httpx.Request], httpx.Response]) -> OllamaChat:
    transport = httpx.MockTransport(handler)
    return OllamaChat(
        "qwen2.5:3b", client=httpx.Client(base_url="http://ollama", transport=transport)
    )


def tags(*names: str) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": name} for name in names]})

    return handler


# --- POST /chat ------------------------------------------------------------------------------


def test_chat_returns_the_answer_and_the_trace(client: TestClient) -> None:
    response = client.post("/chat", json={"question": "Quantos acidentes houve?"})

    assert response.status_code == 200
    body = ChatResponse.model_validate(response.json())
    assert body.status == "approved"
    assert body.answer == "The PRF recorded 300 accidents on federal highways in 2019."
    assert body.plan == ["query years=[2019]", "answer with the total"]
    assert body.review is not None
    assert body.review.checked == ["300", "2019"]
    assert [(step.role, step.kind) for step in body.trace] == [
        ("planner", "model"),
        ("analyst", "model"),
        ("analyst", "tool"),
        ("analyst", "model"),
        ("reviewer", "tool"),
        ("reviewer", "review"),
    ]
    assert body.trace[2].arguments == {"years": [2019]}


def test_a_rejected_answer_is_still_a_200_with_the_reason() -> None:
    model = ScriptedChat(
        [
            say(""),
            call("query", years=[2019]),
            say("301."),
            call("query", years=[2019]),
            say("302."),
        ]
    )
    with client_for(model) as test_client:
        body = test_client.post("/chat", json={"question": "Q"}).json()

    assert body["status"] == "rejected"
    assert body["answer"] == "302."
    assert body["error"] == "numbers not found in the tool results: 302"
    assert body["review"]["unmatched"] == ["302"]


def test_ollama_down_gives_a_model_error_not_a_500() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with client_for(ollama(down), llm="ollama") as test_client:
        response = test_client.post("/chat", json={"question": "Q"})

    assert response.status_code == 200
    assert response.json()["status"] == "model_error"
    assert response.json()["error"].startswith("cannot reach Ollama")
    assert response.json()["review"] is None


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "x" * (MAX_QUESTION_CHARS + 1)},
        {"question": 42},
        {"question": "Q", "model": "gpt"},
    ],
)
def test_bad_requests_are_refused(client: TestClient, body: dict[str, Any]) -> None:
    assert client.post("/chat", json=body).status_code == 422


# --- GET /health -----------------------------------------------------------------------------


def test_health_with_the_fake_model(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert Health.model_validate(response.json()).model_dump() == {
        "status": "ok",
        "version": response.json()["version"],
        "llm": "fake",
        "data": {"ok": True, "detail": "years: 2019"},
        "model": {"ok": True, "detail": "fake model, no Ollama needed"},
    }


@pytest.mark.parametrize("name", ["qwen2.5:3b", "qwen2.5:3b:latest"])
def test_health_finds_the_pulled_model(name: str) -> None:
    with client_for(ollama(tags("llama3.2:1b", name)), llm="ollama") as test_client:
        response = test_client.get("/health")

    assert response.status_code == 200
    assert response.json()["model"] == {"ok": True, "detail": "qwen2.5:3b is ready"}


def test_health_says_when_the_model_is_not_pulled() -> None:
    with client_for(ollama(tags("llama3.2:1b")), llm="ollama") as test_client:
        response = test_client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
    assert response.json()["model"]["detail"] == (
        "qwen2.5:3b is not pulled; Ollama has: ['llama3.2:1b']"
    )


def test_health_says_when_ollama_is_down() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with client_for(ollama(down), llm="ollama") as test_client:
        response = test_client.get("/health")

    assert response.status_code == 503
    assert response.json()["model"]["ok"] is False
    assert response.json()["model"]["detail"].startswith("cannot reach Ollama")


def test_health_says_when_there_is_no_data(tmp_path: Path) -> None:
    with client_for(DemoChat(), data_dir=tmp_path) as test_client:
        response = test_client.get("/health")

    assert response.status_code == 503
    assert response.json()["data"] == {"ok": False, "detail": f"no PRF files in {tmp_path}"}


# --- Settings and schemas --------------------------------------------------------------------


def test_the_app_reads_its_settings_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM", "fake")
    monkeypatch.setenv("DATA_DIR", str(FIXTURES))

    with TestClient(create_app()) as test_client:
        assert test_client.get("/health").json()["llm"] == "fake"
        assert test_client.post("/chat", json={"question": "Q"}).json()["status"] == "approved"


def test_the_ollama_backend_is_built_from_the_settings() -> None:
    settings = Settings(ollama_url="http://ollama:11434", ollama_model="qwen2.5:7b")

    agent = Agent(settings)

    assert isinstance(agent.model, OllamaChat)
    assert agent.model.model == "qwen2.5:7b"
    agent.close()


def test_the_request_schema_limits_the_question() -> None:
    schema = ChatRequest.model_json_schema()["properties"]["question"]

    assert (schema["minLength"], schema["maxLength"]) == (1, MAX_QUESTION_CHARS)


def test_the_openapi_schema_matches_the_snapshot(client: TestClient) -> None:
    """The API is the contract with the front-end: a change must show up in the diff.

    After changing it on purpose, run ``UPDATE_SNAPSHOTS=1 uv run pytest tests/test_api.py``.
    """
    current = client.get("/openapi.json").json()
    current["info"]["version"] = "<version>"
    if os.environ.get("UPDATE_SNAPSHOTS"):
        SNAPSHOT.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", "utf-8")

    assert current == json.loads(SNAPSHOT.read_text(encoding="utf-8")), (
        "The API schema changed. If on purpose, run "
        "`UPDATE_SNAPSHOTS=1 uv run pytest tests/test_api.py` and commit the snapshot."
    )
