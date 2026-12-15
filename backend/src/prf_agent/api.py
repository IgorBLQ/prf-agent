"""The HTTP API: ask a question, get the answer and the trace of how it was found.

- ``POST /chat`` runs the orchestrator on one question.
- ``GET /health`` says whether the data and the model are ready; 503 when one is not.

The model comes from the ``LLM`` environment variable: ``ollama`` (default) or ``fake``, the
rule-based demo model that needs no Ollama. Run it with ``uv run uvicorn prf_agent.api:app``.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from prf_agent import __version__
from prf_agent.config import Settings
from prf_agent.data import Dataset
from prf_agent.demo import DemoChat
from prf_agent.llm import ChatModel, LLMError, OllamaChat
from prf_agent.orchestrator import Orchestrator
from prf_agent.tools import Registry

MAX_QUESTION_CHARS = 500


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_CHARS,
        description="The question, in Portuguese or English.",
        examples=["Quantos acidentes houve em 2019?"],
    )


class ReviewOut(BaseModel):
    approved: bool
    checked: list[str]
    unmatched: list[str]
    reason: str


class StepOut(BaseModel):
    index: int
    role: str
    kind: Literal["model", "tool", "review"]
    duration_ms: float
    content: str
    tool_calls: list[str]
    tool: str | None
    arguments: dict[str, Any]
    result_chars: int
    error: str | None


class ChatResponse(BaseModel):
    status: Literal["approved", "rejected", "step_limit", "model_error"]
    answer: str
    plan: list[str]
    attempts: int
    error: str | None
    review: ReviewOut | None
    trace: list[StepOut]


class Check(BaseModel):
    ok: bool
    detail: str


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    llm: Literal["ollama", "fake"]
    data: Check
    model: Check


class Agent:
    """What the endpoints share: settings, data, tools and the model."""

    def __init__(self, settings: Settings, model: ChatModel | None = None) -> None:
        self.settings = settings
        self.dataset = Dataset(settings.data_dir)
        self.registry = Registry(self.dataset)
        self.model = model or build_model(settings)

    def orchestrator(self) -> Orchestrator:
        return Orchestrator(self.model, self.registry, self.settings.max_steps)

    def data_check(self) -> Check:
        years = self.dataset.available_years()
        if not years:
            return Check(ok=False, detail=f"no PRF files in {self.settings.data_dir}")
        return Check(ok=True, detail="years: " + ", ".join(map(str, years)))

    def model_check(self) -> Check:
        if not isinstance(self.model, OllamaChat):
            return Check(ok=True, detail="fake model, no Ollama needed")
        wanted = self.settings.ollama_model
        try:
            models = self.model.models()
        except LLMError as error:
            return Check(ok=False, detail=str(error))
        if wanted not in models and f"{wanted}:latest" not in models:
            return Check(ok=False, detail=f"{wanted} is not pulled; Ollama has: {models}")
        return Check(ok=True, detail=f"{wanted} is ready")

    def close(self) -> None:
        if isinstance(self.model, OllamaChat):
            self.model.close()


def build_model(settings: Settings) -> ChatModel:
    if settings.llm == "fake":
        return DemoChat()
    return OllamaChat(
        settings.ollama_model, base_url=settings.ollama_url, timeout=settings.ollama_timeout
    )


def create_app(agent: Agent | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.agent = agent or Agent(Settings.from_env())
        yield
        app.state.agent.close()

    app = FastAPI(title="prf-agent", version=__version__, lifespan=lifespan)

    @app.post("/chat")
    def chat(body: ChatRequest, request: Request) -> ChatResponse:
        """Answer one question with the planner, the analyst and the reviewer."""
        outcome = request.app.state.agent.orchestrator().run(body.question)
        return ChatResponse(
            status=outcome.status,
            answer=outcome.answer,
            plan=outcome.plan,
            attempts=outcome.attempts,
            error=outcome.error,
            review=ReviewOut(**asdict(outcome.review)) if outcome.review else None,
            trace=[StepOut(**step) for step in outcome.trace.as_dicts()],
        )

    @app.get("/health", responses={503: {"model": Health}})
    def health(request: Request) -> JSONResponse:
        """Whether the data directory has PRF files and the model is ready."""
        agent: Agent = request.app.state.agent
        data, model = agent.data_check(), agent.model_check()
        ok = data.ok and model.ok
        body = Health(
            status="ok" if ok else "degraded",
            version=__version__,
            llm=agent.settings.llm,
            data=data,
            model=model,
        )
        return JSONResponse(body.model_dump(), status_code=200 if ok else 503)

    return app


app = create_app()
