# prf-agent

[![Tests](https://github.com/IgorBLQ/prf-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/IgorBLQ/prf-agent/actions/workflows/tests.yml)

Ask questions about the PRF open accident data in plain language. A local LLM served by
[Ollama](https://ollama.com) answers by calling [prf-qa](https://github.com/IgorBLQ/prf-qa) as
typed tools, coordinated by a small planner/analyst/reviewer orchestrator.

Work in progress: see the [roadmap](https://github.com/IgorBLQ/prf-agent/issues).

## Layout

| Folder | What lives there |
|---|---|
| `backend/` | Python package `prf_agent`: tools, orchestrator and FastAPI app |
| `frontend/` | Next.js chat with the trace of tool calls |

## Development

```bash
cd backend
uv sync
uv run pre-commit install
uv run pytest
```
