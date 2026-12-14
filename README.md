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

### Tool schemas

The tool schemas are the contract with the model, so a copy of them is kept in
`backend/tests/snapshots/tool_schemas.json` and the tests fail when they change. After changing a
tool on purpose, update the copy from `backend/` and commit it with the change:

```bash
UPDATE_SNAPSHOTS=1 uv run pytest tests/test_contract.py
```

On Windows PowerShell:

```powershell
$env:UPDATE_SNAPSHOTS = 1; uv run pytest tests/test_contract.py; Remove-Item Env:UPDATE_SNAPSHOTS
```

### Commit messages

Commits follow [Conventional Commits](https://www.conventionalcommits.org):
`<type>(<scope>): <description>`, in English, lowercase, at most 72 characters and with no final
period, such as `feat(tools): wrap the drift measures as a tool`. The `commit-msg` hook checks each
commit on your machine, and CI checks every commit of a pull request.
