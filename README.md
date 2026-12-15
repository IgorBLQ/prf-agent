# prf-agent

[![Tests](https://github.com/IgorBLQ/prf-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/IgorBLQ/prf-agent/actions/workflows/tests.yml)
[![Web](https://github.com/IgorBLQ/prf-agent/actions/workflows/web.yml/badge.svg)](https://github.com/IgorBLQ/prf-agent/actions/workflows/web.yml)
[![Compose](https://github.com/IgorBLQ/prf-agent/actions/workflows/compose.yml/badge.svg)](https://github.com/IgorBLQ/prf-agent/actions/workflows/compose.yml)

Ask questions about the PRF open accident data in plain language. A local LLM served by
[Ollama](https://ollama.com) answers by calling [prf-qa](https://github.com/IgorBLQ/prf-qa) as
typed tools, coordinated by a small planner/analyst/reviewer orchestrator.

Work in progress: see the [roadmap](https://github.com/IgorBLQ/prf-agent/issues).

## Run it with Docker

Download some years of PRF data into `data/raw`, then start everything:

```bash
uv run --project backend prf-qa download 2019-2021
docker compose up --build
```

Open <http://localhost:3000>. The first start downloads the model (`qwen2.5:3b`, 1.9 GB) into a
volume. The containers wait for each other: Ollama, the model, the API and then the chat. If the
API stays unhealthy, <http://localhost:8000/health> says what is missing.

To change the model, the ports or the data folder, copy `.env.example` to `.env`.

On Windows and macOS, Ollama in Docker may not reach the graphics card. To use an
[Ollama installed on the computer](https://ollama.com/download) instead, pull the model there and
leave the Ollama containers out:

```bash
ollama pull qwen2.5:3b
docker compose -f compose.yaml -f compose.no-ollama.yaml up --build
```

The same command with `LLM=fake` in `.env` runs the demo model, with no Ollama at all.

## Layout

| Folder | What lives there |
|---|---|
| `backend/` | Python package `prf_agent`: tools, orchestrator and FastAPI app |
| `frontend/` | Next.js chat that shows the answer and the trace of every step |
| `compose.yaml` | Ollama, the API and the chat together |

## Development

```bash
cd backend
uv sync
uv run pre-commit install
uv run pytest
```

### Run the API

The API reads its settings from environment variables:

| Variable | Default | What it sets |
|---|---|---|
| `LLM` | `ollama` | `ollama` for the real model, `fake` for a rule-based demo model that needs no Ollama |
| `OLLAMA_URL` | `http://localhost:11434` | Where Ollama listens |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Which model answers |
| `OLLAMA_TIMEOUT` | `120` | Seconds to wait for one reply |
| `DATA_DIR` | `data/raw` | Folder with the `datatranYYYY.zip` files of the PRF |
| `MAX_STEPS` | `6` | Model calls the analyst may make per attempt |

From `backend/`, with the demo model and the test data:

```bash
LLM=fake DATA_DIR=tests/fixtures uv run uvicorn prf_agent.api:app --reload
```

On Windows PowerShell:

```powershell
$env:LLM = "fake"; $env:DATA_DIR = "tests/fixtures"; uv run uvicorn prf_agent.api:app --reload
```

Then open <http://localhost:8000/docs>, or ask a question:

```bash
curl -X POST localhost:8000/chat -H "content-type: application/json" \
  -d '{"question": "Quantos acidentes houve em 2019?"}'
```

`POST /chat` returns the answer, the plan, the reviewer's verdict and the trace of every step.
`GET /health` checks the data folder and the model, and answers 503 when one of them is not ready.

### Run the web app

The chat needs Node.js 22 or newer and the API running. From `frontend/`:

```bash
npm install
npm run dev
```

Open <http://localhost:3000>. The web app forwards questions to the API at `API_URL`
(default `http://localhost:8000`); copy `.env.example` to `.env.local` to change it. Each answer
shows whether the reviewer checked it, and the trace lists the plan, every model and tool call
with its arguments, and the reviewer's verdict.

### Test the web app

From `frontend/`:

```bash
npm run lint       # Biome: lint and format; `npm run format` fixes what it can
npm run typecheck
npm test           # Vitest and Testing Library, with coverage
npx playwright install chromium   # once
npm run e2e        # Playwright on the production build, with the API mocked
```

`tests/contract.test.ts` compares the types of the web app with the API schema in
`backend/tests/snapshots/openapi.json`, so a field changed on one side only fails the tests.

### Smoke test the compose stack

CI builds the images, starts the stack with the demo model and the test data, and asks one
question through the web app. To do the same on your machine:

```bash
export LLM=fake PRF_DATA=./backend/tests/fixtures
docker compose -f compose.yaml -f compose.no-ollama.yaml up --build --detach --wait
python3 backend/scripts/smoke_compose.py
docker compose -f compose.yaml -f compose.no-ollama.yaml down
```

### Tool schemas

The tool schemas are the contract with the model, so a copy of them is kept in
`backend/tests/snapshots/tool_schemas.json` and the tests fail when they change. After changing a
tool on purpose, update the copy from `backend/` and commit it with the change:

```bash
UPDATE_SNAPSHOTS=1 uv run pytest tests/test_contract.py
```

The same goes for the API schema in `backend/tests/snapshots/openapi.json`, the contract with the
front-end: update it with `tests/test_api.py` in place of `tests/test_contract.py`.

On Windows PowerShell:

```powershell
$env:UPDATE_SNAPSHOTS = 1; uv run pytest tests/test_contract.py; Remove-Item Env:UPDATE_SNAPSHOTS
```

### Commit messages

Commits follow [Conventional Commits](https://www.conventionalcommits.org):
`<type>(<scope>): <description>`, in English, lowercase, at most 72 characters and with no final
period, such as `feat(tools): wrap the drift measures as a tool`. The `commit-msg` hook checks each
commit on your machine, and CI checks every commit of a pull request.
