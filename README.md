# BusyAI

An agentic AI workflow that reads a business request, reasons over several steps, retrieves enterprise knowledge and calls external tools or APIs to produce a structured response.

The demo use case is a purchase request assistant: "We need 40 laptops from Vendor X for about 30,000 EUR, delivered by March" goes in, and a validated, cited JSON decision comes out, or the run pauses for a human reviewer. See the full [implementation plan](docs/implementation-plan.md).

**Status:** milestone 1 of 7 (skeleton). The service runs, reports health, and checks Neon; the agent itself arrives in milestones 2 to 5.

## Run it locally

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                       # install dependencies into .venv
cp .env.example .env          # then fill in the keys you have
uv run python -m app          # http://127.0.0.1:8000, auto-reload
```

Use `python -m app` rather than calling `uvicorn` directly on Windows: it selects an event loop that psycopg's async driver supports.

| URL | What it is |
| --- | --- |
| `/` | Overview page with live service status |
| `/healthz` | Liveness: the process is up |
| `/readyz` | Readiness: database and model keys; 503 if a configured dependency fails |
| `/docs` | OpenAPI docs |

## Checks

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
uv run pre-commit install    # optional: run the checks on every commit
```

CI runs the same checks on every pull request, then builds the Docker image and smoke-tests `/healthz`.

## Docker

```bash
docker build -t busyai .
docker run --rm -p 8000:8000 --env-file .env busyai
```

One Uvicorn worker, non-root user, `$PORT` honoured for Render.

## Configuration

All settings come from environment variables (see [.env.example](.env.example)). Keys stay optional until the milestone that needs them, and `/readyz` shows which are missing. Never commit `.env`.

## Layout

```text
app/
  api/        # FastAPI routes (health now; requests, approvals, admin later)
  web/        # Jinja templates and static assets
  log.py      # JSON logs with a per-request id
  settings.py # pydantic-settings config
  main.py     # app factory, request-id middleware, error envelope
tests/
docs/implementation-plan.md
```
