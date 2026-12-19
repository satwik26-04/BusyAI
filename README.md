# BusyAI

An agentic AI workflow that reads a business request, reasons over several steps, retrieves enterprise knowledge and calls external tools or APIs to produce a structured response.

The demo use case is a purchase request assistant: "We need 40 laptops from Vendor X for about 30,000 EUR, delivered by March" goes in, and a validated, cited JSON decision comes out, or the run pauses for a human reviewer. See the full [implementation plan](docs/implementation-plan.md).

**Status:** milestone 5 of 7 (human approval). `POST /requests` runs the full agent; risky runs wait in a reviewer queue at `/review`.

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
| `/review` | Reviewer queue and decision pages (reviewer key) |
| `/docs` | OpenAPI docs |

## The agent

A LangGraph state machine ([app/graph/](app/graph/)), checkpointed to Postgres after every step:

```text
parse -> [clarify] -> plan -> act -> draft -> verify -> [revise once] -> route -> [human review] -> [create PO] -> finalize
                                  \-> abstain (weak retrieval) --------------/
```

- **parse**: the model fills a `RequestSpec`. Missing required fields (item, quantity, amount, currency, vendor, deadline, cost center, requester) pause the run with a clarifying question; nothing is guessed. `cost_center` and `requester` can come from the API call instead.
- **plan**: the model proposes search queries and read-only tool calls. Code always adds the policy-required checks (vendor risk, budget, conversion to EUR) and enforces the 8-step cap.
- **act**: hybrid retrieval plus tool calls; retrieved text that looks like instructions is dropped. Code computes the facts used for routing: amount in EUR, unit price, budget left after the purchase, vendor status.
- **draft**: the model fills the `Decision` schema (recommendation, summary, reasons with citations, confidence, next actions).
- **verify**: five checks (schema, citations, groundedness judged by a different model, numbers and entities in plain code, abstain rule). A failure sends the draft back once with the problems listed, then to a human.
- **route**: code, not the model, decides. A run pauses when the amount is above the 10,000 EUR automatic approval limit, the vendor is medium/high risk or unknown, a check failed or could not run, a tool failed, the model's recommendation contradicts a hard fact (blocked vendor, no budget), or the request or sources contain instruction-like text.
- **create PO**: only with `create_po: true`, only after a person approved (or confirmed an automatic approval), with an idempotency key.

Models: Gemini Flash first, then Groq `gpt-oss-120b`, then OpenRouter free models, then local Ollama if `OLLAMA_BASE_URL` is set. Transient errors are retried with backoff, invalid JSON is re-asked once with the validation error, then the next provider is tried. The groundedness judge prefers a different provider from the one that drafted.

```bash
curl -X POST localhost:8000/requests -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"text": "We need 40 laptops from Altora Systems for about 30,000 EUR, delivered by March", "cost_center": "CC-1001"}'
```

The response is the finished result, or `202` with `status: pending_approval` and a `pending` object describing what the run waits for. `GET /requests/{run_id}` polls; `?wait=false` returns at once and runs in the background. Runs left half-done by a crash or restart are resumed from their last checkpoint at start-up; unrecoverable failures are stored in `dead_letters` and returned as a clean error object.

## Human review

A run that pauses waits for a person. There are three kinds of question:

| Kind | When | Actions |
| --- | --- | --- |
| `review` | The route step flagged the draft (over the limit, risky vendor, failed check, ...) | approve, edit, reject |
| `confirm_purchase_order` | `create_po` was asked for and no person has approved yet | approve, reject |
| `clarification` | A required field is missing | answer, reject |

Reviewers are configured as `REVIEWER_KEYS=alex:key1,sam:key2`. The name, never the request body, is what the audit log and the purchase order record, and nobody can approve a request they submitted.

- **Page**: `/review` lists waiting runs. The detail page shows the request, the draft with its citations, every check and the groundedness score, the sources and tool results side by side, and the audit trail. Actions post with HTMX. The key is kept in an HttpOnly, `SameSite=Strict` cookie (`Secure` in production), and cross-site posts are refused.
- **API**: `GET /approvals`, `GET /approvals/{run_id}` (with the audit trail) and `POST /approvals/{run_id}` with `{"action": "approve" | "edit" | "reject" | "answer", "comment", "decision", "fields"}`, authenticated with `X-Reviewer-Key`. A reject needs a comment. A second decision on the same run gets `409`.
- **Audit log**: the `audit_log` table records every pause, automatic finish and reviewer action, with the actor, the comment, which decision fields an edit changed, and before/after snapshots.
- **Notifications**: set `REVIEW_WEBHOOK_URL` to a Discord or Slack incoming webhook to be pinged with a link whenever a run starts waiting. A failing webhook never blocks the run.

```bash
curl localhost:8000/approvals -H "X-Reviewer-Key: $REVIEWER_KEY"
curl -X POST localhost:8000/approvals/$RUN_ID -H "X-Reviewer-Key: $REVIEWER_KEY" \
  -H "Content-Type: application/json" -d '{"action": "reject", "comment": "Split into two orders"}'
```

## Knowledge base

Synthetic procurement documents for a fictional company live in [data/kb/](data/kb/): the policy, approval matrix, budget rules, hardware and SaaS standards, and vendor notes. Ingestion splits them by `##` section into chunks of at most ~500 tokens with stable ids such as `approval-matrix#automatic-approval-limit`, embeds them locally with fastembed (`BAAI/bge-small-en-v1.5`, 384 dims), and upserts them into pgvector. Only changed sections are re-embedded, and chunks of deleted sections are pruned.

```bash
uv run python -m app.cli ingest                       # migrate, then index data/kb
uv run python -m app.cli search "who approves 30,000 EUR?"
```

Or over HTTP with the admin key: `POST /admin/ingest` and `GET /admin/search?q=...` (header `X-Admin-Key`).

Retrieval is hybrid: pgvector cosine similarity plus Postgres full-text search, fused with Reciprocal Rank Fusion. Every hit carries its cosine similarity for the abstain rule (below `ABSTAIN_SIMILARITY`, default 0.55, the agent will say it lacks information).

## Tools

Typed functions the agent calls through one runner ([app/tools/](app/tools/)). Each has a Pydantic input and output schema.

| Tool | What it does | Side effect |
| --- | --- | --- |
| `convert_currency` | ECB reference rate from the free [Frankfurter](https://frankfurter.dev) API, cached for an hour. `FX_MODE=fixture` uses fixed rates for tests and evals | No |
| `get_budget` | Annual budget, spent, committed and remaining for a cost center (mock budget service) | No |
| `check_vendor_risk` | Approval status, risk rating, watch list and framework agreement (mock vendor service). Unknown names are reported as needing onboarding, never guessed | No |
| `create_purchase_order` | Writes a PO with an idempotency key, so a retried or resumed run never creates two | **Yes: needs a human approval** |

The runner never raises: every call returns a `ToolOutcome` with `ok`, `output` or `error`, so the agent can be told a tool failed. It enforces a 10 s timeout per call, 2 retries with jittered backoff for read-only tools (side-effect tools are never retried), and a circuit breaker that opens after 5 consecutive failures and half-opens after 30 s. Approval-gated tools are refused without an approval, in the runner and again inside the tool.

The mock services are also available over HTTP (header `X-API-Key`): `GET /internal/budgets/{cost_center}`, `GET /internal/vendors/risk?name=`, `GET /internal/fx?amount=&from=&to=`.

## Checks

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest -m "not integration"   # unit tests, no database
uv run pytest -m integration         # needs TEST_DATABASE_URL (never production)
uv run python -m evals.retrieval     # Recall@5 and MRR against evals/retrieval.jsonl
uv run pre-commit install    # optional: run the checks on every commit
```

CI runs the same checks on every pull request. Integration tests and the retrieval eval run against a throwaway pgvector container, so CI never touches Neon; the build fails if Recall@5 drops below 0.85 or MRR below 0.8 ([evals/thresholds.json](evals/thresholds.json)). Then it builds the Docker image and smoke-tests `/healthz`.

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
  api/        # FastAPI routes: requests, approvals, health, admin, internal tools
  db/         # connection pool, Alembic migrations
  rag/        # chunking, embeddings, ingestion, hybrid retrieval
  tools/      # tool specs, runner (timeouts, retries, circuit breaker)
  graph/      # LangGraph state, nodes, prompts, run service
  llm/        # model clients and the fallback chain
  checks/     # citation, numbers/entities and prompt-injection checks
  web/        # Jinja pages (home, reviewer queue), HTMX, static assets
  notify.py   # Discord/Slack ping when a run waits for a reviewer
  log.py      # JSON logs with a per-request id
  settings.py # pydantic-settings config
  main.py     # app factory, request-id middleware, error envelope
data/kb/      # synthetic knowledge base
data/mock/    # mock budget, vendor and FX data behind the tools
evals/        # eval sets, runners, thresholds
tests/        # unit tests; tests/integration needs a database
docs/implementation-plan.md
```
