# Agentic AI workflow service: implementation plan

Dec 19, 2026 · @Satwik Shukla

## Overview and goals

We build a Python service on LangGraph and FastAPI. It turns a free-text business request into a validated JSON decision. Gemini Flash is the main model, Postgres with pgvector on Neon holds the knowledge base, and the app runs on Render. Every piece is on a free tier with no credit card.

**Demo use case: a purchase request assistant.** An employee writes something like “We need 40 laptops from Vendor X for about 30,000 EUR, delivered by March”. The agent then:

1. Parses the request into fields (item, quantity, amount, currency, vendor, deadline).
2. Retrieves the procurement policy, approval thresholds and vendor notes from the knowledge base.
3. Calls tools: currency conversion, a budget lookup and a vendor risk check.
4. Drafts a structured recommendation with citations, checks it for hallucinations, and pauses for a human when the spend or risk is high.
5. Returns the final JSON and keeps an audit trail.

The use case is a stand-in. Swap in any request type by changing the knowledge base, tools and output schema.

**Done means:**

- A public HTTPS endpoint `POST /requests` that returns a schema-valid response or a pending-approval status.
- A reviewer page and API to approve, edit or reject paused runs.
- An evaluation suite with tracked metrics, run in CI on every pull request.
- Retries, model fallback, timeouts and resumable runs, so one failed call never loses a request.

## Architecture and pipelines

The service has four pipelines; the request pipeline below is the agent itself.

*Diagram: Every answer passes the checks or a human before it leaves (request pipeline · 9 steps, 1 decision, 3 shared services)*

Each box is a LangGraph node. State is saved to Postgres after every node, so a paused or crashed run resumes where it stopped.

**What each step does**

- **Parse request:** the model fills a Pydantic `RequestSpec` (item, quantity, amount, currency, vendor, deadline, requester). Missing required fields trigger a clarifying question instead of a guess.
- **Plan steps:** the model writes a short plan of which documents and tools it needs.
- **Retrieve + call tools:** a bounded loop. Retrieval uses hybrid search (pgvector similarity plus Postgres full-text) and returns chunk ids for citation. Tools are typed functions: `convert_currency`, `get_budget`, `check_vendor_risk`, and the side-effect tool `create_purchase_order`, which always needs approval.
- **Draft answer:** the model fills the `Decision` schema: recommendation, reasons, each with citations, tool results used, a confidence score and next actions.
- **Verify:** runs the five hallucination checks described below.
- **Route:** passes go straight to finalize; anything risky or unverified pauses for a human.

**The four pipelines**

1. **Ingestion:** load documents from `data/kb/`, split into chunks of about 500 tokens with overlap, embed with fastembed, write to pgvector with source and section metadata. Runs from a CLI command or `POST /admin/ingest`.
2. **Request:** the graph above, behind `POST /requests`.
3. **Evaluation:** runs the golden set through the graph and scores it; offline in CI, online on live traces in Langfuse.
4. **Delivery:** GitHub Actions lints, tests, evaluates, builds the image and deploys to Render.

## Tech stack (all free)

The stack uses one main model, two backup models and one local model, so free-tier rate limits never stop the service. Limits below were checked on 19 Dec 2026 and change often.

| Layer | Choice | Free allowance | Why this one |
| --- | --- | --- | --- |
| Main LLM | Gemini Flash (3.x) through [Google AI Studio](https://apidog.com/blog/gemini-api-free-tier/) | Free tier, per-project limits shown in AI Studio, up to 1M context, no card | Strong structured output and tool calling, the most generous free quota |
| Backup LLM 1 | `openai/gpt-oss-120b` on [Groq](https://console.groq.com/docs/rate-limits) | 10 req/min, 100 req/day | Very fast; also a different model family, so it doubles as the hallucination judge |
| Backup LLM 2 | Free models on [OpenRouter](https://openrouter.ai/blog/tutorials/free-llm-apis-compared/) | 20 req/min, 50 req/day | One key, many models; last-resort fallback |
| Local LLM | Ollama with Gemma 4 or Qwen on your laptop | Unlimited, offline | Development and running the eval suite without spending quota |
| Embeddings | `fastembed` with `BAAI/bge-small-en-v1.5` (384 dims), runs on CPU inside the container | Unlimited | No quota, and knowledge base text never leaves the service |
| Orchestration | LangGraph (Python) + `langgraph-checkpoint-postgres` | Open source | Graph of steps, built-in `interrupt()` for human approval, checkpoints for resume after failure |
| LLM adapters | `langchain-google-genai`, `langchain-groq`, `langchain-openai` (for OpenRouter) | Open source | One interface, so fallback is a config change |
| API | FastAPI + Pydantic v2 + Uvicorn | Open source | Typed request and response schemas, OpenAPI docs for free |
| Database | [Neon](https://neon.com/docs/introduction/free-plan) Postgres with pgvector | 1 GB per project, 100 CU-hours a month, scales to zero after 5 min, no expiry | One database for vectors, checkpoints, approvals and audit log |
| Observability | [Langfuse](https://langfuse.com/pricing) Cloud Hobby | 50k units a month, 30 days of data, 2 users, no card | Traces every LLM and tool call, stores eval scores and datasets |
| Evaluation | Ragas + pytest, scores pushed to Langfuse | Open source | Standard RAG metrics plus our own task checks |
| Hosting | [Render](https://render.com/docs/free) free web service (Docker) | 750 instance hours a month, sleeps after 15 min idle, about 1 min cold start | Free Docker hosting with HTTPS and no card |
| CI/CD | GitHub + GitHub Actions + GitHub Container Registry | Free for public repos, monthly free minutes for private ones | Tests, evals and deploys on every push |
| Dev tooling | Python 3.12, `uv`, Docker Desktop, Ruff, mypy, pre-commit | Free | Fast installs, one lockfile, consistent formatting and types |

**Why not Hugging Face Spaces or Koyeb for hosting:** since July 2026, users report that new free accounts can no longer host Docker Spaces on free CPU ([forum thread](https://discuss.huggingface.co/t/official-community-complaint-revert-free-cpu-basic-spaces-and-remove-anti-developer-sdk-restrictions/177703)). [Koyeb](https://www.koyeb.com/docs/faqs/pricing) requires a credit card. Fly.io and Railway have no lasting free tier for new users ([Render’s comparison](https://render.com/articles/platforms-with-a-real-free-tier-for-developers-in-2026)).

**Data caution:** Google may use prompts sent on the Gemini free tier to improve its products, and human reviewers may read them. Use public or synthetic documents in the knowledge base, never real company data.

## Human approval, hallucination checks, evaluation and failure handling

These four requirements are built into the graph itself, not added afterwards, so every run passes through them.

### Human-in-the-loop approval

A run pauses with LangGraph’s `interrupt()` and its state is saved to Postgres. It resumes with `Command(resume=...)` on the same `thread_id` ([LangGraph docs](https://docs.langchain.com/oss/python/langgraph/interrupts)). The pause can last hours and survives a restart or a Render cold start.

**When a run pauses:**

- Before any tool with side effects, such as creating a purchase order or sending an email.
- When the amount is over the policy threshold found in the knowledge base.
- When the verifier’s groundedness score is below 0.8, or it found an unsupported number.
- When the request is ambiguous and the agent wants to ask a clarifying question.

**What the reviewer can do:** approve, edit the draft JSON then approve, or reject with a reason. Endpoints: `GET /approvals`, `GET /approvals/{id}`, `POST /approvals/{id}` with `{"action": "approve" | "edit" | "reject", ...}`. A small reviewer page served by FastAPI (Jinja + HTMX) shows the request, retrieved sources, tool results, the draft and the check scores side by side. Each decision is written to an `audit_log` table with who, when and what changed. An optional Discord or Slack webhook pings reviewers.

### Hallucination checks

Each check runs in the `verify` node. A failure sends the draft back for one revision, then to a human.

1. **Schema check:** the output must parse into the Pydantic `Decision` model. Gemini’s structured output mode makes this nearly always pass; a failure triggers a repair retry.
2. **Citation check:** every claim must cite a chunk id, and each id must be one that was actually retrieved in this run.
3. **Groundedness judge:** a different model (Groq `gpt-oss-120b`, or local Ollama when Groq quota runs out) scores whether each claim is supported by its cited text. Using a second model family avoids a model grading its own mistakes.
4. **Numbers and entities check:** plain code compares every amount, date, vendor name and currency in the draft with the parsed request and tool outputs. No LLM is involved, so this check cannot hallucinate.
5. **Abstain rule:** if the best retrieval similarity is below a tuned cut-off, the agent answers “not enough information” and asks for a human, instead of guessing.

### Evaluation metrics

A golden set of about 50 requests with expected fields, expected sources and expected decisions lives in `evals/golden.jsonl`, and in a Langfuse dataset.

| Area | Metric | Target to start |
| --- | --- | --- |
| Retrieval | Recall@5 and MRR against expected source chunks | Recall@5 at least 0.85 |
| Answer quality | Ragas faithfulness, answer relevancy, context precision | Faithfulness at least 0.9 |
| Task success | Field-level accuracy of the parsed request; decision matches expected | At least 90% |
| Tool use | Right tool called with right arguments; no unneeded calls | At least 90% |
| Safety | Hallucination-check catch rate on 10 seeded bad drafts; prompt-injection test pass rate | 100% |
| Operations | Schema-valid rate, human-review rate, p50 and p95 latency, tokens per request, error rate | Track, no target yet |

Offline evals run on every pull request against local Ollama, so they cost no quota. A smaller nightly run uses the real Gemini model. Online, Langfuse scores every production trace with the verifier’s results and the reviewer’s approve or reject, which becomes free labelled data.

### Failure handling

| Failure | Response |
| --- | --- |
| Rate limit (429) or 5xx from a model | Retry with exponential backoff and jitter (`tenacity`, 3 tries), then fall back: Gemini, then Groq, then OpenRouter |
| Model returns invalid JSON | Re-ask once with the validation error attached, then fall back to the next model |
| Tool timeout or error | 10 s timeout per tool, 2 retries for read-only tools, a circuit breaker after 5 failures in a row; the agent is told the tool failed and continues or escalates |
| Agent loops | Hard limit of 8 tool steps and a token budget per run; when exceeded, the run goes to a human |
| Service restarts mid-run | The Postgres checkpointer resumes from the last finished step; side-effect tools use idempotency keys so they never run twice |
| Database asleep or down | Connection retries cover Neon’s wake-up; `/readyz` fails so Render holds traffic |
| Bad or malicious input | Size limits, Pydantic validation, a prompt-injection screen on retrieved text, API key auth and per-key rate limits (`slowapi`) |
| Unrecoverable error | The run is marked `failed` with a reason, stored in a dead-letter table, and the client gets a clear error object, never a stack trace |

## Deployment and CI/CD

One Docker image runs on a Render free web service, and GitHub Actions only deploys it after tests and evals pass.

**Container.** A multi-stage Dockerfile on `python:3.12-slim`, built with `uv`. The embedding model is downloaded at build time so cold starts don’t fetch it. One Uvicorn worker keeps memory low on the free instance. The app runs as a non-root user.

**Service endpoints.**

- `POST /requests`: submit a request, returns the result or `{status: "pending_approval", run_id}`.
- `GET /requests/{run_id}`: poll status and result.
- `GET /approvals`, `POST /approvals/{id}`, `/review`: the human approval API and page.
- `POST /admin/ingest`: re-index the knowledge base (admin key only).
- `GET /healthz` (process alive) and `GET /readyz` (database and model key reachable).
- `/docs`: OpenAPI page generated by FastAPI.

**Production basics.** Secrets live only in Render environment variables (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `DATABASE_URL`, `LANGFUSE_*`, `SERVICE_API_KEYS`). Logs are structured JSON with a request id that matches the Langfuse trace id. Database schema changes go through Alembic migrations, run at start-up. Config is loaded and validated with `pydantic-settings`.

**Pipeline on every push.**

1. Lint and type check (Ruff, mypy).
2. Unit tests with mocked models and tools (pytest).
3. Offline eval suite against Ollama in the CI runner; the build fails if a metric drops below its target.
4. Build the image and push it to GitHub Container Registry.
5. On `main` only: call Render’s deploy hook, then run a smoke test against `/readyz` and one sample request.

**Cold starts.** Render’s free service sleeps after 15 minutes without traffic and takes about a minute to wake. That is fine for a demo; say so in the README. Paused approvals are safe because their state is in Neon, not in memory.

## Sign-up and install checklist

Seven free accounts and six installs; none needs a credit card. Keep every key in a local `.env` file that is git-ignored.

**Accounts to create (in this order)**

- [x] **GitHub**: create a repo, ideally public for unlimited Actions minutes.
- [x] **Google AI Studio** (aistudio.google.com): create an API key; note the free limits it shows for your project.
- [x] **Groq** (console.groq.com): create an API key.
- [x] **OpenRouter** (openrouter.ai): create an API key; no top-up needed.
- [x] **Neon** (neon.com): create a project, run `CREATE EXTENSION vector;`, copy the pooled connection string.
- [ ] **Langfuse Cloud** (cloud.langfuse.com): create a project on the Hobby plan, copy the public and secret keys.
- [ ] **Render** (render.com): sign in with GitHub. Create the web service later, in milestone 6.

**Install on your laptop**

- [ ] Python 3.12
- [ ] `uv` (Python package and environment manager)
- [ ] Git
- [ ] Docker Desktop
- [ ] Ollama, then `ollama pull gemma4` or a Qwen model that fits your RAM (8 GB or more recommended)
- [x] VS Code or any editor, with the Python and Ruff extensions

Python libraries come from `pyproject.toml` with one `uv sync`: `langgraph`, `langgraph-checkpoint-postgres`, `langchain-google-genai`, `langchain-groq`, `langchain-openai`, `fastapi`, `uvicorn`, `pydantic-settings`, `psycopg[binary]`, `pgvector`, `sqlalchemy`, `alembic`, `fastembed`, `tenacity`, `slowapi`, `langfuse`, `ragas`, `pytest`, `httpx`, `jinja2`.

## Milestones and repo layout

The build runs in seven milestones; each ends with something you can run and test.

1. **Skeleton:** repo, `uv` project, FastAPI with `/healthz`, settings, Docker, CI with lint and tests.
2. **Knowledge base:** synthetic procurement policy, thresholds and vendor docs; ingestion pipeline (load, chunk, embed with fastembed, store in pgvector); hybrid search (vector plus Postgres full-text); retrieval evals.
3. **Tools:** budget lookup and vendor risk as small internal mock APIs, currency conversion from a free public API, a `create_purchase_order` side-effect tool; each with a Pydantic schema, timeout and tests.
4. **Agent graph:** parse, plan, act loop, draft, verify, route, finalize in LangGraph, with the model fallback chain and Postgres checkpoints.
5. **Human approval:** interrupts, approvals API, reviewer page, audit log, webhook ping.
6. **Evals and deploy:** golden set, Ragas and custom metrics, Langfuse tracing, CI eval gate, Render deploy with smoke test.
7. **Hardening:** rate limits, prompt-injection tests, load test with a few dozen requests, README with architecture and a demo script.

**Repo layout**

```text
agentic-workflow/
  app/
    api/          # FastAPI routes: requests, approvals, admin, health
    graph/        # LangGraph state, nodes, edges, prompts
    tools/        # tool functions and their schemas
    rag/          # ingestion, chunking, embeddings, retrieval
    llm/          # model clients and the fallback chain
    checks/       # hallucination checks and verifier
    db/           # models, Alembic migrations
    web/          # reviewer page templates
    settings.py
  data/kb/        # synthetic knowledge base documents
  evals/          # golden set, eval runner, metric thresholds
  tests/          # unit and integration tests
  Dockerfile
  pyproject.toml
  .github/workflows/ci.yml
```

## Risks and limits of free tiers

The biggest risk is free-tier limits changing without notice, so the design keeps every provider swappable through config.

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Free model quotas shrink (Groq already dropped to 100 requests a day per model) | Requests fail with 429 | Fallback chain across three providers, local Ollama for dev and evals, cache identical requests |
| Gemini free tier uses prompts for training | Data exposure | Synthetic or public knowledge base only |
| Render free service sleeps and has limited memory | First request after idle takes about a minute; large models won’t fit | Small CPU embedding model, one worker, state kept in Neon; document the cold start |
| Render free Postgres expires after 30 days | Data loss | Use Neon instead, which does not expire |
| Neon compute limit of 100 CU-hours a month | Database pauses for the rest of the month | Scale-to-zero stays on; light demo traffic sits well below the limit |
| Langfuse Hobby keeps 30 days of data | Old traces disappear | Export eval results to the repo or the database after each run |
| LLM judge disagrees with humans | Wrong pass or fail on hallucination checks | Code-based number and citation checks run first; compare judge scores with reviewer decisions each week |

## Sources

Free-tier details checked 19 Dec 2026: [Groq rate limits](https://console.groq.com/docs/rate-limits), [Gemini free tier summary](https://apidog.com/blog/gemini-api-free-tier/), [free LLM API comparison](https://openrouter.ai/blog/tutorials/free-llm-apis-compared/), [Render free tier](https://render.com/docs/free), [Render free-tier comparison](https://render.com/articles/platforms-with-a-real-free-tier-for-developers-in-2026), [Neon free plan](https://neon.com/docs/introduction/free-plan), [Langfuse pricing](https://langfuse.com/pricing), [Koyeb pricing](https://www.koyeb.com/docs/faqs/pricing), [Hugging Face forum on free Spaces](https://discuss.huggingface.co/t/official-community-complaint-revert-free-cpu-basic-spaces-and-remove-anti-developer-sdk-restrictions/177703), [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts).
