# syntax=docker/dockerfile:1

# ---- Build stage: resolve and install dependencies with uv ----
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.18 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /srv

# Dependencies first, so code changes don't invalidate this layer.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Bake the embedding model into the image so cold starts never download it.
RUN /srv/.venv/bin/python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/srv/models')"

COPY README.md ./
COPY app ./app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# ---- Runtime stage: slim image, non-root user ----
FROM python:3.12-slim AS runtime
ARG GIT_SHA=""
ENV GIT_SHA=${GIT_SHA} \
    PATH="/srv/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    ENVIRONMENT=prod \
    FASTEMBED_CACHE_DIR=/srv/models \
    HF_HUB_OFFLINE=1 \
    PRELOAD_EMBEDDINGS=true
RUN useradd --create-home --uid 10001 app
WORKDIR /srv
COPY --from=build --chown=app:app /srv/.venv /srv/.venv
COPY --from=build --chown=app:app /srv/models /srv/models
COPY --chown=app:app app ./app
COPY --chown=app:app data ./data
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz', timeout=4)"
# One worker keeps memory low on Render's free instance. Render sets $PORT.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
