# syntax=docker/dockerfile:1.7
# Two stages: build the virtual environment with uv, then copy only that environment into a slim,
# non-root runtime image. Documents, the search index, feedback, the agent's memory and audit trail,
# and the local models live in /data and /models so they can be mounted as volumes.
ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project --no-editable
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-editable

FROM python:${PYTHON_VERSION}-slim AS runtime
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/models \
    DOCS_DIR=/data/docs \
    INDEX_DIR=/data/index \
    FEEDBACK_FILE=/data/feedback/feedback.jsonl \
    CHECKPOINT_PATH=/data/agent/checkpoints.sqlite \
    AUDIT_DB_PATH=/data/agent/audit.sqlite
RUN useradd --create-home --uid 10001 app \
 && mkdir -p /models /data/docs /data/index /data/feedback /data/agent \
 && chown -R app:app /models /data
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
# The sample knowledge base is the default; mount your own folder over /data/docs.
COPY --chown=app:app data/docs /data/docs
COPY docker/entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh
USER app
EXPOSE 8000
# The first start downloads the local models and builds the index, so allow a generous start period.
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"
ENTRYPOINT ["/entrypoint.sh"]
CMD ["rag", "serve", "--host", "0.0.0.0", "--port", "8000"]
