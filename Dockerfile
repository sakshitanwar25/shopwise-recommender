FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    SHOPWISE_HOST=0.0.0.0 \
    SHOPWISE_PORT=8000 \
    SHOPWISE_LOG_LEVEL=INFO \
    SHOPWISE_LOAD_MODELS_ON_STARTUP=true

WORKDIR /app

# Install uv matching the version that produced uv.lock (revision = 3)
COPY --from=ghcr.io/astral-sh/uv:0.12.10 /uv /uvx /bin/

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# Non-root execution user with read access to mounted /app/data artifacts
RUN useradd --create-home --shell /bin/bash shopwise \
    && chown -R shopwise:shopwise /app
USER shopwise

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# Single worker avoids duplicating ~400 MB of embeddings and ALS factors across processes
CMD [".venv/bin/uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
