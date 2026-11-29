FROM python:3.12.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /bin/uv

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra dense --no-install-project

COPY src/ ./src/
COPY params.yaml ./
RUN uv sync --frozen --no-dev --extra dense

RUN useradd --create-home --uid 1000 --shell /bin/bash appuser \
    && mkdir -p /app/artifacts/index /app/data /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app/artifacts /app/data /home/appuser/.cache/huggingface

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD [".venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD [".venv/bin/uvicorn", "yc_rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
