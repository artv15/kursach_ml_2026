FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app

COPY pyproject.toml params.yaml ./
COPY src/ ./src/

RUN uv sync --no-dev

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "yc_rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
