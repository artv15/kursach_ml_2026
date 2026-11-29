# Yandex Cloud Docs RAG Coursework (NLP + MLOps)

Reproducible Russian RAG pipeline comparing **Plain LLM** vs **RAG** on official Yandex Cloud Markdown documentation (`yandex-cloud/docs`).

## Pipeline Architecture (DVC DAG)

```text
params.yaml
   │
   ▼
fetch_docs   ──► sparse-clone ru/<services> from yandex-cloud/docs -> data/raw/yc_docs
   │
   ▼
preprocess   ──► strip YFM directives & chunk -> data/processed/chunks.jsonl
   │
   ▼
build_index  ──► build BM25 / Dense (FAISS) / Hybrid index -> artifacts/index
   │
   ▼
evaluate     ──► evaluate retrieval_only / plain_llm / rag -> reports/metrics.json
```

## Setup

```bash
uv sync --python 3.12 --extra dev
```

To enable dense embeddings and hybrid retrieval (`sentence-transformers` + `faiss-cpu`):

```bash
uv sync --python 3.12 --extra dev --extra dense
```

## Running the Pipeline & Experiments

```bash
# Run full pipeline (or individual stages)
uv run dvc repro fetch_docs preprocess build_index

# Run retrieval-only evaluation (no LLM required)
uv run python -m yc_rag.evaluation.evaluate --mode retrieval_only

# Run DVC experiments and compare metrics
uv run dvc exp run -S evaluate.mode=plain_llm
uv run dvc exp run -S evaluate.mode=rag -S retrieval.type=bm25 -S retrieval.top_k=5
uv run dvc exp show
```

## Connecting to Colab vLLM

1. Start an OpenAI-compatible vLLM server in Google Colab (e.g. `Qwen/Qwen2.5-7B-Instruct`) and expose it over a tunnel.
2. Copy `.env.example` to `.env` and set `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`.
3. Run `uv run dvc repro evaluate` or `uv run dvc exp run`.

## Docker Serving

```bash
cp .env.example .env
docker compose up --build
```

Endpoints: `GET /health`, `POST /retrieve`, `POST /ask`.
