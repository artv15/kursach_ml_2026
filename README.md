# Yandex Cloud Docs RAG (NLP Variant 20 + MLOps)

Reproducible Russian Retrieval-Augmented Generation (RAG) system comparing **Plain LLM** vs **RAG** (`BM25`, `Dense`, `Hybrid RRF`) over official Yandex Cloud Markdown documentation (`yandex-cloud/docs`).

## 1. Purpose

- **NLP Coursework (Variant 20):** Experimentally measure how RAG affects answer quality and grounding compared to a Plain LLM on domain-specific Russian documentation.
- **MLOps Coursework:** Provide an end-to-end reproducible ML lifecycle — pinned Git/uv environment, DVC data/preprocessing versioning and experiment tracking, split `train`/`inference` config, automated tests, FastAPI `/health` + `/predict` + `/docs` serving, non-root Docker packaging, vLLM inference provider config, and CI.

## 2. Architecture

### ML & Inference Pipeline

```mermaid
flowchart LR
    P["params.yaml (train / inference)"] --> F["fetch_docs (sparse git clone)"]
    F --> R["data/raw/yc_docs (.md)"]
    R --> PR["preprocess (YFM clean + chunk)"]
    S0["data/eval/sample_qa.jsonl"] --> SP["split_eval (stratified val/test)"]
    PR --> C["data/processed/chunks.jsonl"]
    C --> BI["build_index (BM25 / Dense / Hybrid)"]
    BI --> A["artifacts/index + index_meta.json"]
    A --> EV["evaluate (Plain LLM vs RAG)"]
    SP --> EV
    EV --> M["reports/metrics.json"]
    A --> API["FastAPI (:8000 /health, /predict, /retrieve, /docs)"]
    VLLM["vLLM OpenAI Runtime (:8001 /v1)"] <--> API
    API <--> UI["Streamlit Playground (:8501)"]
```

### Continuous Integration (`.github/workflows/ci.yml`)

```mermaid
flowchart LR
    T["PR to main / Push main / Tag v*"] --> L["lint-and-test: ruff check + ruff format + pytest --cov>=70%"]
    L --> U["Upload junit.xml + coverage.xml"]
    L --> D["docker-build-smoke: build yc-rag:<sha>"]
    D --> H["Run container -> GET /health + GET /docs"]
    H --> C["Cleanup container (always)"]
```

## 3. Environment Requirements & Setup

- **Python:** `3.12` (pinned in `.python-version` and `pyproject.toml`)
- **Package manager:** `uv` (`0.12+`)
- **Docker:** Docker Engine / Docker Desktop (for container build and vLLM runtime)

Restore the exact locked environment:

```bash
uv sync --frozen --python 3.12 --extra dev
```

Optional dense embeddings & FAISS (`sentence-transformers`, `faiss-cpu`):

```bash
uv sync --frozen --python 3.12 --extra dev --extra dense
```

Configure runtime environment variables (never commit `.env`):

```bash
cp .env.example .env
# Edit LLM_BASE_URL, LLM_API_KEY, LLM_MODEL (e.g., Colab vLLM tunnel or local vLLM)
```

## 4. Reproducing Data, Index, and Experiments (DVC)

Pull cached data/artifacts from configured DVC remote (once remote is configured), or reproduce from pinned Git source commit:

```bash
# Option A: pull data & artifacts from DVC remote
uv run dvc pull

# Option B: reproduce full pipeline from pinned commit in params.yaml
uv run dvc repro fetch_docs split_eval preprocess build_index
```

Run retrieval-only baseline (no LLM required):

```bash
uv run python -m yc_rag.evaluation.evaluate --mode retrieval_only --split val
```

Run comparable DVC experiments (Plain LLM vs BM25 RAG vs Dense/Hybrid RAG):

```bash
uv run dvc exp run -n plain-llm -S train.evaluate.mode=plain_llm
uv run dvc exp run -n bm25-rag -S train.evaluate.mode=rag -S train.retrieval.type=bm25 -S inference.retriever_type=bm25
uv run dvc exp run -n hybrid-rag -S train.evaluate.mode=rag -S train.retrieval.type=hybrid -S inference.retriever_type=hybrid
uv run dvc exp show
```

## 5. Tests & Code Quality

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest --cov=yc_rag --cov-report=term-missing --cov-fail-under=70 -v
```

## 6. Docker & vLLM Serving

### Build and Run Inference Service

```bash
cp .env.example .env
docker build -t yc-rag:local .
docker run -d --name yc-rag -p 8000:8000 --env-file .env \
  -v "$(pwd)/artifacts:/app/artifacts:ro" yc-rag:local
```

Or with Docker Compose:

```bash
docker compose up --build
```

With local GPU vLLM inference provider (`configs/vllm.yaml`):

```bash
docker compose -f docker-compose.vllm.yml up --build
```

### API Examples (`/health`, `/predict`, `/docs`)

Swagger UI is available at `http://localhost:8000/docs`.

```bash
# Health check
curl -s http://localhost:8000/health

# Prediction (RAG)
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"question": "Какие классы хранения объектов поддерживаются в Yandex Object Storage?", "use_rag": true, "top_k": 5}'
```

### Interactive UI (Streamlit)

The Streamlit playground calls FastAPI (`GET /health`, `POST /retrieve`, `POST /predict`) over HTTP and displays `model_version`, `artifact_id`, side-by-side Plain LLM vs. RAG answers, and retrieved chunk scores/text.

Run locally in two terminals (after `uv sync --frozen --python 3.12 --extra dev --extra ui`):

```bash
# Terminal 1: FastAPI inference service
uv run uvicorn yc_rag.api.app:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit UI (http://localhost:8501)
uv run streamlit run src/yc_rag/ui/app.py
```

Or run both containers together with `docker compose up --build` (`http://localhost:8501`).

## 7. Repository Structure

```text
├── .github/workflows/ci.yml   # CI: ruff, pytest+coverage, docker build & smoke check
├── configs/vllm.yaml          # vLLM inference runtime specification
├── data/
│   └── eval/sample_qa.jsonl   # Source Russian QA evaluation benchmark (60 rows)
├── reports/                   # Tracked JSON manifests, corpus/split/index/eval metrics
├── src/yc_rag/
│   ├── api/app.py             # FastAPI /health, /predict, /retrieve, /docs
│   ├── data/                  # fetch_docs.py, split_eval.py, preprocess.py
│   ├── evaluation/            # metrics.py, evaluate.py
│   ├── llm/client.py          # OpenAI-compatible client (vLLM / Colab)
│   ├── retrieval/             # bm25.py, dense.py, hybrid.py, index.py
│   └── ui/                    # Streamlit playground (client.py, app.py)
├── tests/                     # Unit, FastAPI TestClient, & UI client tests
├── Dockerfile                 # Pinned Python 3.12.10 API image (non-root appuser)
├── Dockerfile.ui              # Pinned Python 3.12.10 Streamlit UI image
├── docker-compose.yml         # FastAPI + Streamlit stack
├── docker-compose.vllm.yml    # vLLM + FastAPI stack
├── dvc.yaml / dvc.lock        # Reproducible DVC pipeline
└── params.yaml                # Separated train & inference configuration
```

## 8. Verification & Submission Checklist

- **Release Tag:** `<v1.0.0>`
- **Commit SHA:** `<fill before final submission>`
- **DVC Remote / Experiment Tracker URL:** `<fill before final submission>`
- **Demo Video:** `<fill before final submission>`
