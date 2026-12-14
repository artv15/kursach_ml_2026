# Yandex Cloud Docs RAG

RAG-система для ответов на вопросы по русскоязычной документации Yandex Cloud. Проект сделан в рамках курсовой работы по NLP и MLOps: здесь сравниваются ответы обычной LLM и RAG с разными вариантами поиска (BM25, dense и гибридный RRF).

## Как всё устроено

Пайплайн описан в `dvc.yaml` и состоит из пяти стадий:

1. `fetch_docs` — забирает из `yandex-cloud/docs` (зафиксированный коммит в `params.yaml`) русскую документацию по 6 сервисам: `compute`, `iam`, `storage`, `vpc`, `managed-postgresql`, `managed-kubernetes`.
2. `split_eval` — стратифицированно делит `data/eval/sample_qa.jsonl` (60 вопросов, по 10 на сервис) на `val` (24) и `test` (36).
3. `preprocess` — чистит YFM-разметку, отфильтровывает шумные справочники (`tf-ref.md`, `api-ref/*`) и режет документы на чанки по заголовкам (~12 тыс. чанков).
4. `build_index` — строит индекс BM25 с лемматизацией (`pymorphy3`) и/или векторный индекс на `intfloat/multilingual-e5-small`. Артефакты кладутся в `artifacts/index/` с `artifact_id` в `index_meta.json`.
5. `evaluate` — прогоняет оценку (`retrieval_only`, `plain_llm` или `rag`) и сохраняет метрики в `reports/metrics.json`.

Для инференса есть FastAPI-сервис (`/health`, `/retrieve`, `/predict`, `/docs`) и простой интерфейс на Streamlit. По умолчанию dense-поиск работает через локальный FAISS, а если задать `QDRANT_URL` (как в `docker-compose.yml`), эмбеддинги индексируются и ищутся в Qdrant. LLM подключается по OpenAI-совместимому API (локальный vLLM или туннель из Colab).

## Результаты

Актуальные замеры из `reports/metrics.json` и DVC-экспериментов (`top_k=5`, `temperature=0.0`):

| Эксперимент | Режим | Сплит | Ретривер | Recall@5 | MRR@5 | Token F1 | ROUGE-L F1 |
|---|---|---|---|---:|---:|---:|---:|
| `plain-llm-val` | `plain_llm` | `val` (24) | — | — | — | 0.1659 | 0.1258 |
| `bm25-rag-val` | `rag` | `val` (24) | `bm25` (v1) | 0.9167 | 0.7569 | 0.3749 | 0.3196 |
| `bm25-rag-v2-val` | `rag` | `val` (24) | `bm25` (v2) | 0.9583 | 0.9042 | 0.4046 | 0.3492 |
| `v2.0.0-hybrid` | `rag` | `test` (36) | `hybrid` | 0.9722 | 0.9120 | 0.4292 | 0.4001 |

## Установка

Нужен Python 3.12 и [uv](https://docs.astral.sh/uv/).

Базовое окружение (BM25 + разработка):

```bash
uv sync --frozen --python 3.12 --extra dev
```

С dense-эмбеддингами, FAISS, Qdrant и UI:

```bash
uv sync --frozen --python 3.12 --extra dev --extra dense --extra ui
```

Настройки LLM и Qdrant читаются из `.env` (файл в git не попадает):

```bash
cp .env.example .env
# заполнить LLM_BASE_URL, LLM_API_KEY, LLM_MODEL и при необходимости QDRANT_URL
```

## Данные, индекс и эксперименты (DVC)

Можно либо подтянуть готовые данные и индекс из DVC remote, либо пересобрать всё локально:

```bash
# подтянуть из remote
uv run dvc pull

# или собрать с нуля по params.yaml
uv run dvc repro fetch_docs split_eval preprocess build_index
```

Проверка только ретривера (LLM не нужна):

```bash
uv run python -m yc_rag.evaluation.evaluate --mode retrieval_only --split val
```

Запуск и сравнение экспериментов:

```bash
uv run dvc exp run -n plain-llm -S train.evaluate.mode=plain_llm
uv run dvc exp run -n bm25-rag -S train.evaluate.mode=rag -S train.retrieval.type=bm25 -S inference.retriever_type=bm25
uv run dvc exp run -n hybrid-rag -S train.evaluate.mode=rag -S train.retrieval.type=hybrid -S inference.retriever_type=hybrid
uv run dvc exp show
```

## Запуск API и UI

### Локально

```bash
# терминал 1: FastAPI (http://127.0.0.1:8000, Swagger на /docs)
uv run uvicorn yc_rag.api.app:app --host 127.0.0.1 --port 8000

# терминал 2: Streamlit (http://localhost:8501)
uv run streamlit run src/yc_rag/ui/app.py
```

### Через Docker Compose

Поднимает Qdrant (`:6333`), FastAPI (`:8000`) и Streamlit (`:8501`):

```bash
cp .env.example .env
docker compose up --build
```

Если есть локальный GPU и хочется поднять vLLM рядом в контейнере:

```bash
docker compose -f docker-compose.vllm.yml up --build
```

### Примеры запросов

```bash
curl -s http://localhost:8000/health

curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"question": "Какие классы хранения объектов поддерживаются в Yandex Object Storage?", "use_rag": true, "top_k": 5}'
```

## Тесты и линтер

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest --cov=yc_rag --cov-report=term-missing --cov-fail-under=70 -v
```
