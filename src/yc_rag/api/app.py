"""FastAPI inference service exposing /health, /predict, /retrieve, and /docs."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException
from openai import OpenAIError
from pydantic import BaseModel, Field, field_validator

from yc_rag.config import LLMSettings, PipelineParams, load_params
from yc_rag.llm.client import LLMClient, build_plain_messages, build_rag_messages
from yc_rag.retrieval.index import load_index_meta, load_retriever

RetrieverType = Literal["bm25", "dense", "hybrid"]


def _detect_available_retrievers(index_dir: str | Path) -> list[str]:
    """Detect which retriever indexes exist on disk under index_dir."""
    root = Path(index_dir)
    has_bm25 = (root / "bm25.pkl").exists() and (root / "chunks.json").exists()
    has_dense = (root / "dense.faiss").exists() and (root / "dense_meta.json").exists()
    available: list[str] = []
    if has_bm25:
        available.append("bm25")
    if has_dense:
        available.append("dense")
    if has_bm25 and has_dense:
        available.append("hybrid")
    return available


class HealthResponse(BaseModel):
    """Service readiness and active artifact/model metadata."""

    status: str
    ready: bool
    index_loaded: bool
    model_version: str
    artifact_id: str | None = None
    retriever_type: str
    vector_backend: str = "faiss"
    available_retrievers: list[str] = Field(default_factory=list)
    llm_model: str


class PredictRequest(BaseModel):
    """Input payload for POST /predict."""

    question: str = Field(..., min_length=3, max_length=2000, description="Вопрос на русском языке")
    use_rag: bool = Field(default=True, description="Использовать RAG-контекст из индекса")
    top_k: int = Field(default=5, ge=1, le=20, description="Количество фрагментов документации")
    retriever_type: RetrieverType | None = Field(
        default=None,
        description="Необязательное переопределение ретривера (bm25 | dense | hybrid)",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "Какие классы хранения объектов поддерживаются в Yandex Object Storage?",
                    "use_rag": True,
                    "top_k": 5,
                    "retriever_type": "bm25",
                }
            ]
        }
    }

    @field_validator("question")
    @classmethod
    def _reject_blank_question(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 3:
            raise ValueError("question must contain at least 3 non-whitespace characters")
        return stripped


class SourceItem(BaseModel):
    """Retrieved documentation reference returned alongside an answer."""

    doc_id: str
    section: str = ""
    score: float = 0.0
    text: str = ""


class PredictResponse(BaseModel):
    """Output payload returned by POST /predict."""

    question: str
    answer: str
    use_rag: bool
    model_version: str
    artifact_id: str | None = None
    retriever_type: str
    llm_model: str
    sources: list[SourceItem] = Field(default_factory=list)


class RetrieveRequest(BaseModel):
    """Input payload for POST /retrieve."""

    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    retriever_type: RetrieverType | None = None

    @field_validator("query")
    @classmethod
    def _reject_blank_query(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 2:
            raise ValueError("query must contain at least 2 non-whitespace characters")
        return stripped


def get_params() -> PipelineParams:
    """Return validated pipeline parameters."""
    return load_params()


def get_settings() -> LLMSettings:
    """Return runtime environment settings."""
    return LLMSettings()


@lru_cache(maxsize=4)
def _cached_retriever(
    index_dir: str,
    retriever_type: str,
    rrf_k: int,
    bm25_w: float,
    dense_w: float,
    qdrant_url: str = "",
    qdrant_collection: str = "yc_docs_chunks",
):
    params = load_params()
    inf = params.inference.model_copy(
        update={
            "retriever_type": retriever_type,
            "rrf_k": rrf_k,
            "bm25_weight": bm25_w,
            "dense_weight": dense_w,
        }
    )
    return load_retriever(
        inf,
        index_dir=index_dir,
        qdrant_url=qdrant_url,
        qdrant_collection=qdrant_collection,
    )


def _load_retriever_or_503(
    params: PipelineParams,
    settings: LLMSettings,
    retriever_type: str | None = None,
):
    inf = params.inference
    target_type = retriever_type or inf.retriever_type
    try:
        return _cached_retriever(
            settings.rag_index_dir,
            target_type,
            inf.rrf_k,
            inf.bm25_weight,
            inf.dense_weight,
            settings.qdrant_url,
            settings.qdrant_collection,
        )
    except (FileNotFoundError, ImportError, RuntimeError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Retriever '{target_type}' not available: {exc}",
        ) from exc


def get_retriever(
    params: Annotated[PipelineParams, Depends(get_params)],
    settings: Annotated[LLMSettings, Depends(get_settings)],
):
    """Resolve default retriever dependency using inference config."""
    return _load_retriever_or_503(params=params, settings=settings)


def get_llm_client(
    params: Annotated[PipelineParams, Depends(get_params)],
    settings: Annotated[LLMSettings, Depends(get_settings)],
) -> LLMClient:
    """Resolve OpenAI-compatible LLM client dependency."""
    return LLMClient(
        settings=settings,
        timeout=params.inference.request_timeout_s,
        validate_on_init=False,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Optionally validate LLM configuration on startup."""
    settings = LLMSettings()
    if settings.rag_require_llm:
        settings.validate_llm_ready()
    yield


app = FastAPI(
    title="Yandex Cloud RAG Inference Service",
    description="Stateless FastAPI inference service for Yandex Cloud Russian QA (RAG & Plain LLM).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(
    params: Annotated[PipelineParams, Depends(get_params)],
    settings: Annotated[LLMSettings, Depends(get_settings)],
) -> HealthResponse:
    """Report service, index, and model readiness."""
    meta = load_index_meta(settings.rag_index_dir)
    available = _detect_available_retrievers(settings.rag_index_dir)
    try:
        _cached_retriever(
            settings.rag_index_dir,
            params.inference.retriever_type,
            params.inference.rrf_k,
            params.inference.bm25_weight,
            params.inference.dense_weight,
            settings.qdrant_url,
            settings.qdrant_collection,
        )
        index_loaded = True
    except (FileNotFoundError, ImportError, RuntimeError):
        index_loaded = False

    vector_backend = "qdrant" if settings.qdrant_url.strip() else "faiss"
    return HealthResponse(
        status="ok",
        ready=index_loaded,
        index_loaded=index_loaded,
        model_version=params.inference.model_version,
        artifact_id=meta.get("artifact_id"),
        retriever_type=params.inference.retriever_type,
        vector_backend=vector_backend,
        available_retrievers=available,
        llm_model=settings.llm_model or "unconfigured",
    )


@app.post("/retrieve")
def retrieve(
    req: RetrieveRequest,
    params: Annotated[PipelineParams, Depends(get_params)],
    settings: Annotated[LLMSettings, Depends(get_settings)],
) -> dict:
    """Retrieve top-k documentation chunks for a query."""
    retriever = _load_retriever_or_503(
        params=params,
        settings=settings,
        retriever_type=req.retriever_type,
    )
    hits = retriever.search(req.query, top_k=req.top_k)
    return {
        "query": req.query,
        "retriever_type": req.retriever_type or params.inference.retriever_type,
        "results": hits,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(
    req: PredictRequest,
    params: Annotated[PipelineParams, Depends(get_params)],
    settings: Annotated[LLMSettings, Depends(get_settings)],
    llm: Annotated[LLMClient, Depends(get_llm_client)],
) -> PredictResponse:
    """Run RAG or Plain LLM inference and return answer with model version and sources."""
    inf = params.inference
    active_retriever = req.retriever_type or inf.retriever_type
    meta = load_index_meta(settings.rag_index_dir)
    hits: list[dict] = []

    if req.use_rag:
        retriever = _load_retriever_or_503(
            params=params,
            settings=settings,
            retriever_type=req.retriever_type,
        )
        hits = retriever.search(req.question, top_k=req.top_k)
        messages = build_rag_messages(req.question, hits)
    else:
        messages = build_plain_messages(req.question)

    try:
        answer = llm.generate(
            messages,
            temperature=inf.temperature,
            max_tokens=inf.max_tokens,
            enable_thinking=inf.enable_thinking,
        )
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (OpenAIError, httpx.HTTPError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream LLM inference error ({type(exc).__name__})",
        ) from exc

    return PredictResponse(
        question=req.question,
        answer=answer,
        use_rag=req.use_rag,
        model_version=inf.model_version,
        artifact_id=meta.get("artifact_id"),
        retriever_type=active_retriever,
        llm_model=settings.llm_model or "mock",
        sources=[
            SourceItem(
                doc_id=h["doc_id"],
                section=h.get("section", ""),
                score=float(h.get("score", 0.0)),
                text=h.get("text", ""),
            )
            for h in hits
        ],
    )
