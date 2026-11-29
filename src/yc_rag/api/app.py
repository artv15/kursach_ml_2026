"""FastAPI service exposing /health, /retrieve, and /ask endpoints."""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from yc_rag.config import LLMSettings, load_params
from yc_rag.llm.client import LLMClient, build_plain_messages, build_rag_messages
from yc_rag.retrieval.index import load_retriever

app = FastAPI(title="Yandex Cloud RAG Service", version="0.1.0")


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)


class AskRequest(BaseModel):
    question: str
    use_rag: bool = True
    top_k: int = Field(default=5, ge=1, le=20)


@lru_cache(maxsize=1)
def _get_retriever():
    params = load_params()
    settings = LLMSettings()
    return load_retriever(params.retrieval, index_dir=settings.rag_index_dir)


@lru_cache(maxsize=1)
def _get_llm() -> LLMClient:
    return LLMClient(LLMSettings())


@app.get("/health")
def health() -> dict:
    """Return service status and configured retriever/model metadata."""
    params = load_params()
    settings = LLMSettings()
    return {
        "status": "ok",
        "retriever_type": params.retrieval.type,
        "llm_model": settings.llm_model,
    }


@app.post("/retrieve")
def retrieve(req: RetrieveRequest) -> dict:
    """Retrieve top-k documentation chunks for a query."""
    try:
        retriever = _get_retriever()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Index not built: {exc}") from exc
    hits = retriever.search(req.query, top_k=req.top_k)
    return {"query": req.query, "results": hits}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    """Answer a question using RAG or Plain LLM mode."""
    params = load_params()
    hits: list[dict] = []
    if req.use_rag:
        try:
            retriever = _get_retriever()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=f"Index not built: {exc}") from exc
        hits = retriever.search(req.question, top_k=req.top_k)
        messages = build_rag_messages(req.question, hits)
    else:
        messages = build_plain_messages(req.question)

    answer = _get_llm().generate(
        messages,
        temperature=params.evaluate.temperature,
        max_tokens=params.evaluate.max_tokens,
    )
    return {
        "question": req.question,
        "use_rag": req.use_rag,
        "answer": answer,
        "sources": [
            {"doc_id": h["doc_id"], "section": h.get("section", ""), "score": h.get("score", 0.0)}
            for h in hits
        ],
    }
