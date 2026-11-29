"""Typed configuration loaders for params.yaml and .env settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DataParams(BaseModel):
    """Parameters for the fetch_docs stage."""

    repo_url: str = "https://github.com/yandex-cloud/docs.git"
    ref: str = "master"
    locale: str = "ru"
    services: list[str] = Field(default_factory=list)
    raw_dir: str = "data/raw/yc_docs"
    manifest_path: str = "reports/fetch_manifest.json"


class PreprocessParams(BaseModel):
    """Parameters for the preprocess stage."""

    chunk_strategy: Literal["fixed", "markdown_headers"] = "markdown_headers"
    chunk_size: int = 900
    chunk_overlap: int = 150
    min_doc_chars: int = 100
    min_chunk_chars: int = 80
    output_path: str = "data/processed/chunks.jsonl"
    stats_path: str = "reports/corpus_stats.json"


class RetrievalParams(BaseModel):
    """Parameters for index building and retrieval."""

    type: Literal["bm25", "dense", "hybrid"] = "bm25"
    top_k: int = 5
    bm25_lemmatize: bool = True
    dense_model: str = "intfloat/multilingual-e5-base"
    rrf_k: int = 60
    bm25_weight: float = 0.5
    dense_weight: float = 0.5
    index_dir: str = "artifacts/index"
    stats_path: str = "reports/index_stats.json"


class EvaluateParams(BaseModel):
    """Parameters for the evaluate stage."""

    mode: Literal["retrieval_only", "plain_llm", "rag"] = "rag"
    eval_path: str = "data/eval/sample_qa.jsonl"
    metrics_path: str = "reports/metrics.json"
    predictions_path: str = "reports/predictions.jsonl"
    temperature: float = 0.0
    max_tokens: int = 512


class PipelineParams(BaseModel):
    """Root configuration loaded from params.yaml."""

    data: DataParams
    preprocess: PreprocessParams
    retrieval: RetrievalParams
    evaluate: EvaluateParams


class LLMSettings(BaseSettings):
    """Runtime settings for OpenAI-compatible LLM endpoint and serving."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "EMPTY"
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    rag_index_dir: str = "artifacts/index"


def load_params(path: str | Path = "params.yaml") -> PipelineParams:
    """Load and validate DVC pipeline parameters from YAML."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return PipelineParams.model_validate(raw)
