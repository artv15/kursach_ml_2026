"""Typed configuration loaders for params.yaml (train/inference) and .env settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DataParams(BaseModel):
    """Parameters for the fetch_docs stage."""

    repo_url: str = "https://github.com/yandex-cloud/docs.git"
    ref: str = "ea6dfb615ecbede807a18f95dfcda816a345b9f3"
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
    resolve_yfm_vars: bool = True
    include_service_header: bool = True
    exclude_patterns: list[str] = Field(default_factory=list)
    output_path: str = "data/processed/chunks.jsonl"
    stats_path: str = "reports/corpus_stats.json"


class RetrievalBuildParams(BaseModel):
    """Parameters for index building during training/indexing."""

    type: Literal["bm25", "dense", "hybrid"] = "bm25"
    bm25_lemmatize: bool = True
    dense_model: str = "intfloat/multilingual-e5-base"
    index_dir: str = "artifacts/index"
    stats_path: str = "reports/index_stats.json"


class SplitParams(BaseModel):
    """Parameters for deterministic stratified validation/test splitting."""

    source_eval_path: str = "data/eval/sample_qa.jsonl"
    val_ratio: float = Field(default=0.35, gt=0.0, lt=1.0)
    seed: int = 42
    val_path: str = "data/eval/val.jsonl"
    test_path: str = "data/eval/test.jsonl"
    stats_path: str = "reports/split_stats.json"


class EvaluateParams(BaseModel):
    """Parameters for the evaluate stage."""

    mode: Literal["retrieval_only", "plain_llm", "rag"] = "rag"
    split: Literal["val", "test"] = "val"
    max_concurrency: int = Field(default=6, ge=1, le=32)
    metrics_path: str = "reports/metrics.json"
    predictions_path: str = "reports/predictions.jsonl"


class TrainParams(BaseModel):
    """All offline data preparation, indexing, and evaluation parameters."""

    data: DataParams
    preprocess: PreprocessParams
    retrieval: RetrievalBuildParams
    split: SplitParams
    evaluate: EvaluateParams


class InferenceParams(BaseModel):
    """Runtime inference parameters shared by offline RAG evaluation and HTTP serving."""

    model_version: str = "v1.0.0-bm25"
    retriever_type: Literal["bm25", "dense", "hybrid"] = "bm25"
    top_k: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1)
    bm25_weight: float = Field(default=0.5, ge=0.0)
    dense_weight: float = Field(default=0.5, ge=0.0)
    enable_thinking: bool = True
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1, le=8192)
    request_timeout_s: float = Field(default=120.0, gt=0.0)


class PipelineParams(BaseModel):
    """Root configuration loaded from params.yaml with train and inference sections."""

    train: TrainParams
    inference: InferenceParams


class LLMSettings(BaseSettings):
    """Runtime environment settings for OpenAI-compatible LLM endpoint and serving."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_base_url: str = ""
    llm_api_key: str = "EMPTY"
    llm_model: str = ""
    rag_index_dir: str = "artifacts/index"
    rag_params_path: str = "params.yaml"
    rag_require_llm: bool = False
    qdrant_url: str = ""
    qdrant_collection: str = "yc_docs_chunks"

    def validate_llm_ready(self) -> None:
        """Fail fast with an actionable error if required LLM env variables are missing."""
        missing: list[str] = []
        if not self.llm_base_url.strip():
            missing.append("LLM_BASE_URL")
        if not self.llm_model.strip():
            missing.append("LLM_MODEL")
        if missing:
            raise ValueError(
                "Missing required LLM configuration environment variable(s): "
                f"{', '.join(missing)}. Set them in .env or environment (see .env.example)."
            )


def load_params(path: str | Path | None = None) -> PipelineParams:
    """Load and validate DVC pipeline parameters from YAML."""
    target = Path(path or os.getenv("RAG_PARAMS_PATH", "params.yaml"))
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    return PipelineParams.model_validate(raw)
