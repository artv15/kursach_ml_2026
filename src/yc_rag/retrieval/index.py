"""Index builder and retriever loader for the build_index DVC stage."""

from __future__ import annotations

import json
import time
from pathlib import Path

from yc_rag.config import PipelineParams, RetrievalParams, load_params
from yc_rag.retrieval.bm25 import BM25Retriever
from yc_rag.retrieval.dense import DenseRetriever
from yc_rag.retrieval.hybrid import HybridRetriever


def load_chunks(chunks_path: str | Path) -> list[dict]:
    """Read preprocessed chunks from JSONL."""
    lines = Path(chunks_path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def build_index(params: PipelineParams) -> dict:
    """Build and persist retrieval index(es) according to params.retrieval.type."""
    t0 = time.perf_counter()
    chunks = load_chunks(params.preprocess.output_path)
    r_cfg = params.retrieval
    index_dir = Path(r_cfg.index_dir)
    stats_path = Path(r_cfg.stats_path)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    built_components: list[str] = []
    if r_cfg.type in ("bm25", "hybrid"):
        bm25 = BM25Retriever.build(chunks, lemmatize=r_cfg.bm25_lemmatize)
        bm25.save(index_dir)
        built_components.append("bm25")

    if r_cfg.type in ("dense", "hybrid"):
        dense = DenseRetriever.build(chunks, model_name=r_cfg.dense_model)
        dense.save(index_dir)
        built_components.append("dense")

    elapsed = round(time.perf_counter() - t0, 3)
    stats = {
        "retriever_type": r_cfg.type,
        "built_components": built_components,
        "num_chunks": len(chunks),
        "bm25_lemmatize": r_cfg.bm25_lemmatize,
        "dense_model": r_cfg.dense_model if "dense" in built_components else None,
        "build_seconds": elapsed,
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def load_retriever(r_cfg: RetrievalParams, index_dir: str | Path | None = None):
    """Instantiate the configured retriever from disk."""
    target_dir = Path(index_dir or r_cfg.index_dir)
    if r_cfg.type == "bm25":
        return BM25Retriever.load(target_dir)
    if r_cfg.type == "dense":
        return DenseRetriever.load(target_dir)
    bm25 = BM25Retriever.load(target_dir)
    dense = DenseRetriever.load(target_dir)
    return HybridRetriever(
        bm25=bm25,
        dense=dense,
        rrf_k=r_cfg.rrf_k,
        bm25_weight=r_cfg.bm25_weight,
        dense_weight=r_cfg.dense_weight,
    )


def main() -> None:
    """CLI entrypoint for the build_index DVC stage."""
    params = load_params()
    stats = build_index(params)
    print(
        f"Built {stats['built_components']} index over {stats['num_chunks']} chunks "
        f"in {stats['build_seconds']}s"
    )


if __name__ == "__main__":
    main()
