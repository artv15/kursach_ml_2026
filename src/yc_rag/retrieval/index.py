"""Index builder, artifact metadata, and retriever loader."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from yc_rag.config import InferenceParams, PipelineParams, load_params
from yc_rag.retrieval.bm25 import BM25Retriever
from yc_rag.retrieval.dense import DenseRetriever
from yc_rag.retrieval.hybrid import HybridRetriever
from yc_rag.retrieval.qdrant_store import QdrantDenseRetriever


def load_chunks(chunks_path: str | Path) -> list[dict]:
    """Read preprocessed chunks from JSONL."""
    lines = Path(chunks_path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _compute_artifact_id(index_dir: Path) -> str:
    """Compute a deterministic 12-char SHA-256 fingerprint over persisted index files."""
    digest = hashlib.sha256()
    for file_path in sorted(index_dir.iterdir()):
        if file_path.is_file() and file_path.name != "index_meta.json":
            digest.update(file_path.name.encode("utf-8"))
            digest.update(file_path.read_bytes())
    return digest.hexdigest()[:12]


def load_index_meta(index_dir: str | Path) -> dict:
    """Load index metadata (artifact_id, retriever_type, etc.) if available."""
    meta_path = Path(index_dir) / "index_meta.json"
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def build_index(params: PipelineParams) -> dict:
    """Build and persist retrieval index(es) according to params.train.retrieval."""
    t0 = time.perf_counter()
    chunks = load_chunks(params.train.preprocess.output_path)
    r_cfg = params.train.retrieval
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
    artifact_id = _compute_artifact_id(index_dir)
    stats = {
        "artifact_id": artifact_id,
        "retriever_type": r_cfg.type,
        "built_components": built_components,
        "num_chunks": len(chunks),
        "bm25_lemmatize": r_cfg.bm25_lemmatize,
        "dense_model": r_cfg.dense_model if "dense" in built_components else None,
        "build_seconds": elapsed,
    }
    (index_dir / "index_meta.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def load_retriever(
    inf_cfg: InferenceParams,
    index_dir: str | Path,
    qdrant_url: str = "",
    qdrant_collection: str = "yc_docs_chunks",
):
    """Instantiate the configured retriever from disk or Qdrant."""
    target_dir = Path(index_dir)
    if inf_cfg.retriever_type == "bm25":
        return BM25Retriever.load(target_dir)

    if qdrant_url.strip():
        dense = QdrantDenseRetriever.from_index_dir(
            target_dir,
            qdrant_url=qdrant_url.strip(),
            collection_name=qdrant_collection,
        )
    else:
        dense = DenseRetriever.load(target_dir)

    if inf_cfg.retriever_type == "dense":
        return dense

    bm25 = BM25Retriever.load(target_dir)
    return HybridRetriever(
        bm25=bm25,
        dense=dense,
        rrf_k=inf_cfg.rrf_k,
        bm25_weight=inf_cfg.bm25_weight,
        dense_weight=inf_cfg.dense_weight,
    )


def main() -> None:
    """CLI entrypoint for the build_index DVC stage."""
    params = load_params()
    stats = build_index(params)
    print(
        f"Built {stats['built_components']} index ({stats['artifact_id']}) "
        f"over {stats['num_chunks']} chunks in {stats['build_seconds']}s"
    )


if __name__ == "__main__":
    main()
