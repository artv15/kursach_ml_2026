"""Dense FAISS retriever backed by sentence-transformers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _import_dense_deps():
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Dense retrieval requires optional dependencies: uv sync --extra dense"
        ) from exc
    return faiss, SentenceTransformer


class DenseRetriever:
    """Cosine-similarity FAISS index over dense chunk embeddings."""

    def __init__(
        self,
        chunks: list[dict],
        index,
        model_name: str,
        model=None,
    ) -> None:
        self.chunks = chunks
        self.index = index
        self.model_name = model_name
        self._model = model

    def _get_model(self):
        if self._model is None:
            _, sentence_transformer_cls = _import_dense_deps()
            self._model = sentence_transformer_cls(self.model_name)
        return self._model

    def _is_e5(self) -> bool:
        return "e5" in self.model_name.lower()

    @classmethod
    def build(
        cls,
        chunks: list[dict],
        model_name: str = "intfloat/multilingual-e5-base",
        batch_size: int | None = None,
    ) -> DenseRetriever:
        """Encode chunks and build a normalized FAISS IndexFlatIP."""
        faiss, sentence_transformer_cls = _import_dense_deps()
        model = sentence_transformer_cls(model_name)
        is_cuda = str(model.device).startswith("cuda")
        eff_batch_size = batch_size or (128 if is_cuda else 64)
        prefix = "passage: " if "e5" in model_name.lower() else ""
        texts = [f"{prefix}{c['text']}" for c in chunks]
        print(
            f"Encoding {len(texts)} chunks with {model_name} on {model.device} "
            f"(batch_size={eff_batch_size})...",
            flush=True,
        )
        embeddings = model.encode(
            texts,
            batch_size=eff_batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        vectors = np.asarray(embeddings, dtype=np.float32)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(chunks=chunks, index=index, model_name=model_name, model=model)

    def save(self, index_dir: str | Path) -> None:
        """Persist chunks, FAISS index, and model metadata to index_dir."""
        faiss, _ = _import_dense_deps()
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        chunks_path = out / "chunks.json"
        if not chunks_path.exists():
            chunks_path.write_text(json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")
        faiss.write_index(self.index, str(out / "dense.faiss"))
        (out / "dense_meta.json").write_text(
            json.dumps({"model_name": self.model_name}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, index_dir: str | Path) -> DenseRetriever:
        """Load a persisted DenseRetriever from index_dir."""
        faiss, _ = _import_dense_deps()
        src = Path(index_dir)
        chunks = json.loads((src / "chunks.json").read_text(encoding="utf-8"))
        meta = json.loads((src / "dense_meta.json").read_text(encoding="utf-8"))
        index = faiss.read_index(str(src / "dense.faiss"))
        return cls(chunks=chunks, index=index, model_name=meta["model_name"])

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Encode query and return top_k chunks by cosine similarity."""
        if not self.chunks or top_k <= 0:
            return []
        model = self._get_model()
        q_text = f"query: {query}" if self._is_e5() else query
        q_vec = model.encode([q_text], normalize_embeddings=True, show_progress_bar=False)
        q_arr = np.asarray(q_vec, dtype=np.float32)
        scores, indices = self.index.search(q_arr, min(top_k, len(self.chunks)))
        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0:
                continue
            item = dict(self.chunks[int(idx)])
            item["score"] = float(score)
            results.append(item)
        return results
