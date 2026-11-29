"""Qdrant vector store sync and dense retriever backed by qdrant-client."""

from __future__ import annotations

import argparse
import json
import logging
import time
import uuid
from pathlib import Path

import httpx
import numpy as np

from yc_rag.retrieval.dense import _import_dense_deps

logger = logging.getLogger(__name__)


def _import_qdrant_deps():
    try:
        from qdrant_client import QdrantClient, models
        from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
    except ImportError as exc:
        raise ImportError(
            "Qdrant backend requires optional dependencies: uv sync --extra dense"
        ) from exc
    return (
        QdrantClient,
        models,
        (
            OSError,
            ValueError,
            RuntimeError,
            httpx.HTTPError,
            ResponseHandlingException,
            UnexpectedResponse,
        ),
    )


def _extract_doc_type(doc_id: str) -> str:
    """Derive document category (concepts, operations, cli-ref, qa, etc.) from doc_id."""
    parts = [p for p in doc_id.strip("/").split("/") if p]
    if len(parts) >= 3:
        return parts[1]
    if len(parts) == 2:
        return "qa" if "qa" in parts[1].lower() else "overview"
    return "other"


def sync_faiss_to_qdrant(
    index_dir: str | Path,
    qdrant_url: str | None = None,
    collection_name: str = "yc_docs_chunks",
    batch_size: int = 256,
    recreate: bool = False,
    client=None,
    max_retries: int = 5,
    retry_delay_s: float = 1.0,
) -> dict:
    """Reconstruct FAISS embeddings from disk and upsert chunks into a Qdrant collection."""
    faiss, _ = _import_dense_deps()
    qdrant_client_cls, models, retry_errors = _import_qdrant_deps()

    src = Path(index_dir)
    chunks = json.loads((src / "chunks.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(src / "dense.faiss"))
    num_chunks = len(chunks)
    dim = int(index.d)

    if index.ntotal != num_chunks:
        raise ValueError(
            f"FAISS vector count ({index.ntotal}) does not match chunks count ({num_chunks})"
        )

    qclient = client or qdrant_client_cls(url=qdrant_url)
    last_exc: Exception | None = None
    exists = False
    for attempt in range(max(1, max_retries)):
        try:
            exists = bool(qclient.collection_exists(collection_name))
            if exists and not recreate:
                info = qclient.get_collection(collection_name)
                if info.points_count == num_chunks:
                    return {
                        "collection": collection_name,
                        "points": num_chunks,
                        "dim": dim,
                        "synced": False,
                    }
            last_exc = None
            break
        except retry_errors as exc:  # pragma: no cover - network/container startup retry
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(retry_delay_s)

    if last_exc is not None:
        raise RuntimeError(
            f"Failed to connect to Qdrant at '{qdrant_url}' after {max_retries} attempt(s): "
            f"{last_exc}"
        ) from last_exc

    if exists:
        qclient.delete_collection(collection_name)
    qclient.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
    )

    if qdrant_url:
        for field in ("service", "doc_type"):
            try:
                qclient.create_payload_index(
                    collection_name=collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except retry_errors as exc:  # pragma: no cover - optional index fallback
                logger.debug("Skipping payload index creation on '%s': %s", field, exc)

    if num_chunks > 0:
        vectors = np.asarray(index.reconstruct_n(0, num_chunks), dtype=np.float32)
        for start in range(0, num_chunks, batch_size):
            end = min(num_chunks, start + batch_size)
            points = [
                models.PointStruct(
                    id=str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL, chunks[idx].get("chunk_id") or f"chunk-{idx}"
                        )
                    ),
                    vector=vectors[idx].tolist(),
                    payload={
                        "chunk_id": chunks[idx].get("chunk_id", ""),
                        "doc_id": chunks[idx].get("doc_id", ""),
                        "service": chunks[idx].get("service", ""),
                        "doc_type": _extract_doc_type(chunks[idx].get("doc_id", "")),
                        "title": chunks[idx].get("title", ""),
                        "section": chunks[idx].get("section", ""),
                        "text": chunks[idx].get("text", ""),
                        "char_len": chunks[idx].get("char_len", 0),
                        "is_qa": chunks[idx].get("is_qa", False),
                    },
                )
                for idx in range(start, end)
            ]
            qclient.upsert(collection_name=collection_name, points=points)

    return {
        "collection": collection_name,
        "points": num_chunks,
        "dim": dim,
        "synced": True,
    }


class QdrantDenseRetriever:
    """Dense semantic retriever backed by a Qdrant collection."""

    def __init__(
        self,
        collection_name: str,
        model_name: str,
        qdrant_url: str | None = None,
        model=None,
        client=None,
    ) -> None:
        qdrant_client_cls, _, _ = _import_qdrant_deps()
        self.collection_name = collection_name
        self.model_name = model_name
        self.qdrant_url = qdrant_url
        self._model = model
        self.client = client or qdrant_client_cls(url=qdrant_url)

    def _get_model(self):
        if self._model is None:
            _, sentence_transformer_cls = _import_dense_deps()
            self._model = sentence_transformer_cls(self.model_name)
        return self._model

    def _is_e5(self) -> bool:
        return "e5" in self.model_name.lower()

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Encode query and search the Qdrant collection by cosine similarity."""
        if not query or top_k <= 0:
            return []
        model = self._get_model()
        q_text = f"query: {query}" if self._is_e5() else query
        q_vec = model.encode([q_text], normalize_embeddings=True, show_progress_bar=False)
        q_list = np.asarray(q_vec, dtype=np.float32)[0].tolist()
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=q_list,
            limit=top_k,
            with_payload=True,
        )
        results: list[dict] = []
        for point in response.points:
            item = dict(point.payload or {})
            item["score"] = float(point.score)
            results.append(item)
        return results

    @classmethod
    def from_index_dir(
        cls,
        index_dir: str | Path,
        qdrant_url: str | None = None,
        collection_name: str = "yc_docs_chunks",
        client=None,
        recreate: bool = False,
    ) -> QdrantDenseRetriever:
        """Ensure Qdrant collection is synced with index_dir and return a retriever."""
        qdrant_client_cls, _, _ = _import_qdrant_deps()
        qclient = client or qdrant_client_cls(url=qdrant_url)
        sync_faiss_to_qdrant(
            index_dir=index_dir,
            qdrant_url=qdrant_url,
            collection_name=collection_name,
            recreate=recreate,
            client=qclient,
        )
        meta = json.loads((Path(index_dir) / "dense_meta.json").read_text(encoding="utf-8"))
        return cls(
            collection_name=collection_name,
            model_name=meta["model_name"],
            qdrant_url=qdrant_url,
            client=qclient,
        )


def main() -> None:
    """CLI utility to push local FAISS chunk embeddings to a Qdrant server."""
    parser = argparse.ArgumentParser(description="Sync local FAISS index chunks into Qdrant.")
    parser.add_argument("--index-dir", default="artifacts/index", help="Path to artifacts/index")
    parser.add_argument("--url", default="http://127.0.0.1:6333", help="Qdrant base URL")
    parser.add_argument("--collection", default="yc_docs_chunks", help="Qdrant collection name")
    parser.add_argument("--recreate", action="store_true", help="Recreate collection if it exists")
    args = parser.parse_args()

    result = sync_faiss_to_qdrant(
        index_dir=args.index_dir,
        qdrant_url=args.url,
        collection_name=args.collection,
        recreate=args.recreate,
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
