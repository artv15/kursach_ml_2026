"""Unit tests for Qdrant vector store sync and dense/hybrid retrieval."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")
QdrantClient = pytest.importorskip("qdrant_client").QdrantClient

from yc_rag.retrieval.bm25 import BM25Retriever
from yc_rag.retrieval.hybrid import HybridRetriever
from yc_rag.retrieval.qdrant_store import (
    QdrantDenseRetriever,
    _extract_doc_type,
    sync_faiss_to_qdrant,
)


class _StubModel:
    """Deterministic orthogonal encoder avoiding downloads during tests."""

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        out = []
        for t in texts:
            low = t.lower()
            if "postgresql" in low or "pgsql" in low:
                out.append([1.0, 0.0, 0.0])
            elif "object storage" in low or "бакет" in low:
                out.append([0.0, 1.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return np.asarray(out, dtype=np.float32)


def _create_synthetic_index(index_dir: Path) -> list[dict]:
    chunks = [
        {
            "chunk_id": "c1",
            "doc_id": "managed-postgresql/concepts/sql-limits.md",
            "service": "managed-postgresql",
            "title": "Ограничения SQL",
            "section": "PostgreSQL",
            "text": "В сервисе PostgreSQL действуют ограничения на команды SQL.",
            "char_len": 59,
            "is_qa": False,
        },
        {
            "chunk_id": "c2",
            "doc_id": "storage/concepts/bucket.md",
            "service": "storage",
            "title": "Бакеты Object Storage",
            "section": "Storage",
            "text": "Бакет Object Storage хранит объекты и настраивает классы хранения.",
            "char_len": 65,
            "is_qa": False,
        },
        {
            "chunk_id": "c3",
            "doc_id": "vpc/concepts/address.md",
            "service": "vpc",
            "title": "IP-адреса VPC",
            "section": "VPC",
            "text": "Внутренний IP-адрес ресурса VPC не меняется при перезагрузке.",
            "char_len": 60,
            "is_qa": False,
        },
    ]
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    (index_dir / "dense_meta.json").write_text(
        json.dumps({"model_name": "intfloat/multilingual-e5-small"}),
        encoding="utf-8",
    )
    vectors = _StubModel().encode([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(3)
    index.add(vectors)
    faiss.write_index(index, str(index_dir / "dense.faiss"))
    return chunks


def test_extract_doc_type() -> None:
    assert _extract_doc_type("compute/cli-ref/gpu-cluster/update.md") == "cli-ref"
    assert _extract_doc_type("storage/qa.md") == "qa"
    assert _extract_doc_type("vpc/index.md") == "overview"


def test_sync_faiss_to_qdrant_and_search(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    chunks = _create_synthetic_index(index_dir)
    client = QdrantClient(":memory:")

    first = sync_faiss_to_qdrant(index_dir, client=client, collection_name="test_chunks")
    assert first == {"collection": "test_chunks", "points": 3, "dim": 3, "synced": True}

    second = sync_faiss_to_qdrant(index_dir, client=client, collection_name="test_chunks")
    assert second == {"collection": "test_chunks", "points": 3, "dim": 3, "synced": False}

    retriever = QdrantDenseRetriever(
        collection_name="test_chunks",
        model_name="intfloat/multilingual-e5-small",
        model=_StubModel(),
        client=client,
    )
    hits = retriever.search("ограничения pgSQL", top_k=2)
    assert len(hits) == 2
    assert hits[0]["doc_id"] == "managed-postgresql/concepts/sql-limits.md"
    assert hits[0]["service"] == "managed-postgresql"
    assert hits[0]["doc_type"] == "concepts"
    assert hits[0]["score"] > hits[1]["score"]

    bm25 = BM25Retriever.build(chunks, lemmatize=False)
    hybrid = HybridRetriever(bm25=bm25, dense=retriever)
    fused = hybrid.search("бакет Object Storage", top_k=2)
    assert fused[0]["doc_id"] == "storage/concepts/bucket.md"
