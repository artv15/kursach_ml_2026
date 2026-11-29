"""Hybrid retrieval via weighted Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from yc_rag.retrieval.bm25 import BM25Retriever
from yc_rag.retrieval.dense import DenseRetriever


def rrf_fuse(
    bm25_results: list[dict],
    dense_results: list[dict],
    top_k: int = 5,
    rrf_k: int = 60,
    bm25_weight: float = 0.5,
    dense_weight: float = 0.5,
) -> list[dict]:
    """Combine ranked lists from BM25 and Dense retrievers using weighted RRF."""
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}

    for rank, item in enumerate(bm25_results, start=1):
        cid = item["chunk_id"]
        items.setdefault(cid, item)
        scores[cid] = scores.get(cid, 0.0) + bm25_weight / (rrf_k + rank)

    for rank, item in enumerate(dense_results, start=1):
        cid = item["chunk_id"]
        items.setdefault(cid, item)
        scores[cid] = scores.get(cid, 0.0) + dense_weight / (rrf_k + rank)

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:top_k]
    fused: list[dict] = []
    for cid in ranked_ids:
        entry = dict(items[cid])
        entry["score"] = float(scores[cid])
        fused.append(entry)
    return fused


class HybridRetriever:
    """Combines BM25Retriever and DenseRetriever with weighted RRF."""

    def __init__(
        self,
        bm25: BM25Retriever,
        dense: DenseRetriever,
        rrf_k: int = 60,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Retrieve candidate pools from both retrievers and fuse with RRF."""
        pool_k = max(top_k * 3, 20)
        bm25_hits = self.bm25.search(query, top_k=pool_k)
        dense_hits = self.dense.search(query, top_k=pool_k)
        return rrf_fuse(
            bm25_hits,
            dense_hits,
            top_k=top_k,
            rrf_k=self.rrf_k,
            bm25_weight=self.bm25_weight,
            dense_weight=self.dense_weight,
        )
