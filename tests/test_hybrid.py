"""Unit tests for Reciprocal Rank Fusion (RRF) and HybridRetriever."""

from yc_rag.retrieval.hybrid import HybridRetriever, rrf_fuse


class _MockRetriever:
    def __init__(self, results: list[dict]) -> None:
        self._results = results

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        return self._results[:top_k]


def test_rrf_fuse_ranks_shared_items_highest() -> None:
    bm25 = [
        {"chunk_id": "c1", "doc_id": "d1.md", "score": 10.0},
        {"chunk_id": "c2", "doc_id": "d2.md", "score": 8.0},
    ]
    dense = [
        {"chunk_id": "c2", "doc_id": "d2.md", "score": 0.95},
        {"chunk_id": "c3", "doc_id": "d3.md", "score": 0.80},
    ]
    fused = rrf_fuse(bm25, dense, top_k=3, rrf_k=60, bm25_weight=0.5, dense_weight=0.5)
    assert [r["chunk_id"] for r in fused] == ["c2", "c1", "c3"]
    assert fused[0]["score"] > fused[1]["score"]


def test_hybrid_retriever_combines_retrievers() -> None:
    bm25 = _MockRetriever([{"chunk_id": "a#0", "doc_id": "a.md", "score": 1.0}])
    dense = _MockRetriever([{"chunk_id": "a#0", "doc_id": "a.md", "score": 0.9}])
    hybrid = HybridRetriever(bm25=bm25, dense=dense, rrf_k=60)
    hits = hybrid.search("запрос", top_k=2)
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "a#0"
