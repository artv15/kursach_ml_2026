"""BM25 lexical retriever with Russian pymorphy3 lemmatization."""

from __future__ import annotations

import json
import pickle
import re
from functools import lru_cache
from pathlib import Path

import pymorphy3
from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9]+")
_MORPH = pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=50_000)
def _lemmatize_token(token: str) -> str:
    return _MORPH.parse(token)[0].normal_form


def tokenize_ru(text: str, lemmatize: bool = True) -> list[str]:
    """Tokenize Russian/English technical text with optional pymorphy3 lemmatization."""
    tokens = [t.lower() for t in _TOKEN_RE.findall(text or "")]
    if not lemmatize:
        return tokens
    return [_lemmatize_token(tok) for tok in tokens]


class BM25Retriever:
    """Disk-persisted BM25Okapi index over preprocessed document chunks."""

    def __init__(
        self,
        chunks: list[dict],
        bm25: BM25Okapi,
        lemmatize: bool = True,
    ) -> None:
        self.chunks = chunks
        self.bm25 = bm25
        self.lemmatize = lemmatize

    @classmethod
    def build(cls, chunks: list[dict], lemmatize: bool = True) -> BM25Retriever:
        """Build a BM25 index from chunk dictionaries containing a 'text' key."""
        corpus = [tokenize_ru(c["text"], lemmatize=lemmatize) for c in chunks]
        bm25 = BM25Okapi(corpus)
        return cls(chunks=chunks, bm25=bm25, lemmatize=lemmatize)

    def save(self, index_dir: str | Path) -> None:
        """Persist chunks and BM25 model to index_dir."""
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "chunks.json").write_text(
            json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8"
        )
        with (out / "bm25.pkl").open("wb") as fh:
            pickle.dump({"bm25": self.bm25, "lemmatize": self.lemmatize}, fh)

    @classmethod
    def load(cls, index_dir: str | Path) -> BM25Retriever:
        """Load a previously saved BM25Retriever from index_dir."""
        src = Path(index_dir)
        chunks = json.loads((src / "chunks.json").read_text(encoding="utf-8"))
        with (src / "bm25.pkl").open("rb") as fh:
            payload = pickle.load(fh)
        return cls(chunks=chunks, bm25=payload["bm25"], lemmatize=payload["lemmatize"])

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return top_k chunks sorted by descending BM25 score."""
        if not self.chunks or top_k <= 0:
            return []
        q_tokens = tokenize_ru(query, lemmatize=self.lemmatize)
        scores = self.bm25.get_scores(q_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results: list[dict] = []
        for idx in top_indices:
            item = dict(self.chunks[idx])
            item["score"] = float(scores[idx])
            results.append(item)
        return results
