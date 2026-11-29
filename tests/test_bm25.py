"""Unit tests for Russian tokenization and BM25 retrieval."""

from pathlib import Path

from yc_rag.retrieval.bm25 import BM25Retriever, tokenize_ru


def test_tokenize_ru_lemmatizes_inflections() -> None:
    q_tokens = tokenize_ru("виртуальных машин", lemmatize=True)
    d_tokens = tokenize_ru("виртуальная машина", lemmatize=True)
    assert q_tokens == d_tokens == ["виртуальный", "машина"]


def test_bm25_build_save_load_and_search(tmp_path: Path) -> None:
    chunks = [
        {
            "chunk_id": "compute/limits.md#0",
            "doc_id": "compute/limits.md",
            "section": "Квоты",
            "text": "Квота на количество виртуальных машин в одном каталоге составляет 32.",
        },
        {
            "chunk_id": "storage/buckets.md#0",
            "doc_id": "storage/buckets.md",
            "section": "Бакеты",
            "text": "Объектное хранилище позволяет создавать бакеты для хранения файлов.",
        },
        {
            "chunk_id": "iam/roles.md#0",
            "doc_id": "iam/roles.md",
            "section": "Роли",
            "text": "Сервисный аккаунт получает роли для управления ресурсами облака.",
        },
    ]

    retriever = BM25Retriever.build(chunks, lemmatize=True)
    index_dir = tmp_path / "index"
    retriever.save(index_dir)

    loaded = BM25Retriever.load(index_dir)
    hits = loaded.search("Сколько виртуальная машина занимает квот?", top_k=2)
    assert len(hits) == 2
    assert hits[0]["doc_id"] == "compute/limits.md"
    assert hits[0]["score"] > hits[1]["score"]
