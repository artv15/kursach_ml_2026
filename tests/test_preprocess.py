"""Unit tests for YFM cleaning and chunking strategies."""

from yc_rag.data.preprocess import chunk_fixed, chunk_markdown_headers, clean_yfm


def test_clean_yfm_strips_frontmatter_and_directives() -> None:
    raw = (
        "---\n"
        "title: Лимиты\n"
        "---\n"
        "# Квоты {#quotas}\n\n"
        "{% include [note](../_includes/note.md) %}\n\n"
        "{% note info %}\n"
        "Подробности в [документации](https://yandex.cloud/docs).\n"
        "{% endnote %}\n"
    )
    cleaned = clean_yfm(raw)
    assert "title: Лимиты" not in cleaned
    assert "{% include" not in cleaned
    assert "{% note" not in cleaned
    assert "{#quotas}" not in cleaned
    assert "Подробности в документации." in cleaned


def test_chunk_fixed_respects_size_and_overlap() -> None:
    text = " ".join(f"слово{i}" for i in range(120))
    chunks = chunk_fixed(text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 2
    assert all(len(c) <= 200 for c in chunks)
    # Overlap guarantees end of chunk 0 shares words with start of chunk 1
    tail_words = set(chunks[0].split()[-4:])
    head_words = set(chunks[1].split()[:8])
    assert tail_words & head_words


def test_chunk_markdown_headers_preserves_breadcrumbs_and_subsplits() -> None:
    long_para = " ".join(["лимит"] * 120)
    md = (
        "# Главная\n\n"
        "Введение в сервис.\n\n"
        "## Квоты\n\n"
        f"{long_para}\n\n"
        "### ВМ\n\n"
        "Максимум 32 ВМ."
    )
    chunks = chunk_markdown_headers(md, title="Главная", chunk_size=260, chunk_overlap=40)
    sections = [sec for sec, _ in chunks]
    assert "Главная" in sections
    assert "Главная > Квоты" in sections
    assert "Главная > Квоты > ВМ" in sections
    assert sum(1 for sec in sections if sec == "Главная > Квоты") > 1
    assert all(text.startswith(f"[{sec}]\n") for sec, text in chunks)
