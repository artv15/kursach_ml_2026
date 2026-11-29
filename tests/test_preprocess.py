"""Unit tests for YFM cleaning, chunking strategies, and corpus exclusion."""

from pathlib import Path

from yc_rag.config import PreprocessParams
from yc_rag.data.preprocess import chunk_fixed, chunk_markdown_headers, clean_yfm, preprocess_corpus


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
    tail_words = set(chunks[0].split()[-4:])
    head_words = set(chunks[1].split()[:8])
    assert tail_words & head_words


def test_chunk_markdown_headers_preserves_breadcrumbs_and_subsplits() -> None:
    long_para = " ".join(["лимит"] * 120)
    md = f"# Главная\n\nВведение в сервис.\n\n## Квоты\n\n{long_para}\n\n### ВМ\n\nМаксимум 32 ВМ."
    chunks = chunk_markdown_headers(md, title="Главная", chunk_size=260, chunk_overlap=40)
    sections = [sec for sec, _ in chunks]
    assert "Главная" in sections
    assert "Главная > Квоты" in sections
    assert "Главная > Квоты > ВМ" in sections
    assert sum(1 for sec in sections if sec == "Главная > Квоты") > 1
    assert all(text.startswith(f"[{sec}]\n") for sec, text in chunks)


def test_preprocess_corpus_applies_exclude_patterns(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    (raw_dir / "compute").mkdir(parents=True)
    (raw_dir / "compute" / "limits.md").write_text(
        "# Квоты\n\n" + "Подробное описание квот виртуальных машин в облаке. " * 4,
        encoding="utf-8",
    )
    (raw_dir / "compute" / "tf-ref.md").write_text(
        "# Terraform\n\n" + "Справочник ресурсов Terraform для Yandex Cloud. " * 4,
        encoding="utf-8",
    )

    params = PreprocessParams(
        exclude_patterns=["*/tf-ref.md"],
        min_doc_chars=50,
        min_chunk_chars=20,
        output_path=str(tmp_path / "chunks.jsonl"),
        stats_path=str(tmp_path / "stats.json"),
    )
    stats = preprocess_corpus(raw_dir, params)
    assert stats["total_md_files"] == 2
    assert stats["excluded_docs"] == 1
    assert stats["processed_docs"] == 1
    assert len(stats["chunks_sha256"]) == 64


def test_clean_yfm_resolves_vars_and_service_header(tmp_path: Path) -> None:
    raw = (
        "---\n"
        "title: Ограничения SQL\n"
        "---\n"
        "# Ограничения для команд SQL\n\n"
        "В сервисе {{ mpg-short-name }} нельзя менять настройки {{ PG }}.\n"
        "Неизвестная переменная {{ unknown-var }} убирается без двойного пробела.\n"
    )
    cleaned = clean_yfm(raw, resolve_vars=True)
    assert "Managed Service for PostgreSQL" in cleaned
    assert "настройки PostgreSQL." in cleaned
    assert "  " not in cleaned
    assert " ." not in cleaned

    raw_dir = tmp_path / "raw"
    (raw_dir / "managed-postgresql" / "concepts").mkdir(parents=True)
    (raw_dir / "managed-postgresql" / "concepts" / "sql-limits.md").write_text(
        raw + "Дополнительный текст для прохождения минимальной длины документа. " * 2,
        encoding="utf-8",
    )
    out_path = tmp_path / "chunks.jsonl"
    params = PreprocessParams(
        resolve_yfm_vars=True,
        include_service_header=True,
        min_doc_chars=50,
        min_chunk_chars=20,
        output_path=str(out_path),
        stats_path=str(tmp_path / "stats.json"),
    )
    preprocess_corpus(raw_dir, params)
    chunk_text = out_path.read_text(encoding="utf-8")
    assert "[Yandex Managed Service for PostgreSQL | Ограничения для команд SQL]" in chunk_text
    assert "Managed Service for PostgreSQL" in chunk_text
