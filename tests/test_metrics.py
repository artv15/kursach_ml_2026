"""Unit tests for retrieval and QA evaluation metrics."""

import pytest

from yc_rag.evaluation.metrics import exact_match, mrr_at_k, recall_at_k, rouge_l_f1, token_f1


def test_recall_and_mrr_at_k() -> None:
    retrieved = ["a.md", "b.md", "c.md", "d.md"]
    assert recall_at_k(retrieved, ["c.md"], k=2) == 0.0
    assert recall_at_k(retrieved, ["c.md"], k=3) == 1.0
    assert mrr_at_k(retrieved, ["c.md"], k=3) == pytest.approx(1 / 3)
    assert mrr_at_k(retrieved, ["b.md", "c.md"], k=3) == pytest.approx(0.5)
    assert mrr_at_k(retrieved, ["z.md"], k=4) == 0.0


def test_exact_match_token_f1_and_rouge_l() -> None:
    assert exact_match("Ёжик и Лиса!", "ежик и лиса") == 1.0
    assert exact_match("Другой ответ", "ежик и лиса") == 0.0
    assert token_f1("Стандартный и холодный классы", "холодный класс") > 0.0
    assert token_f1("", "") == 1.0
    assert token_f1("ответ", "") == 0.0

    assert rouge_l_f1("Стандартный и холодный классы", "стандартный холодный классы") > 0.8
    assert rouge_l_f1("абв", "где") == 0.0
    assert rouge_l_f1("", "") == 1.0
