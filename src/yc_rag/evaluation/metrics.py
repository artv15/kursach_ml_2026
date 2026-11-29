"""Retrieval and generation evaluation metrics."""

from __future__ import annotations

import re
from collections import Counter

_NORM_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9]+")


def _normalize_tokens(text: str) -> list[str]:
    return [t.lower().replace("ё", "е") for t in _NORM_RE.findall(text or "")]


def recall_at_k(retrieved_doc_ids: list[str], gold_doc_ids: list[str], k: int) -> float:
    """Return 1.0 if any gold doc_id appears in the top-k retrieved docs, else 0.0."""
    if not gold_doc_ids:
        return 0.0
    top_docs = set(retrieved_doc_ids[:k])
    return 1.0 if any(doc_id in top_docs for doc_id in gold_doc_ids) else 0.0


def mrr_at_k(retrieved_doc_ids: list[str], gold_doc_ids: list[str], k: int) -> float:
    """Return reciprocal rank of the first relevant doc in top-k, else 0.0."""
    if not gold_doc_ids:
        return 0.0
    gold_set = set(gold_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in gold_set:
            return 1.0 / rank
    return 0.0


def exact_match(prediction: str, gold: str) -> float:
    """Return 1.0 when normalized token sequences match exactly, else 0.0."""
    return 1.0 if _normalize_tokens(prediction) == _normalize_tokens(gold) else 0.0


def token_f1(prediction: str, gold: str) -> float:
    """Compute bag-of-tokens F1 between normalized prediction and gold strings."""
    pred_tokens = _normalize_tokens(prediction)
    gold_tokens = _normalize_tokens(gold)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def rouge_l_f1(prediction: str, gold: str) -> float:
    """Compute ROUGE-L (LCS F1) over normalized Russian/English tokens."""
    pred_tokens = _normalize_tokens(prediction)
    gold_tokens = _normalize_tokens(gold)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    m, n = len(pred_tokens), len(gold_tokens)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        p_tok = pred_tokens[i - 1]
        for j in range(1, n + 1):
            if p_tok == gold_tokens[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr

    lcs = prev[n]
    if lcs == 0:
        return 0.0
    precision = lcs / m
    recall = lcs / n
    return (2 * precision * recall) / (precision + recall)
