"""Unit tests for deterministic stratified QA dataset splitting."""

import json
from pathlib import Path

from yc_rag.config import SplitParams
from yc_rag.data.split_eval import split_eval_dataset


def test_split_eval_dataset_is_deterministic_and_disjoint(tmp_path: Path) -> None:
    src = tmp_path / "source.jsonl"
    rows = []
    for svc in ("compute", "iam", "storage"):
        for idx in range(6):
            rows.append(
                {
                    "id": f"{svc}_{idx}",
                    "question": f"Вопрос {idx} про {svc}?",
                    "gold_answer": f"Ответ {idx}",
                    "gold_doc_ids": [f"{svc}/doc_{idx}.md"],
                }
            )
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    params = SplitParams(
        source_eval_path=str(src),
        val_ratio=0.35,
        seed=42,
        val_path=str(tmp_path / "val.jsonl"),
        test_path=str(tmp_path / "test.jsonl"),
        stats_path=str(tmp_path / "split_stats.json"),
    )
    stats1 = split_eval_dataset(params)
    val1 = (tmp_path / "val.jsonl").read_text(encoding="utf-8")
    test1 = (tmp_path / "test.jsonl").read_text(encoding="utf-8")

    stats2 = split_eval_dataset(params)
    assert stats1["val_sha256"] == stats2["val_sha256"]
    assert stats1["test_sha256"] == stats2["test_sha256"]
    assert val1 == (tmp_path / "val.jsonl").read_text(encoding="utf-8")
    assert test1 == (tmp_path / "test.jsonl").read_text(encoding="utf-8")

    val_ids = {json.loads(line)["id"] for line in val1.splitlines() if line.strip()}
    test_ids = {json.loads(line)["id"] for line in test1.splitlines() if line.strip()}
    assert len(val_ids) == 6
    assert len(test_ids) == 12
    assert val_ids.isdisjoint(test_ids)
    assert all(counts == {"val": 2, "test": 4} for counts in stats1["per_service"].values())
