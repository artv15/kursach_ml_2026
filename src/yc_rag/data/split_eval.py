"""Deterministic stratified validation/test split for the QA evaluation dataset."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from yc_rag.config import SplitParams, load_params


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _primary_service(row: dict) -> str:
    doc_ids = row.get("gold_doc_ids") or []
    if doc_ids and "/" in str(doc_ids[0]):
        return str(doc_ids[0]).split("/", 1)[0]
    return "other"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_eval_dataset(params: SplitParams) -> dict:
    """Split source QA JSONL deterministically into stratified val and test sets."""
    src_path = Path(params.source_eval_path)
    raw_lines = src_path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in raw_lines if line.strip()]
    if not rows:
        raise ValueError(f"Evaluation dataset is empty: {src_path}")

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[_primary_service(row)].append(row)

    rng = random.Random(params.seed)
    val_rows: list[dict] = []
    test_rows: list[dict] = []
    per_service: dict[str, dict[str, int]] = {}

    for service in sorted(grouped):
        items = list(grouped[service])
        rng.shuffle(items)
        if len(items) < 2:
            n_val = 0
        else:
            n_val = max(1, min(len(items) - 1, round(len(items) * params.val_ratio)))
        svc_val = items[:n_val]
        svc_test = items[n_val:]
        val_rows.extend(svc_val)
        test_rows.extend(svc_test)
        per_service[service] = {"val": len(svc_val), "test": len(svc_test)}

    val_path = Path(params.val_path)
    test_path = Path(params.test_path)
    stats_path = Path(params.stats_path)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    _write_jsonl(val_path, val_rows)
    _write_jsonl(test_path, test_rows)

    stats = {
        "source_eval_path": params.source_eval_path,
        "seed": params.seed,
        "val_ratio": params.val_ratio,
        "total_examples": len(rows),
        "val_examples": len(val_rows),
        "test_examples": len(test_rows),
        "per_service": per_service,
        "source_sha256": _sha256_file(src_path),
        "val_sha256": _sha256_file(val_path),
        "test_sha256": _sha256_file(test_path),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    """CLI entrypoint for the split_eval DVC stage."""
    params = load_params().train.split
    stats = split_eval_dataset(params)
    print(
        f"Split {stats['total_examples']} QA examples -> "
        f"val={stats['val_examples']}, test={stats['test_examples']}"
    )


if __name__ == "__main__":
    main()
