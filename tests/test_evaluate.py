"""Unit tests for the evaluation runner across retrieval_only, plain_llm, and rag modes."""

import json
from pathlib import Path

from yc_rag.config import load_params
from yc_rag.evaluation import evaluate as eval_mod
from yc_rag.retrieval.index import build_index


class _FakeLLM:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        enable_thinking: bool | None = None,
    ) -> str:
        return "В Yandex Object Storage поддерживаются стандартный, холодный и ледяной классы."


def test_run_evaluation_retrieval_and_rag_modes(tmp_path: Path, monkeypatch) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        '{"chunk_id":"storage/concepts/storage-class.md#0","doc_id":"storage/concepts/storage-class.md","service":"storage","title":"Классы","section":"Классы","is_qa":false,"text":"В Yandex Object Storage поддерживаются стандартный, холодный и ледяной классы хранения.","char_len":86}\n',
        encoding="utf-8",
    )
    val_path = tmp_path / "val.jsonl"
    val_path.write_text(
        json.dumps(
            {
                "id": "v1",
                "question": "Какие классы хранения поддерживаются в Object Storage?",
                "gold_answer": "В Yandex Object Storage поддерживаются стандартный, холодный и ледяной классы.",
                "gold_doc_ids": ["storage/concepts/storage-class.md"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    index_dir = tmp_path / "index"
    params = load_params("params.yaml")
    params = params.model_copy(
        update={
            "train": params.train.model_copy(
                update={
                    "preprocess": params.train.preprocess.model_copy(
                        update={"output_path": str(chunks_path)}
                    ),
                    "retrieval": params.train.retrieval.model_copy(
                        update={
                            "type": "bm25",
                            "index_dir": str(index_dir),
                            "stats_path": str(tmp_path / "index_stats.json"),
                        }
                    ),
                    "split": params.train.split.model_copy(
                        update={"val_path": str(val_path), "test_path": str(val_path)}
                    ),
                    "evaluate": params.train.evaluate.model_copy(
                        update={
                            "metrics_path": str(tmp_path / "metrics.json"),
                            "predictions_path": str(tmp_path / "predictions.jsonl"),
                        }
                    ),
                }
            ),
            "inference": params.inference.model_copy(update={"retriever_type": "bm25"}),
        }
    )
    build_index(params)

    ret_summary = eval_mod.run_evaluation(
        params, mode_override="retrieval_only", split_override="val"
    )
    assert ret_summary["mode"] == "retrieval_only"
    assert ret_summary["recall_at_k"] == 1.0
    assert ret_summary["exact_match"] is None

    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8001/v1")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setattr(eval_mod, "LLMClient", _FakeLLM)
    rag_summary = eval_mod.run_evaluation(params, mode_override="rag", split_override="val")
    assert rag_summary["mode"] == "rag"
    assert rag_summary["recall_at_k"] == 1.0
    assert rag_summary["token_f1"] > 0.8
    assert rag_summary["rouge_l_f1"] > 0.8
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "predictions.jsonl").exists()
