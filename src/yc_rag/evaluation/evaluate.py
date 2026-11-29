"""Evaluation runner for retrieval_only, plain_llm, and rag modes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from yc_rag.config import LLMSettings, PipelineParams, load_params
from yc_rag.evaluation.metrics import exact_match, mrr_at_k, recall_at_k, token_f1
from yc_rag.llm.client import LLMClient, build_plain_messages, build_rag_messages
from yc_rag.retrieval.index import load_retriever


def _load_eval_rows(path: str | Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run_evaluation(params: PipelineParams, mode_override: str | None = None) -> dict:
    """Execute evaluation over eval_path and write metrics + predictions."""
    ev_cfg = params.evaluate
    r_cfg = params.retrieval
    mode = mode_override or ev_cfg.mode

    rows = _load_eval_rows(ev_cfg.eval_path)
    retriever = load_retriever(r_cfg) if mode in ("retrieval_only", "rag") else None
    llm = LLMClient(LLMSettings()) if mode in ("plain_llm", "rag") else None

    predictions: list[dict] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    ems: list[float] = []
    f1s: list[float] = []
    latencies_ms: list[float] = []

    for row in rows:
        t0 = time.perf_counter()
        question = row["question"]
        gold_answer = row.get("gold_answer", "")
        gold_doc_ids = row.get("gold_doc_ids", [])

        hits = retriever.search(question, top_k=r_cfg.top_k) if retriever is not None else []
        retrieved_doc_ids = [h["doc_id"] for h in hits]

        if retriever is not None and gold_doc_ids:
            recalls.append(recall_at_k(retrieved_doc_ids, gold_doc_ids, r_cfg.top_k))
            mrrs.append(mrr_at_k(retrieved_doc_ids, gold_doc_ids, r_cfg.top_k))

        answer = ""
        if llm is not None:
            messages = (
                build_rag_messages(question, hits)
                if mode == "rag"
                else build_plain_messages(question)
            )
            answer = llm.generate(
                messages,
                temperature=ev_cfg.temperature,
                max_tokens=ev_cfg.max_tokens,
            )
            ems.append(exact_match(answer, gold_answer))
            f1s.append(token_f1(answer, gold_answer))

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(elapsed_ms)
        predictions.append(
            {
                "id": row.get("id"),
                "question": question,
                "gold_answer": gold_answer,
                "gold_doc_ids": gold_doc_ids,
                "retrieved_doc_ids": retrieved_doc_ids,
                "answer": answer,
                "latency_ms": elapsed_ms,
            }
        )

    pred_path = Path(ev_cfg.predictions_path)
    metrics_path = Path(ev_cfg.metrics_path)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    with pred_path.open("w", encoding="utf-8") as fh:
        for pred in predictions:
            fh.write(json.dumps(pred, ensure_ascii=False) + "\n")

    def _mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    summary = {
        "mode": mode,
        "retriever_type": r_cfg.type if retriever is not None else None,
        "top_k": r_cfg.top_k if retriever is not None else None,
        "num_examples": len(rows),
        "recall_at_k": _mean(recalls),
        "mrr_at_k": _mean(mrrs),
        "exact_match": _mean(ems),
        "token_f1": _mean(f1s),
        "avg_latency_ms": _mean(latencies_ms),
    }
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint for the evaluate DVC stage."""
    parser = argparse.ArgumentParser(description="Evaluate retrieval / plain LLM / RAG")
    parser.add_argument(
        "--mode",
        choices=["retrieval_only", "plain_llm", "rag"],
        default=None,
        help="Override evaluate.mode from params.yaml",
    )
    args = parser.parse_args()
    params = load_params()
    summary = run_evaluation(params, mode_override=args.mode)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
