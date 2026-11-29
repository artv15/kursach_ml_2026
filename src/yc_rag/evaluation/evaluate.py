"""Evaluation runner for retrieval_only, plain_llm, and rag modes."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from yc_rag.config import LLMSettings, PipelineParams, load_params
from yc_rag.evaluation.metrics import exact_match, mrr_at_k, recall_at_k, rouge_l_f1, token_f1
from yc_rag.llm.client import LLMClient, build_plain_messages, build_rag_messages
from yc_rag.retrieval.index import load_index_meta, load_retriever


def _load_eval_rows(path: str | Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run_evaluation(
    params: PipelineParams,
    mode_override: str | None = None,
    split_override: str | None = None,
) -> dict:
    """Execute evaluation over val or test split and write metrics + predictions."""
    ev_cfg = params.train.evaluate
    split_cfg = params.train.split
    inf_cfg = params.inference
    index_dir = params.train.retrieval.index_dir

    mode = mode_override or ev_cfg.mode
    split_name = split_override or ev_cfg.split
    eval_path = split_cfg.val_path if split_name == "val" else split_cfg.test_path

    rows = _load_eval_rows(eval_path)
    retriever = (
        load_retriever(inf_cfg, index_dir=index_dir) if mode in ("retrieval_only", "rag") else None
    )
    llm_settings = LLMSettings()
    if mode in ("plain_llm", "rag"):
        llm_settings.validate_llm_ready()
    index_meta = load_index_meta(index_dir)

    prepared: list[tuple[dict, list[dict], float]] = []
    for row in rows:
        t0 = time.perf_counter()
        hits = (
            retriever.search(row["question"], top_k=inf_cfg.top_k) if retriever is not None else []
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0
        prepared.append((row, hits, retrieval_ms))

    def _evaluate_item(item: tuple[dict, list[dict], float]) -> dict:
        row, hits, retrieval_ms = item
        question = row["question"]
        gold_answer = row.get("gold_answer", "")
        gold_doc_ids = row.get("gold_doc_ids", [])
        retrieved_doc_ids = [h["doc_id"] for h in hits]

        t1 = time.perf_counter()
        answer = ""
        if mode in ("plain_llm", "rag"):
            client = LLMClient(
                llm_settings,
                timeout=inf_cfg.request_timeout_s,
                validate_on_init=False,
            )
            messages = (
                build_rag_messages(question, hits)
                if mode == "rag"
                else build_plain_messages(question)
            )
            answer = client.generate(
                messages,
                temperature=inf_cfg.temperature,
                max_tokens=inf_cfg.max_tokens,
                enable_thinking=inf_cfg.enable_thinking,
            )
        gen_ms = (time.perf_counter() - t1) * 1000.0

        return {
            "id": row.get("id"),
            "question": question,
            "gold_answer": gold_answer,
            "gold_doc_ids": gold_doc_ids,
            "retrieved_doc_ids": retrieved_doc_ids,
            "answer": answer,
            "latency_ms": round(retrieval_ms + gen_ms, 2),
        }

    if mode in ("plain_llm", "rag") and ev_cfg.max_concurrency > 1 and len(prepared) > 1:
        ordered: list[dict | None] = [None] * len(prepared)
        with ThreadPoolExecutor(max_workers=ev_cfg.max_concurrency) as pool:
            futures = {pool.submit(_evaluate_item, item): idx for idx, item in enumerate(prepared)}
            for done_count, fut in enumerate(as_completed(futures), start=1):
                idx = futures[fut]
                res = fut.result()
                ordered[idx] = res
                print(
                    f"[{done_count}/{len(prepared)}] {res['id']} ({res['latency_ms']}ms)",
                    flush=True,
                )
        predictions = [p for p in ordered if p is not None]
    else:
        predictions = [_evaluate_item(item) for item in prepared]

    recalls: list[float] = []
    mrrs: list[float] = []
    ems: list[float] = []
    f1s: list[float] = []
    rouges: list[float] = []
    latencies_ms: list[float] = []
    empty_answers = 0

    for pred in predictions:
        latencies_ms.append(pred["latency_ms"])
        if retriever is not None and pred["gold_doc_ids"]:
            recalls.append(
                recall_at_k(pred["retrieved_doc_ids"], pred["gold_doc_ids"], inf_cfg.top_k)
            )
            mrrs.append(mrr_at_k(pred["retrieved_doc_ids"], pred["gold_doc_ids"], inf_cfg.top_k))
        if mode in ("plain_llm", "rag"):
            ans = pred["answer"]
            if not ans.strip():
                empty_answers += 1
            ems.append(exact_match(ans, pred["gold_answer"]))
            f1s.append(token_f1(ans, pred["gold_answer"]))
            rouges.append(rouge_l_f1(ans, pred["gold_answer"]))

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
        "split": split_name,
        "model_version": inf_cfg.model_version,
        "artifact_id": index_meta.get("artifact_id"),
        "retriever_type": inf_cfg.retriever_type if retriever is not None else None,
        "top_k": inf_cfg.top_k if retriever is not None else None,
        "enable_thinking": inf_cfg.enable_thinking if mode in ("plain_llm", "rag") else None,
        "max_tokens": inf_cfg.max_tokens if mode in ("plain_llm", "rag") else None,
        "num_examples": len(rows),
        "empty_answers": empty_answers if mode in ("plain_llm", "rag") else 0,
        "recall_at_k": _mean(recalls),
        "mrr_at_k": _mean(mrrs),
        "exact_match": _mean(ems),
        "token_f1": _mean(f1s),
        "rouge_l_f1": _mean(rouges),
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
        help="Override train.evaluate.mode from params.yaml",
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default=None,
        help="Override train.evaluate.split from params.yaml",
    )
    args = parser.parse_args()
    params = load_params()
    summary = run_evaluation(params, mode_override=args.mode, split_override=args.split)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
