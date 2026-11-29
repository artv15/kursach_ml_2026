"""FastAPI TestClient tests for /health, /predict, /retrieve, /docs, and error handling."""

from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from yc_rag.api.app import app, get_llm_client, get_params, get_settings
from yc_rag.config import LLMSettings, PipelineParams, load_params
from yc_rag.retrieval.index import build_index


class _StubLLM:
    def __init__(
        self, reply: str = "В Object Storage есть стандартный, холодный и ледяной классы [1]."
    ) -> None:
        self.reply = reply
        self.calls: list[list[dict[str, str]]] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        enable_thinking: bool | None = None,
    ) -> str:
        self.calls.append(messages)
        return self.reply


class _FailingLLM:
    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        enable_thinking: bool | None = None,
    ) -> str:
        raise httpx.ConnectError("vLLM offline")


def _build_temp_index(tmp_path: Path) -> tuple[PipelineParams, Path]:
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        '{"chunk_id":"storage/concepts/storage-class.md#0","doc_id":"storage/concepts/storage-class.md","service":"storage","title":"Классы хранения","section":"Классы хранения","is_qa":false,"text":"В Yandex Object Storage поддерживаются стандартный, холодный и ледяной классы хранения.","char_len":86}\n',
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
                }
            ),
            "inference": params.inference.model_copy(update={"retriever_type": "bm25"}),
        }
    )
    build_index(params)
    return params, index_dir


def test_health_docs_and_predict_rag_and_plain(tmp_path: Path) -> None:
    params, index_dir = _build_temp_index(tmp_path)
    settings = LLMSettings(
        _env_file=None,
        llm_base_url="http://localhost:8001/v1",
        llm_model="Qwen/Qwen2.5-7B-Instruct",
        rag_index_dir=str(index_dir),
    )
    stub_llm = _StubLLM()

    app.dependency_overrides[get_params] = lambda: params
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_llm_client] = lambda: stub_llm

    try:
        client = TestClient(app)

        health_res = client.get("/health")
        assert health_res.status_code == 200
        health_body = health_res.json()
        assert health_body["status"] == "ok"
        assert health_body["ready"] is True
        assert health_body["index_loaded"] is True
        assert health_body["model_version"] == params.inference.model_version
        assert health_body["artifact_id"]
        assert health_body["available_retrievers"] == ["bm25"]

        docs_res = client.get("/docs")
        assert docs_res.status_code == 200

        rag_res = client.post(
            "/predict",
            json={
                "question": "Какие классы хранения поддерживаются в Object Storage?",
                "use_rag": True,
                "top_k": 3,
            },
        )
        assert rag_res.status_code == 200
        rag_body = rag_res.json()
        assert rag_body["model_version"] == params.inference.model_version
        assert rag_body["artifact_id"] == health_body["artifact_id"]
        assert rag_body["use_rag"] is True
        assert len(rag_body["sources"]) == 1
        assert rag_body["sources"][0]["doc_id"] == "storage/concepts/storage-class.md"
        assert "Yandex Object Storage" in rag_body["sources"][0]["text"]

        # Unavailable retriever override returns clean 503
        dense_res = client.post(
            "/predict",
            json={
                "question": "Какие классы хранения поддерживаются?",
                "use_rag": True,
                "retriever_type": "dense",
            },
        )
        assert dense_res.status_code == 503

        # Statelessness check: second Plain LLM request gets no RAG context
        plain_res = client.post(
            "/predict",
            json={
                "question": "Что такое сервисный аккаунт?",
                "use_rag": False,
                "top_k": 3,
            },
        )
        assert plain_res.status_code == 200
        plain_body = plain_res.json()
        assert plain_body["use_rag"] is False
        assert plain_body["sources"] == []
        assert len(stub_llm.calls) == 2
        assert "Контекст из документации" in stub_llm.calls[0][1]["content"]
        assert "Контекст из документации" not in stub_llm.calls[1][1]["content"]
    finally:
        app.dependency_overrides.clear()


def test_predict_validation_and_error_handling(tmp_path: Path) -> None:
    params, index_dir = _build_temp_index(tmp_path)
    settings = LLMSettings(
        _env_file=None,
        llm_base_url="http://localhost:8001/v1",
        llm_model="Qwen/Qwen2.5-7B-Instruct",
        rag_index_dir=str(index_dir),
    )

    app.dependency_overrides[get_params] = lambda: params
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_llm_client] = lambda: _FailingLLM()

    try:
        client = TestClient(app)

        # Invalid inputs return 422
        assert client.post("/predict", json={"question": "   "}).status_code == 422
        assert client.post("/predict", json={"question": "Ок", "top_k": 0}).status_code == 422

        # Upstream connection failure returns controlled 502
        fail_res = client.post(
            "/predict",
            json={"question": "Какие классы хранения существуют?"},
        )
        assert fail_res.status_code == 502
        assert "Upstream LLM inference error" in fail_res.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_health_and_retrieve_when_index_missing(tmp_path: Path) -> None:
    params = load_params("params.yaml")
    settings = LLMSettings(
        _env_file=None,
        llm_base_url="",
        llm_model="",
        rag_index_dir=str(tmp_path / "nonexistent_index"),
    )
    app.dependency_overrides[get_params] = lambda: params
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["ready"] is False

        ret_res = client.post("/retrieve", json={"query": "классы хранения", "top_k": 2})
        assert ret_res.status_code == 503
    finally:
        app.dependency_overrides.clear()
