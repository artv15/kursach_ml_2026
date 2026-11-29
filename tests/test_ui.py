"""Unit tests for the Streamlit UI API client (mocked FastAPI HTTP responses)."""

import httpx

from yc_rag.ui.client import RAGApiClient


def test_ui_client_health_retrieve_and_predict() -> None:
    seen_requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, request.url.path))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "ready": True})
        if request.url.path == "/retrieve":
            return httpx.Response(
                200,
                json={"query": "q", "retriever_type": "bm25", "results": [{"doc_id": "a.md"}]},
            )
        if request.url.path == "/predict":
            return httpx.Response(
                200,
                json={"answer": "Ответ", "model_version": "v1.0.0-bm25", "sources": []},
            )
        return httpx.Response(404)

    client = RAGApiClient("http://localhost:8000", transport=httpx.MockTransport(handler))
    h = client.health()
    r = client.retrieve("запрос", top_k=3, retriever_type="bm25")
    p = client.predict("вопрос", use_rag=True, top_k=3, retriever_type="bm25")

    assert h.ok and h.data == {"status": "ok", "ready": True}
    assert r.ok and r.data["results"][0]["doc_id"] == "a.md"
    assert p.ok and p.data["answer"] == "Ответ"
    assert seen_requests == [("GET", "/health"), ("POST", "/retrieve"), ("POST", "/predict")]


def test_ui_client_formats_http_and_connection_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/predict":
            return httpx.Response(
                422,
                json={"detail": [{"msg": "String should have at least 3 characters"}]},
            )
        return httpx.Response(503, json={"detail": "Retriever 'dense' not available"})

    client = RAGApiClient("http://localhost:8000", transport=httpx.MockTransport(handler))
    err_422 = client.predict("ок")
    err_503 = client.retrieve("запрос", retriever_type="dense")
    assert not err_422.ok and "HTTP 422" in err_422.error
    assert not err_503.ok and "HTTP 503" in err_503.error

    def offline_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    offline_client = RAGApiClient(
        "http://127.0.0.1:8000", transport=httpx.MockTransport(offline_handler)
    )
    conn_err = offline_client.health()
    assert not conn_err.ok and "Cannot connect to API" in conn_err.error
