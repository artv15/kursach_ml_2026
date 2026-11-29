"""HTTP client wrapper for the FastAPI RAG inference service."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx


@dataclass(slots=True)
class ApiResult:
    """Normalized HTTP response returned to UI components."""

    ok: bool
    data: dict | None = None
    error: str = ""
    status_code: int | None = None
    latency_ms: float = 0.0


def _extract_error_message(response: httpx.Response) -> str:
    """FormatFastAPI error payloads (detail string or validation list) cleanly."""
    try:
        body = response.json()
    except ValueError:
        text = response.text.strip()
        return text or f"HTTP {response.status_code}"

    detail = body.get("detail")
    if isinstance(detail, str):
        return f"HTTP {response.status_code}: {detail}"
    if isinstance(detail, list):
        msgs = [str(item.get("msg", item)) for item in detail if isinstance(item, dict)]
        joined = "; ".join(msgs) if msgs else str(detail)
        return f"HTTP {response.status_code}: {joined}"
    return f"HTTP {response.status_code}: {body}"


class RAGApiClient:
    """Thin httpx client calling GET /health, POST /retrieve, and POST /predict."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 90.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport

    def _request(self, method: str, path: str, payload: dict | None = None) -> ApiResult:
        t0 = time.perf_counter()
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
                transport=self.transport,
            ) as client:
                response = client.request(method, path, json=payload)
        except httpx.ConnectError:
            return ApiResult(
                ok=False,
                error=f"Cannot connect to API at {self.base_url}. Make sure FastAPI is running.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )
        except httpx.TimeoutException:
            return ApiResult(
                ok=False,
                error=f"Request to {path} timed out after {self.timeout:.0f}s.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )
        except httpx.HTTPError as exc:
            return ApiResult(
                ok=False,
                error=f"HTTP client error: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if response.is_success:
            return ApiResult(
                ok=True,
                data=response.json(),
                status_code=response.status_code,
                latency_ms=elapsed_ms,
            )
        return ApiResult(
            ok=False,
            error=_extract_error_message(response),
            status_code=response.status_code,
            latency_ms=elapsed_ms,
        )

    def health(self) -> ApiResult:
        """Call GET /health."""
        return self._request("GET", "/health")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        retriever_type: str | None = None,
    ) -> ApiResult:
        """Call POST /retrieve."""
        payload: dict = {"query": query, "top_k": top_k}
        if retriever_type:
            payload["retriever_type"] = retriever_type
        return self._request("POST", "/retrieve", payload=payload)

    def predict(
        self,
        question: str,
        use_rag: bool = True,
        top_k: int = 5,
        retriever_type: str | None = None,
    ) -> ApiResult:
        """Call POST /predict."""
        payload: dict = {"question": question, "use_rag": use_rag, "top_k": top_k}
        if retriever_type:
            payload["retriever_type"] = retriever_type
        return self._request("POST", "/predict", payload=payload)
