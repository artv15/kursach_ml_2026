"""OpenAI-compatible client (works with vLLM in Colab/Docker or any compatible API)."""

from __future__ import annotations

import re

from openai import OpenAI

from yc_rag.config import LLMSettings

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove inline <think>...</think> blocks if a model emits them in content."""
    return _THINK_BLOCK_RE.sub("", text or "").strip()


class LLMClient:
    """Thin wrapper around the OpenAI Chat Completions API."""

    def __init__(
        self,
        settings: LLMSettings | None = None,
        timeout: float = 120.0,
        validate_on_init: bool = True,
    ) -> None:
        self.settings = settings or LLMSettings()
        self.timeout = timeout
        self._client: OpenAI | None = None
        if validate_on_init:
            self.settings.validate_llm_ready()
            self._client = self._build_client()

    def _build_client(self) -> OpenAI:
        return OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
            timeout=self.timeout,
            max_retries=1,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 4096,
        enable_thinking: bool | None = None,
    ) -> str:
        """Send chat messages to the configured model and return response text."""
        self.settings.validate_llm_ready()
        if self._client is None:
            self._client = self._build_client()
        kwargs: dict = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if enable_thinking is not None:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        response = self._client.chat.completions.create(**kwargs)
        return strip_thinking(response.choices[0].message.content or "")


def build_plain_messages(question: str) -> list[dict[str, str]]:
    """Build prompt for Plain LLM baseline (no retrieved context)."""
    return [
        {
            "role": "system",
            "content": (
                "Ты технический ассистент по облачной платформе Yandex Cloud. "
                "Отвечай на русском языке кратко, точно и по делу. "
                "Если не уверен в точном значении параметра, лимита или команды, "
                "честно укажи на это."
            ),
        },
        {"role": "user", "content": question},
    ]


def build_rag_messages(question: str, contexts: list[dict]) -> list[dict[str, str]]:
    """Build prompt for RAG mode using retrieved Yandex Cloud doc chunks."""
    context_blocks = [
        f"[{i}] {ctx.get('doc_id', '')} | {ctx.get('section', '')}\n{ctx.get('text', '')}"
        for i, ctx in enumerate(contexts, start=1)
    ]
    joined_context = "\n\n---\n\n".join(context_blocks) if context_blocks else "Контекст не найден."
    return [
        {
            "role": "system",
            "content": (
                "Ты технический ассистент по платформе Yandex Cloud. "
                "Отвечай на русском языке, опираясь ТОЛЬКО на приведённые фрагменты "
                "документации. Ссылайся на источники в формате [номер]. "
                "Если в фрагментах нет ответа на вопрос, прямо скажи, что в "
                "найденных фрагментах информации недостаточно."
            ),
        },
        {
            "role": "user",
            "content": f"Контекст из документации:\n{joined_context}\n\nВопрос: {question}",
        },
    ]
