"""OpenAI-compatible client (works with vLLM in Colab or local servers)."""

from __future__ import annotations

from openai import OpenAI

from yc_rag.config import LLMSettings


class LLMClient:
    """Thin wrapper around the OpenAI Chat Completions API."""

    def __init__(self, settings: LLMSettings | None = None) -> None:
        self.settings = settings or LLMSettings()
        self.client = OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        """Send chat messages to the configured model and return response text."""
        response = self.client.chat.completions.create(
            model=self.settings.llm_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (response.choices[0].message.content or "").strip()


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
