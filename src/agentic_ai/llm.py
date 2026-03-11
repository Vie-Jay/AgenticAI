from __future__ import annotations

from typing import Iterable, List

from openai import OpenAI

from .config import get_settings


class LLMClient:
    """
    Very small wrapper around the OpenAI client.

    This keeps the rest of your code independent from any one provider. If you
    later want to add Anthropic, Groq, etc., you can extend this class or add
    new subclasses without touching your agents.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = settings.openai_model

    def complete(self, prompt: str, system: str | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
        )
        return response.choices[0].message.content or ""

    def complete_stream(
        self, prompt: str, system: str | None = None
    ) -> Iterable[str]:
        messages: List[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        stream = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content


def get_llm() -> LLMClient:
    return LLMClient()

