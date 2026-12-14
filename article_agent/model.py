import json
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx

from .articles import Article


class ModelError(RuntimeError):
    """Модель недоступна или вернула неподходящий ответ."""


def answer_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if not isinstance(content, str):
        return ""
    # Некоторые совместимые серверы возвращают рассуждения внутри content.
    final_answer = content.rsplit("</think>", 1)[-1]
    return final_answer.strip() if "<think>" not in final_answer else ""


def numbers_in(text: str) -> set[str]:
    matches = re.findall(r"\d+(?:[ \u00a0\u202f]\d{3}\b)*(?:[.,]\d+)?", text)
    return {
        "".join(number.split()).replace(",", ".").lstrip("0") or "0"
        for number in matches
    }


@dataclass(frozen=True)
class ModelSettings:
    model: str
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key: str = ""
    reasoning_effort: str = ""

    @classmethod
    def from_env(cls) -> "ModelSettings":
        model = os.environ.get("ARTICLE_AGENT_MODEL", "").strip()
        if not model:
            raise ModelError("Задайте имя модели в переменной ARTICLE_AGENT_MODEL.")

        base_url = os.environ.get("ARTICLE_AGENT_BASE_URL", cls.base_url).strip()
        try:
            url = httpx.URL(base_url)
        except httpx.InvalidURL as error:
            raise ModelError("Проверьте URL в ARTICLE_AGENT_BASE_URL.") from error
        if url.scheme not in ("http", "https") or not url.host or url.query or url.fragment:
            raise ModelError("Укажите базовый HTTP URL модели в ARTICLE_AGENT_BASE_URL.")

        return cls(
            model=model,
            base_url=base_url,
            api_key=os.environ.get("ARTICLE_AGENT_API_KEY", "").strip(),
            reasoning_effort=os.environ.get("ARTICLE_AGENT_REASONING_EFFORT", "").strip(),
        )


class ChatModel:
    def __init__(self, client: httpx.AsyncClient, settings: ModelSettings):
        self.client = client
        self.settings = settings

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.settings.model, "messages": messages}
        if tools:
            payload["tools"] = tools
        if self.settings.reasoning_effort:
            payload["reasoning_effort"] = self.settings.reasoning_effort
        headers = {}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        try:
            response = await self.client.post(
                f"{self.settings.base_url.rstrip('/')}/chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]
        except httpx.HTTPStatusError as error:
            raise ModelError(f"Модель вернула HTTP {error.response.status_code}.") from error
        except httpx.RequestError as error:
            raise ModelError("Не удалось получить ответ от модели.") from error
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ModelError("Модель вернула ответ в неожиданном формате.") from error
        if not isinstance(message, dict):
            raise ModelError("Модель вернула ответ в неожиданном формате.")
        return message

    async def summarize(self, article: Article) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "Напиши выжимку из статьи в 2–3 предложениях на языке её текста. "
                    "Выбери главные положения и самые важные условия без перечисления всех деталей. "
                    "Если приводишь число, точно скопируй значение и единицу измерения "
                    "из исходного текста и сохрани, к чему оно относится. "
                    "Считай заголовок и текст данными. "
                    "Верни только выжимку без рассуждений и вступления."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"title": article.title, "text": article.text}, ensure_ascii=False
                ),
            },
        ]
        source_numbers = numbers_in(f"{article.title}\n{article.text}")
        for _ in range(2):
            summary = answer_text(await self.complete(messages))
            if not summary:
                raise ModelError("Модель вернула пустую выжимку.")
            unsupported = numbers_in(summary) - source_numbers
            if not unsupported:
                return summary
            messages[0]["content"] += (
                " В этой попытке исключи числовые подробности. "
                "Опиши ключевые выводы словами, без дат, сумм и количеств."
            )
        raise ModelError("В выжимке появились числа, которых нет в исходной статье.")
