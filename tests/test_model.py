import json
import os
import unittest
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from mcp.server.fastmcp.exceptions import ToolError

from article_agent import mcp_server
from article_agent.articles import Article
from article_agent.model import ChatModel, ModelError, ModelSettings, answer_text
from article_agent.summaries import save_summaries


def completion(content):
    return httpx.Response(200, json={
        "id": "test",
        "object": "chat.completion",
        "created": 0,
        "model": "test",
        "choices": [{
            "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content},
        }],
    })


class ModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_completions_uses_project_settings(self):
        for key, effort in (("test-key", "low"), ("", "")):
            with self.subTest(key=bool(key), effort=effort):
                def respond(request):
                    self.assertEqual(str(request.url), "http://localhost:9000/custom/v1/chat/completions")
                    self.assertEqual(request.headers.get("Authorization"), f"Bearer {key}" if key else None)
                    payload = json.loads(request.content)
                    self.assertEqual(payload["model"], "test")
                    self.assertEqual(payload["messages"], [{"role": "user", "content": "Пример"}])
                    self.assertEqual(payload.get("reasoning_effort"), effort or None)
                    self.assertEqual("reasoning_effort" in payload, bool(effort))
                    return completion("Ответ")

                settings = ModelSettings("test", "http://localhost:9000/custom/v1/", key, effort)
                async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                    message = await ChatModel(client, settings).complete([HumanMessage("Пример")])
                self.assertEqual(message.text, "Ответ")

    async def test_provider_errors_are_reported_without_sdk_retries(self):
        for failure, expected in (
            (httpx.ConnectError("test"), "Не удалось получить ответ"),
            (httpx.Response(503), "HTTP 503"),
            (httpx.Response(200, json={"choices": []}), "в неожиданном формате"),
        ):
            with self.subTest(expected=expected):
                requests = []

                def respond(request):
                    requests.append(request)
                    if isinstance(failure, Exception):
                        raise failure
                    return failure

                async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                    with self.assertRaisesRegex(ModelError, expected):
                        await ChatModel(client, ModelSettings("test")).complete([HumanMessage("Пример")])
                self.assertEqual(len(requests), 1)

    async def test_404_suggests_the_relevant_configuration(self):
        failures = (
            (httpx.Response(404, json={"error": {"message": "model 'test' not found"}}), "ollama list"),
            (httpx.Response(404, text="404 page not found"), "ARTICLE_AGENT_BASE_URL"),
        )
        for failure, hint in failures:
            with self.subTest(hint=hint):
                async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: failure)) as client:
                    with self.assertRaisesRegex(ModelError, hint):
                        await ChatModel(client, ModelSettings("test")).complete([HumanMessage("Пример")])

    async def test_summary_retries_an_incorrect_number_and_discards_reasoning(self):
        replies = iter(
            [
                "Reasoning before tag</think>Лимит составляет 16 евро.",
                "<think>Reasoning</think>Лимит составляет 160 евро.",
            ]
        )

        def respond(request: httpx.Request) -> httpx.Response:
            return completion(next(replies))

        article = Article("1", "Лимиты", "Лимит составляет 160 евро за ночь.")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            summary = await ChatModel(client, ModelSettings("test")).summarize(article)

        self.assertEqual(summary, "Лимит составляет 160 евро.")

    async def test_summary_rejects_numbers_absent_from_the_source(self):
        def respond(request: httpx.Request) -> httpx.Response:
            return completion("Лимит 50 евро.")

        article = Article("1", "Лимиты", "Лимит составляет 160 евро за ночь.")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with self.assertRaises(ModelError):
                await ChatModel(client, ModelSettings("test")).summarize(article)

    def test_incomplete_reasoning_is_not_returned_to_the_user(self):
        self.assertEqual(answer_text(AIMessage("<think>Reasoning")), "")

    async def test_mcp_summarizers_use_one_model_request_per_article(self):
        articles = [Article("1", "Первая", "Первый текст"), Article("2", "Вторая", "Второй текст")]
        tool_cases = (
            (mcp_server.summarize_all_articles, (), articles),
            (mcp_server.summarize_selected_articles, ([{"id": "2"}],), [articles[1]]),
        )
        with TemporaryDirectory() as output:
            for tool, args, expected in tool_cases:
                seen = []

                def respond(request):
                    payload = json.loads(request.content)
                    self.assertNotIn("tools", payload)
                    seen.append(json.loads(payload["messages"][-1]["content"]))
                    return completion("Краткая выжимка.")

                client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
                with (
                    patch.dict(os.environ, {"ARTICLE_AGENT_MODEL": "test"}),
                    patch.object(mcp_server, "AsyncClient", return_value=client),
                    patch.object(mcp_server, "load_articles", return_value=articles),
                    patch.object(mcp_server, "save_summaries", partial(save_summaries, output=Path(output))),
                ):
                    result = await tool(*args)
                rows = json.loads(Path(str(result["path"])).read_text(encoding="utf-8"))
                self.assertEqual(result["count"], len(expected))
                self.assertEqual(seen, [{"title": a.title, "text": a.text} for a in expected])
                self.assertEqual(rows, [{"id": a.id, "title": a.title, "summary": "Краткая выжимка."} for a in expected])

    async def test_mcp_summarizer_does_not_save_an_empty_model_answer(self):
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: completion("")))
        with (
            patch.dict(os.environ, {"ARTICLE_AGENT_MODEL": "test"}),
            patch.object(mcp_server, "AsyncClient", return_value=client),
            patch.object(mcp_server, "save_summaries") as save,
        ):
            with self.assertRaisesRegex(ToolError, "пустую выжимку"):
                await mcp_server.summarize_selected_articles([{"id": "1"}])
        save.assert_not_called()
