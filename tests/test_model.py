import unittest

import httpx

from article_agent.articles import Article
from article_agent.model import ChatModel, ModelError, ModelSettings, answer_text


class ModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_summary_retries_an_incorrect_number_and_discards_reasoning(self):
        replies = iter(
            [
                "Reasoning before tag</think>Лимит составляет 16 евро.",
                "<think>Reasoning</think>Лимит составляет 160 евро.",
            ]
        )

        def respond(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": next(replies)}}]})

        article = Article("1", "Лимиты", "Лимит составляет 160 евро за ночь.")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            summary = await ChatModel(client, ModelSettings("test")).summarize(article)

        self.assertEqual(summary, "Лимит составляет 160 евро.")

    async def test_summary_rejects_numbers_absent_from_the_source(self):
        def respond(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": "Лимит 50 евро."}}]})

        article = Article("1", "Лимиты", "Лимит составляет 160 евро за ночь.")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with self.assertRaises(ModelError):
                await ChatModel(client, ModelSettings("test")).summarize(article)

    def test_incomplete_reasoning_is_not_returned_to_the_user(self):
        self.assertEqual(answer_text({"content": "<think>Reasoning"}), "")
