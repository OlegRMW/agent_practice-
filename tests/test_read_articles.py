import unittest
from unittest.mock import patch

from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import TextContent

from article_agent import mcp_server
from article_agent.articles import Article, ArticleError


class ReadArticlesTests(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_lists_and_reads_articles_without_model_or_output(self):
        first = Article("1", "Первая статья", "Первый абзац.\n\nВторой абзац.")
        second = Article("2", "Вторая статья", "**Исходный текст**")
        with (
            patch.object(mcp_server, "load_articles", return_value=[first, second]),
            patch.object(mcp_server, "ChatModel") as model,
            patch.object(mcp_server, "save_summaries") as save,
        ):
            async with create_connected_server_and_client_session(mcp_server.server) as session:
                tools = (await session.list_tools()).tools
                self.assertEqual({tool.name for tool in tools}, {
                    "summarize_all_articles", "summarize_selected_articles", "read_articles", "stop_agent",
                })
                one = await session.call_tool("read_articles", {"references": [{"id": "1"}]})
                many = await session.call_tool("read_articles", {"references": [
                    {"id": "2"}, {"title": "ПЕРВАЯ  СТАТЬЯ"}, {"title": "Вторая статья"},
                ]})
        model.assert_not_called()
        save.assert_not_called()
        self.assertFalse(one.isError)
        self.assertFalse(many.isError)
        first_record = {"id": "1", "title": first.title, "text": first.text}
        second_record = {"id": "2", "title": second.title, "text": second.text}
        self.assertEqual(one.structuredContent, {"status": "ok", "articles": [first_record]})
        self.assertEqual(many.structuredContent, {"status": "ok", "articles": [second_record, first_record]})

    async def test_mcp_reports_selection_errors_without_partial_articles(self):
        articles = [Article("1", "Заголовок", "Первый текст"), Article("2", "Заголовок", "Второй текст")]
        cases = [
            ([], "хотя бы одну статью"),
            ([{"id": "1"}, {"id": "99"}], "99"),
            ([{"id": "1"}, {"title": "Заголовок"}], "неоднозначен"),
        ]
        with patch.object(mcp_server, "load_articles", return_value=articles):
            async with create_connected_server_and_client_session(mcp_server.server) as session:
                for references, message in cases:
                    with self.subTest(references=references):
                        response = await session.call_tool("read_articles", {"references": references})
                        self.assertFalse(response.isError)
                        self.assertEqual(response.structuredContent["status"], "selection_error")
                        self.assertIn(message, response.structuredContent["message"])
                        self.assertNotIn("articles", response.structuredContent)

    async def test_mcp_reports_a_data_error(self):
        with patch.object(mcp_server, "load_articles", side_effect=ArticleError("Набор недоступен.")):
            async with create_connected_server_and_client_session(mcp_server.server) as session:
                response = await session.call_tool("read_articles", {"references": [{"id": "1"}]})
        self.assertTrue(response.isError)
        self.assertTrue(any("Набор недоступен" in item.text for item in response.content if isinstance(item, TextContent)))
