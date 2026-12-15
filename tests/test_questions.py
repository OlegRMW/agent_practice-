import io
import json
import unittest
from contextlib import redirect_stdout
from tempfile import TemporaryFile
from unittest.mock import AsyncMock, Mock, call, patch

from langchain_core.messages import AIMessage, HumanMessage
from mcp import ClientSession
from mcp.types import CallToolResult

import run_agent
from article_agent.dialog import build_turn_graph
from article_agent.model import ChatModel, ModelError


ARTICLE = {"id": "3", "title": "Политика SLA", "text": "Для P1 первый ответ — 15 минут."}


def read_call(references):
    return AIMessage("", tool_calls=[{"id": "read", "name": "read_articles", "args": {"references": references}}])


class QuestionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.session = AsyncMock(spec=ClientSession)
        self.session.call_tool.return_value = CallToolResult(
            content=[], structuredContent={"status": "ok", "articles": [ARTICLE]},
        )
        self.model = Mock(spec=ChatModel)
        self.graph = build_turn_graph(self.session, self.model, [])

    async def test_unstated_ids_do_not_execute_a_model_suggested_read(self):
        for question in ("Сколько времени отведено для P1?", "В какой статье написано про 1 рабочий день?"):
            with self.subTest(question=question):
                self.model.complete.return_value = read_call([{"id": "1"}])
                state = await self.graph.ainvoke({"messages": [HumanMessage(question)]})
                self.assertTrue(state["result"].clarify)
                self.session.call_tool.assert_not_awaited()

    async def test_read_accepts_explicit_ids_and_titles(self):
        for question, references in (
            ("Какой SLA для P1 в статье 3?", [{"id": "3"}]),
            ("Уточни сроки по статьям 1 и 3.", [{"id": "1"}, {"id": "3"}]),
            ("Уточни сроки по ID 1 и ID 3.", [{"id": "1"}, {"id": "3"}]),
            ("Что сказано про P1 в «Политика  SLA»?", [{"title": "политика SLA"}]),
        ):
            with self.subTest(question=question):
                self.model.complete.side_effect = [
                    read_call(references), AIMessage('{"answer":"15 минут","source_ids":[3]}'),
                ]
                self.session.call_tool.reset_mock()
                state = await self.graph.ainvoke({"messages": [HumanMessage(question)]})
                self.session.call_tool.assert_awaited_once_with("read_articles", {"references": references})
                self.assertIn('ID 3 «Политика SLA»', state["result"].reply)

    async def test_cli_preserves_the_original_question_through_selection_error(self):
        question = "Сколько времени отведено для первого ответа P1?"
        self.model.complete.side_effect = [
            read_call([{"id": "1"}]), read_call([{"id": "99"}]), read_call([{"id": "3"}]),
            AIMessage('{"answer":"15 минут.","source_ids":["3"]}'),
        ]
        self.session.call_tool.side_effect = [
            CallToolResult(content=[], structuredContent={"status": "selection_error", "message": "Статья 99 не найдена."}),
            self.session.call_tool.return_value,
        ]
        output = io.StringIO()
        with (
            TemporaryFile(mode="w+", encoding="utf-8") as source,
            patch.object(run_agent.sys, "stdin", source),
            patch.object(run_agent, "read_request", side_effect=[question, "99", "3", None]),
            redirect_stdout(output),
        ):
            await run_agent.interact(self.session, self.model, [])

        self.assertEqual(self.session.call_tool.await_args_list, [
            call("read_articles", {"references": [{"id": "99"}]}), call("read_articles", {"references": [{"id": "3"}]}),
        ])
        self.assertIn("Укажите ID или полный заголовок статьи", output.getvalue())
        self.assertIn("Статья 99 не найдена.", output.getvalue())
        self.assertIn("15 минут.", output.getvalue())
        model_call = self.model.complete.await_args_list[-1]
        self.assertEqual(model_call.kwargs, {})
        self.assertEqual(json.loads(model_call.args[0][-1].text), {
            "user_turns": [question, "99", "3"], "articles": [ARTICLE],
        })

    async def test_answer_errors_stay_in_the_question_branch(self):
        cases = (
            (AIMessage('{"answer":null,"source_ids":[]}'), "недостаточно сведений"),
            (AIMessage("некорректный JSON"), "в неожиданном формате"),
            (AIMessage('{"answer":"выдуманный ответ","source_ids":["99"]}'), "вне выбранных статей"),
            (ModelError("Провайдер недоступен."), "Провайдер недоступен"),
        )
        for answer, expected in cases:
            with self.subTest(expected=expected):
                self.model.complete.side_effect = [read_call([{"id": "3"}]), answer]
                self.session.call_tool.reset_mock()
                state = await self.graph.ainvoke({"messages": [HumanMessage("Какой SLA в статье 3?")]})
                self.assertIn(expected, state["result"].reply)
                self.assertFalse(state["result"].stop)
                self.session.call_tool.assert_awaited_once()

    async def test_invalid_read_result_does_not_reach_the_answer_model(self):
        self.model.complete.return_value = read_call([{"id": "3"}])
        self.session.call_tool.return_value = CallToolResult(
            content=[], structuredContent={"status": "ok", "articles": [{"id": "3", "text": ""}]},
        )
        state = await self.graph.ainvoke({"messages": [HumanMessage("Какой SLA в статье 3?")]})
        self.assertIn("неожиданную запись", state["result"].reply)
        self.model.complete.assert_awaited_once()
