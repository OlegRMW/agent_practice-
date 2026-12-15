import io
import json
import unittest
from contextlib import redirect_stdout
from tempfile import TemporaryFile
from unittest.mock import AsyncMock, Mock, patch

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from mcp import ClientSession
from mcp.types import CallToolResult, Tool

import run_agent
from article_agent.dialog import build_turn_graph, describe_tools
from article_agent.model import ChatModel, ModelError, ModelSettings


class DialogTests(unittest.IsolatedAsyncioTestCase):
    async def test_graph_binds_mcp_schemas_and_executes_one_call(self):
        names = ("summarize_all_articles", "summarize_selected_articles", "stop_agent")
        tools = describe_tools([
            Tool(name=name, description=f"Описание {name}", inputSchema={"type": "object", "properties": {}})
            for name in (*names, "other")
        ])
        cases = (
            (names[0], {}, {"status": "ok", "path": "test.json", "count": 10}),
            (names[1], {"references": [{"id": "2"}]}, {"status": "ok", "path": "test.json", "count": 1}),
            (names[2], {}, {"stop": True}),
        )
        for name, args, data in cases:
            with self.subTest(tool=name):
                requests = []

                def respond(request):
                    requests.append(json.loads(request.content))
                    return httpx.Response(200, json={
                        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                            "role": "assistant", "content": None, "tool_calls": [{
                                "id": "call1", "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)},
                            }],
                        }}],
                    })

                session = AsyncMock(spec=ClientSession)
                session.call_tool.return_value = CallToolResult(content=[], structuredContent=data)
                async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
                    graph = build_turn_graph(session, ChatModel(http, ModelSettings("test")), tools)
                    result = (await graph.ainvoke({"messages": [HumanMessage("Запрос")]}))["result"]
                self.assertEqual(len(requests), 1)
                self.assertEqual(requests[0]["tools"], tools)
                session.call_tool.assert_awaited_once_with(name, args)
                self.assertEqual(result.stop, name == "stop_agent")
                self.assertFalse(result.clarify)

    async def test_invalid_or_multiple_calls_do_not_reach_mcp(self):
        all_articles = {"name": "summarize_all_articles", "args": {}, "id": "call1"}
        invalid = {"name": "summarize_selected_articles", "args": "{", "id": "bad", "error": "JSON"}
        cases = (
            AIMessage("", tool_calls=[all_articles, {"name": "stop_agent", "args": {}, "id": "call2"}]),
            AIMessage("", tool_calls=[{"name": "other", "args": {}, "id": "call1"}]),
            AIMessage("", tool_calls=[{"name": "summarize_selected_articles", "args": {"references": []}, "id": "call1"}]),
            AIMessage("", tool_calls=[all_articles], invalid_tool_calls=[invalid]),
        )
        for message in cases:
            with self.subTest(message=message):
                session = AsyncMock(spec=ClientSession)
                model = Mock(spec=ChatModel)
                model.complete.return_value = message
                graph = build_turn_graph(session, model, [])
                result = (await graph.ainvoke({"messages": [HumanMessage("Запрос")]}))["result"]
                self.assertTrue(result.reply)
                session.call_tool.assert_not_awaited()

    async def test_cli_retains_only_pending_clarification(self):
        def select(reference):
            return AIMessage("", tool_calls=[{
                "id": "call1", "name": "summarize_selected_articles", "args": {"references": [reference]},
            }])

        model = Mock(spec=ChatModel)
        model.complete.side_effect = [
            AIMessage("Какие статьи?"), select({"title": "Неизвестный заголовок"}), select({"id": "2"}),
            AIMessage("Какие статьи?"), ModelError("Модель недоступна."), select({"id": "4"}),
        ]
        session = AsyncMock(spec=ClientSession)
        saved = CallToolResult(content=[], structuredContent={"status": "ok", "path": "test.json", "count": 1})
        session.call_tool.side_effect = [
            CallToolResult(content=[], structuredContent={"status": "selection_error", "message": "Уточните заголовок."}),
            saved, saved,
        ]
        requests = ["Сделай summary", "Неизвестный заголовок", "Статья 2", "Сделай summary", "Статья 3", "Статья 4", None]
        output = io.StringIO()
        with (
            TemporaryFile(mode="w+", encoding="utf-8") as source,
            patch.object(run_agent.sys, "stdin", source),
            patch.object(run_agent, "read_request", side_effect=requests),
            redirect_stdout(output),
        ):
            await run_agent.interact(session, model, [])
        messages = [[m.content for m in call.args[0][1:]] for call in model.complete.await_args_list]
        self.assertEqual(messages[2], [
            "Сделай summary", "Какие статьи?", "Неизвестный заголовок", "Уточните заголовок.", "Статья 2",
        ])
        self.assertEqual(messages[3], ["Сделай summary"])
        self.assertEqual(messages[5], ["Статья 4"])
        self.assertEqual(output.getvalue().count("Файл: test.json\nКоличество выжимок: 1"), 2)
        self.assertIn("Модель недоступна.", output.getvalue())

    async def test_cli_stops_without_reading_another_line(self):
        model = Mock(spec=ChatModel)
        model.complete.return_value = AIMessage("", tool_calls=[{"id": "call1", "name": "stop_agent", "args": {}}])
        session = AsyncMock(spec=ClientSession)
        session.call_tool.return_value = CallToolResult(content=[], structuredContent={"stop": True})
        output = io.StringIO()
        with (
            TemporaryFile(mode="w+", encoding="utf-8") as source,
            patch.object(run_agent.sys, "stdin", source),
            patch.object(run_agent, "read_request", return_value="Заверши работу") as read,
            redirect_stdout(output),
        ):
            await run_agent.interact(session, model, [])
        read.assert_awaited_once()
        session.call_tool.assert_awaited_once_with("stop_agent", {})
        self.assertIn("Работа агента завершена.", output.getvalue())
