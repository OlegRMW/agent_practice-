from dataclasses import dataclass
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, ToolCall
from langgraph.graph import END, START, StateGraph
from mcp import ClientSession
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, TextContent, Tool

from .articles import SelectionError, validate_references
from .model import ChatModel, ModelError, answer_text
from .questions import answer_question, explicitly_selected, read_article_payload, user_turns


TOOLS = {"summarize_all_articles", "summarize_selected_articles", "read_articles", "stop_agent"}


@dataclass(frozen=True)
class TurnResult:
    reply: str
    stop: bool = False
    clarify: bool = False


class TurnState(TypedDict):
    messages: list[BaseMessage]
    answer: NotRequired[AIMessage]
    call: NotRequired[ToolCall]
    articles: NotRequired[list[dict[str, str]]]
    result: NotRequired[TurnResult]


def describe_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.inputSchema,
            },
        }
        for tool in tools
        if tool.name in TOOLS
    ]


def validate_call(state: TurnState) -> dict[str, Any]:
    message = state["answer"]
    if message.invalid_tool_calls:
        return {"result": TurnResult("Модель вернула непонятный вызов инструмента.")}
    calls = message.tool_calls
    if not calls:
        question = answer_text(message)
        reply = TurnResult(question, clarify=True) if question else TurnResult("Модель вернула пустой ответ.")
        return {"result": reply}
    if len(calls) != 1:
        return {"result": TurnResult("Уточните один запрос: все статьи, конкретные статьи или выход.", clarify=True)}

    call = calls[0]
    name = call["name"]
    arguments = call["args"]
    if name not in TOOLS:
        return {"result": TurnResult("Модель предложила неподдерживаемый инструмент или аргументы.")}
    if name in {"summarize_selected_articles", "read_articles"}:
        try:
            if set(arguments) != {"references"}:
                raise SelectionError("Укажите ID или полные заголовки нужных статей.")
            validate_references(arguments["references"])
        except SelectionError as error:
            return {"result": TurnResult(str(error), clarify=True)}
        if name == "read_articles" and not explicitly_selected(arguments["references"], user_turns(state["messages"])):
            return {"result": TurnResult("Укажите ID или полный заголовок статьи для ответа.", clarify=True)}
    elif arguments:
        return {"result": TurnResult("Этот инструмент вызывается без аргументов.")}
    return {"call": call}


def format_result(name: str, result: CallToolResult) -> TurnResult:
    if result.isError:
        message = " ".join(block.text for block in result.content if isinstance(block, TextContent))
        return TurnResult(message or "Ошибка при вызове MCP-инструмента.")

    data = result.structuredContent or {}
    if name == "stop_agent" and data.get("stop") is True:
        return TurnResult("Работа агента завершена.", stop=True)
    if name in {"summarize_selected_articles", "read_articles"} and data.get("status") == "selection_error":
        if isinstance(message := data.get("message"), str) and message:
            return TurnResult(message, clarify=True)
    if name != "stop_agent" and data.get("status") == "ok":
        path, count = data.get("path"), data.get("count")
        if isinstance(path, str) and type(count) is int:
            return TurnResult(f"Файл: {Path(path)}\nКоличество выжимок: {count}")
    return TurnResult("MCP-инструмент вернул ответ в неожиданном формате.")


def build_turn_graph(session: ClientSession, model: ChatModel, tools: list[dict[str, Any]]):
    bound_model = model.bind_tools(tools)

    async def ask_model(state: TurnState) -> dict[str, Any]:
        try:
            return {"answer": await model.complete(state["messages"], bound_model=bound_model)}
        except ModelError as error:
            return {"result": TurnResult(str(error))}

    async def call_tool(state: TurnState) -> dict[str, Any]:
        call = state["call"]
        try:
            response = await session.call_tool(call["name"], call["args"])
        except McpError as error:
            return {"result": TurnResult(str(error))}
        if call["name"] == "read_articles" and not response.isError:
            data = response.structuredContent or {}
            if data.get("status") == "ok":
                try:
                    return {"articles": read_article_payload(data.get("articles"))}
                except ModelError as error:
                    return {"result": TurnResult(str(error))}
        return {"result": format_result(call["name"], response)}

    async def answer_from_articles(state: TurnState) -> dict[str, TurnResult]:
        try:
            reply = await answer_question(model, user_turns(state["messages"]), state["articles"])
        except ModelError as error:
            reply = str(error)
        return {"result": TurnResult(reply)}

    graph = StateGraph(TurnState)
    graph.add_node("ask_model", ask_model)
    graph.add_node("validate_call", validate_call)
    graph.add_node("call_tool", call_tool)
    graph.add_node("answer_from_articles", answer_from_articles)
    graph.add_edge(START, "ask_model")
    graph.add_conditional_edges("ask_model", lambda state: "answer" in state, {True: "validate_call", False: END})
    graph.add_conditional_edges("validate_call", lambda state: "call" in state, {True: "call_tool", False: END})
    graph.add_conditional_edges("call_tool", lambda state: "articles" in state, {True: "answer_from_articles", False: END})
    graph.add_edge("answer_from_articles", END)
    return graph.compile()
