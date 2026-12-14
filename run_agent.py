import asyncio
import json
import os
import sys
from pathlib import Path
from threading import Thread
from typing import Any, TextIO

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, TextContent, Tool

from article_agent.articles import ROOT, SelectionError, validate_references
from article_agent.model import ChatModel, ModelError, ModelSettings, answer_text


INSTRUCTIONS = (
    "Управляй агентом суммаризации. Выбери один инструмент по явной просьбе пользователя. "
    "Суммаризируй весь набор только если пользователь явно просит обработать все статьи. "
    "Для конкретных статей передай references: список объектов с одним строковым id "
    "или полным title в каждом. Пример: статьи 2 и 4 — "
    '[{"id":"2"},{"id":"4"}]. '
    "Если объём не указан, спроси, нужны все статьи или конкретные. "
    "Если статью нельзя указать по ID или полному заголовку, попроси уточнить. "
    "Учитывай предыдущий запрос при ответе пользователя на уточнение. "
    "По явной просьбе завершить работу вызови stop_agent. "
    "Для уточнения ответь коротким вопросом по-русски без вызова инструмента."
)
TOOLS = {"summarize_all_articles", "summarize_selected_articles", "stop_agent"}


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


def parse_call(calls: object) -> tuple[str, dict[str, Any]]:
    if not isinstance(calls, list) or len(calls) != 1:
        raise SelectionError("Уточните один запрос: все статьи, конкретные статьи или выход.")
    try:
        function = calls[0]["function"]
        name = function["name"]
        arguments = json.loads(function["arguments"])
    except (ValueError, KeyError, TypeError) as error:
        raise ModelError("Модель вернула непонятный вызов инструмента.") from error
    if not isinstance(name, str) or name not in TOOLS or not isinstance(arguments, dict):
        raise ModelError("Модель предложила неподдерживаемый инструмент или аргументы.")
    if name == "summarize_selected_articles":
        if set(arguments) != {"references"}:
            raise SelectionError("Укажите ID или полные заголовки нужных статей.")
        validate_references(arguments["references"])
    elif arguments:
        raise ModelError("Этот инструмент вызывается без аргументов.")
    return name, arguments


def format_result(name: str, result: CallToolResult) -> tuple[str, bool, bool]:
    if result.isError:
        message = " ".join(block.text for block in result.content if isinstance(block, TextContent))
        return message or "Ошибка при вызове MCP-инструмента.", False, False

    data = result.structuredContent or {}
    if name == "stop_agent" and data.get("stop") is True:
        return "Работа агента завершена.", True, False
    if name == "summarize_selected_articles" and data.get("status") == "selection_error":
        return str(data["message"]), False, True
    if name != "stop_agent" and data.get("status") == "ok":
        path = Path(data["path"])
        return f"Файл: {path}\nКоличество выжимок: {data['count']}", False, False
    return "MCP-инструмент вернул ответ в неожиданном формате.", False, False


async def read_request(source: TextIO) -> str | None:
    loop = asyncio.get_running_loop()
    answer: asyncio.Future[str | None] = loop.create_future()

    def deliver(value: str | None) -> None:
        if not answer.done():
            answer.set_result(value)

    def read() -> None:
        try:
            value = source.readline() or None
        except (EOFError, OSError):
            value = None
        try:
            loop.call_soon_threadsafe(deliver, value)
        except RuntimeError:
            pass

    print("Запрос: ", end="", flush=True)
    Thread(target=read, daemon=True).start()
    return await answer


async def interact(
    session: ClientSession, model: ChatModel, tools: list[dict[str, Any]]
) -> None:
    # Отдельный буфер защищает sys.stdin от блокировки при прерывании чтения.
    source = open(
        sys.stdin.fileno(), encoding=sys.stdin.encoding, errors=sys.stdin.errors, closefd=False
    )
    conversation = [{"role": "system", "content": INSTRUCTIONS}]
    while True:
        request = await read_request(source)
        if request is None:
            break
        if not request.strip():
            continue
        conversation.append({"role": "user", "content": request.strip()})

        try:
            message = await model.complete(conversation, tools=tools)
            calls = message.get("tool_calls")
            if not calls:
                question = answer_text(message)
                if not question:
                    raise ModelError("Модель вернула пустой ответ.")
                reply, stop, clarify = question, False, True
            else:
                name, arguments = parse_call(calls)
                reply, stop, clarify = format_result(name, await session.call_tool(name, arguments))
        except SelectionError as error:
            reply, stop, clarify = str(error), False, True
        except (ModelError, McpError) as error:
            reply, stop, clarify = str(error), False, False

        print(reply, flush=True)
        if stop:
            break
        if clarify:
            conversation.append({"role": "assistant", "content": reply})
        else:
            del conversation[1:]
    source.close()


async def run_session() -> None:
    settings = ModelSettings.from_env()
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "article_agent.mcp_server"],
        cwd=ROOT,
        env=dict(os.environ),
    )
    async with httpx.AsyncClient(timeout=180) as client:
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                async with asyncio.timeout(15):
                    await session.initialize()
                    tools = describe_tools((await session.list_tools()).tools)
                if {tool["function"]["name"] for tool in tools} != TOOLS:
                    raise RuntimeError("MCP-сервер не предоставил все три инструмента.")
                print("Агент готов. Введите запрос или нажмите Ctrl+C для выхода.", flush=True)
                await interact(session, ChatModel(client, settings), tools)


async def keep_windows_signal_responsive() -> None:
    # Без таймера Windows Proactor может ждать ввода или ответа IPC после SIGINT.
    while True:
        await asyncio.sleep(0.2)


async def run() -> None:
    wake_up = (
        asyncio.create_task(keep_windows_signal_responsive()) if sys.platform == "win32" else None
    )
    try:
        await run_session()
    finally:
        if wake_up is not None:
            wake_up.cancel()


def main() -> int:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("\nРабота агента прервана.", flush=True)
        return 130
    except Exception as error:
        while isinstance(error, BaseExceptionGroup):
            error = error.exceptions[0]
        detail = str(error) or type(error).__name__
        print(f"Не удалось запустить или продолжить сессию: {detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
