import asyncio
import os
import sys
from threading import Thread
from typing import Any, TextIO

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from article_agent.articles import ROOT
from article_agent.dialog import TOOLS, build_turn_graph, describe_tools
from article_agent.model import ChatModel, ModelSettings


INSTRUCTIONS = (
    "Управляй агентом для работы со статьями. Выбери один инструмент по просьбе пользователя. "
    "Суммаризируй весь набор только если пользователь явно просит обработать все статьи. "
    "Для конкретных статей передай references: список объектов с одним строковым id "
    "или полным title в каждом. Пример: статьи 2 и 4 — "
    '[{"id":"2"},{"id":"4"}]. '
    "Если объём суммаризации не указан, спроси, нужны все статьи или конкретные. "
    "Если статью нельзя указать по ID или полному заголовку, попроси уточнить. "
    "Для вопросов о конкретных фактах или условиях в статьях вызови read_articles "
    "с явно указанными пользователем ID или полными заголовками. "
    "Передавай все статьи, которые пользователь выбрал для ответа. "
    'Пример: «Какой срок ответа в статье с ID 3?» — read_articles с references: [{"id":"3"}]. '
    "Если вопрос по содержанию задан без ссылки на статью, ответь ровно: "
    "«Укажите ID или полный заголовок статьи для ответа.» "
    "Когда пользователь уточнит статью, выбери read_articles для исходного вопроса. "
    "Учитывай предыдущий запрос при ответе пользователя на уточнение. "
    "По явной просьбе завершить работу вызови stop_agent. "
    "Для уточнения ответь коротким вопросом по-русски без вызова инструмента."
)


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
    graph = build_turn_graph(session, model, tools)
    # Отдельный буфер защищает sys.stdin от блокировки при прерывании чтения.
    source = open(
        sys.stdin.fileno(), encoding=sys.stdin.encoding, errors=sys.stdin.errors, closefd=False
    )
    instructions = SystemMessage(INSTRUCTIONS)
    clarification: list[BaseMessage] = []
    while True:
        request = await read_request(source)
        if request is None:
            break
        if not request.strip():
            continue
        message = HumanMessage(request.strip())
        state = await graph.ainvoke({"messages": [instructions, *clarification, message]})
        result = state["result"]
        print(result.reply, flush=True)
        if result.stop:
            break
        if result.clarify:
            clarification.extend([message, AIMessage(result.reply)])
        else:
            clarification.clear()
    source.close()


async def run_session() -> None:
    settings = ModelSettings.from_env()
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "article_agent.mcp_server"],
        cwd=ROOT,
        env=dict(os.environ),
    )
    async with httpx.AsyncClient() as client:
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                async with asyncio.timeout(15):
                    await session.initialize()
                    tools = describe_tools((await session.list_tools()).tools)
                if {tool["function"]["name"] for tool in tools} != TOOLS:
                    raise RuntimeError("MCP-сервер не предоставил все необходимые инструменты.")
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
