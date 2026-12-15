from httpx import AsyncClient
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from .articles import ArticleError, ArticleReference, SelectionError, load_articles, select_articles
from .model import ChatModel, ModelError, ModelSettings
from .summaries import save_summaries, summarize_articles


server = FastMCP("article-summarization", log_level="WARNING")


async def summarize(
    references: list[ArticleReference] | None = None,
) -> dict[str, str | int]:
    try:
        articles = load_articles()
        if references is not None:
            articles = select_articles(articles, references)
        settings = ModelSettings.from_env()
        async with AsyncClient() as client:
            model = ChatModel(client, settings)
            summaries = await summarize_articles(articles, model.summarize)
        return {"status": "ok", **save_summaries(summaries)}
    except SelectionError as error:
        return {"status": "selection_error", "message": str(error)}
    except (ArticleError, ModelError) as error:
        raise ToolError(str(error)) from error


@server.tool()
async def summarize_all_articles() -> dict[str, str | int]:
    """Суммаризировать все статьи. Выбрать только при явном запросе на весь набор."""
    return await summarize()


@server.tool()
async def summarize_selected_articles(
    references: list[ArticleReference],
) -> dict[str, str | int]:
    """Суммаризировать конкретные статьи. references — список объектов с одним строковым
    полем id или title в каждом. Пример: [{"id": "2"}, {"title": "Полный заголовок"}].
    """
    return await summarize(references)


@server.tool()
async def read_articles(references: list[ArticleReference]) -> dict[str, str | list[dict[str, str]]]:
    """Прочитать исходный текст явно выбранных статей для ответа на вопрос по содержанию.

    references — непустой список объектов с одним строковым id или полным title.
    Если пользователь не указал статью, сначала уточни её ID или заголовок.
    """
    try:
        articles = select_articles(load_articles(), references)
    except SelectionError as error:
        return {"status": "selection_error", "message": str(error)}
    except ArticleError as error:
        raise ToolError(str(error)) from error

    return {
        "status": "ok",
        "articles": [{"id": article.id, "title": article.title, "text": article.text} for article in articles],
    }


@server.tool()
async def stop_agent() -> dict[str, bool]:
    """Завершить сессию агента по явной просьбе пользователя."""
    return {"stop": True}


if __name__ == "__main__":
    server.run(transport="stdio")
