import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict
from uuid import uuid4

from .articles import OUTPUT, Article, ArticleError
from .model import ModelError


class Summary(TypedDict):
    id: str
    title: str
    summary: str


class SavedSummaries(TypedDict):
    path: str
    count: int


async def summarize_articles(
    articles: list[Article], summarize: Callable[[Article], Awaitable[str]]
) -> list[Summary]:
    summaries = []
    for article in articles:
        try:
            summary = await summarize(article)
            if not isinstance(summary, str) or not summary.strip():
                raise ModelError("Модель вернула пустую выжимку.")
        except ModelError as error:
            raise ArticleError(f"Не удалось суммаризировать статью {article.id}. {error}") from error
        summaries.append(Summary(id=article.id, title=article.title, summary=summary.strip()))
    return summaries


def save_summaries(summaries: list[Summary], output: Path = OUTPUT) -> SavedSummaries:
    destination = output / f"summaries-{uuid4().hex}.json"
    temporary_path = None
    try:
        output.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=output, prefix=".summaries-", suffix=".tmp", mode="w", encoding="utf-8",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(summaries, file, ensure_ascii=False, indent=2)
            file.write("\n")
        temporary_path.replace(destination)
    except OSError as error:
        raise ArticleError(f"Не удалось сохранить выжимки в {output}.") from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return SavedSummaries(path=str(destination), count=len(summaries))
