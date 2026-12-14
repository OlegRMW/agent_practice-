import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "articles.json"
OUTPUT = ROOT / "data" / "output"
ArticleReference = dict[Literal["id", "title"], str]


class ArticleError(ValueError):
    """Ошибка исходных данных или обработки статьи."""


class SelectionError(ArticleError):
    """Не удалось определить статьи по запросу."""


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    text: str


def load_articles(source: Path = SOURCE) -> list[Article]:
    try:
        rows = json.loads(source.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ArticleError(f"Не удалось прочитать исходный набор {source.name}.") from error

    if not isinstance(rows, list) or not rows:
        raise ArticleError("Исходный набор должен содержать непустой список статей.")

    articles = []
    seen = set()
    fields = ("id", "title", "text")
    for position, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or any(
            not isinstance(row.get(field), str) or not row[field].strip() for field in fields
        ):
            raise ArticleError(f"Запись {position} должна содержать непустые id, title и text.")
        article = Article(*(row[field] for field in fields))
        if article.id in seen:
            raise ArticleError(f"В исходном наборе повторяется ID {article.id}.")
        seen.add(article.id)
        articles.append(article)
    return articles


def validate_references(references: object) -> None:
    if not isinstance(references, list) or not references:
        raise SelectionError("Укажите хотя бы одну статью по ID или полному заголовку.")
    for reference in references:
        if not isinstance(reference, dict) or len(reference) != 1:
            raise SelectionError("Для каждой статьи укажите ID или полный заголовок.")
        field, value = next(iter(reference.items()))
        if field not in ("id", "title") or not isinstance(value, str) or not value.strip():
            raise SelectionError("Ссылка на статью должна содержать непустой ID или заголовок.")


def normalize_title(title: str) -> str:
    return " ".join(title.casefold().split())


def select_articles(
    articles: list[Article], references: list[ArticleReference]
) -> list[Article]:
    validate_references(references)
    by_id = {article.id: article for article in articles}
    by_title: dict[str, list[Article]] = {}
    for article in articles:
        by_title.setdefault(normalize_title(article.title), []).append(article)

    selected = {}
    problems = []
    for reference in references:
        if "id" in reference:
            value = reference["id"]
            article = by_id.get(value)
            matches = [article] if article is not None else []
        else:
            value = reference["title"]
            matches = by_title.get(normalize_title(value), [])

        if len(matches) == 1:
            selected[matches[0].id] = matches[0]
        elif matches:
            ids = ", ".join(article.id for article in matches)
            problems.append(f"Заголовок «{value}» неоднозначен. Подходящие ID: {ids}.")
        else:
            problems.append(f"Статья «{value}» не найдена.")

    if problems:
        raise SelectionError(" ".join(problems) + " Уточните выбор статей.")
    return list(selected.values())
