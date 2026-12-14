# MCP-агент для суммаризации статей

Агент принимает запросы на естественном языке и сохраняет отдельную выжимку для каждой выбранной статьи. Исходный набор находится в `data/articles.json`.

## Архитектура

```mermaid
flowchart TD
    user([Пользователь]) -->|Запрос| cli["Агент в терминале<br/>run_agent.py"]
    cli -->|MCP · stdio| server["Локальный MCP-сервер"]
    cli -.->|Выбор инструмента| model["Языковая модель<br/>OpenAI-совместимый API"]

    server --> summary["Суммаризация статей<br/>summarize_all_articles<br/>summarize_selected_articles"]
    server --> stop(["stop_agent · Завершение сессии"])
    source[("data/articles.json")] --> summary
    summary -.->|Запрос выжимки| model
    summary --> output[("data/output/*.json")]

    classDef component stroke-width:2px;
    class cli,server,model component;
```

## Установка и запуск

Нужны Python 3.11 или новее в пределах версии 3, Poetry и модель с поддержкой вызова функций через OpenAI-совместимый API Chat Completions. Установите зависимости из корня проекта.

```powershell
poetry install
```

Для локальной Ollama выберите имя чат-модели из вывода `ollama list` и укажите его в `ARTICLE_AGENT_MODEL`. Например, со скачанной моделью Qwen3 4B запуск в PowerShell выглядит так.

```powershell
$env:ARTICLE_AGENT_MODEL = 'qwen3:4b'
poetry run python run_agent.py
```

| Переменная | Назначение |
| --- | --- |
| `ARTICLE_AGENT_MODEL` | Обязательное имя модели, известное провайдеру. |
| `ARTICLE_AGENT_BASE_URL` | Базовый URL API. По умолчанию `http://127.0.0.1:11434/v1`. |
| `ARTICLE_AGENT_API_KEY` | Ключ API для провайдера, который требует авторизацию. |
| `ARTICLE_AGENT_REASONING_EFFORT` | Необязательное значение `reasoning_effort`, если его поддерживает модель. |

Агент запускает дочерний MCP-сервер в том же окружении Poetry и подключается к нему по `stdio`. Текст выбранных статей передаётся настроенному провайдеру модели. Настройка локального API описана в [документации Ollama](https://docs.ollama.com/api/openai-compatibility).

## Запросы

- «Сделай выжимки по всем статьям» вызывает `summarize_all_articles`.
- «Суммаризируй статьи 2 и 4» или «Суммаризируй статью „Политика SLA службы технической поддержки“» вызывает `summarize_selected_articles`.
- «Заверши работу» вызывает `stop_agent`. Сессию также можно прервать через `Ctrl+C`.

Каждый успешный запрос суммаризации создаёт новый файл `data/output/summaries-<id>.json`. Корневой элемент файла — массив объектов с полями `id`, `title` и `summary`. Агент выводит путь и количество выжимок.

## Проверки

```powershell
poetry check
poetry run python -m unittest discover -s tests
```
