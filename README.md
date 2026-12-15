# MCP-агент для суммаризации статей

Агент отвечает на вопросы по выбранным статьям и сохраняет отдельные выжимки по запросу на суммаризацию. Исходный набор находится в `data/articles.json`.

## Архитектура

```mermaid
flowchart TD
    user([Пользователь]) -->|Запрос| cli["Агент в терминале<br/>run_agent.py"]
    cli --> turn["Ход диалога<br/>LangGraph"]
    turn -->|Выбор инструмента и ответ по тексту| chat["Адаптер модели<br/>LangChain · ChatOpenAI"]
    turn <-->|MCP · stdio| server["Локальный MCP-сервер"]
    turn -->|Ответ или уточнение| cli
    chat --> model["Языковая модель<br/>OpenAI-совместимый API"]

    server --> summary["Суммаризация статей<br/>summarize_all_articles<br/>summarize_selected_articles"]
    server --> reader["Чтение исходных текстов<br/>read_articles"]
    server --> stop(["stop_agent · Завершение сессии"])
    source[("data/articles.json")] --> summary
    source --> reader
    summary -->|Запрос выжимки| chat
    summary --> output[("data/output/*.json")]

    classDef component stroke-width:2px;
    class cli,turn,server,chat,model component;
```

## MCP-инструменты

- `read_articles` — возвращает полный текст выбранных по ID или заголовку статей для ответа на вопрос пользователя.
- `summarize_all_articles` — создаёт по одной выжимке для каждой статьи и сохраняет их в одном JSON-файле.
- `summarize_selected_articles` — создаёт выжимки только для статей, выбранных по ID или заголовку, и сохраняет их в одном JSON-файле.
- `stop_agent` — завершает интерактивную сессию по просьбе пользователя.

## Установка и запуск

Нужны Python 3.11 или новее в пределах версии 3, Poetry и модель с поддержкой вызова функций через OpenAI-совместимый API Chat Completions. Установите зависимости из корня проекта.

```powershell
poetry install
```

Для локальной Ollama скопируйте точное имя чат-модели из столбца `NAME` в выводе `ollama list`. Например, если там указано `hf.co/ggml-org/Qwen3-4B-GGUF:Q4_K_M`, запустите агент в PowerShell так.

```powershell
$env:ARTICLE_AGENT_BASE_URL = 'http://127.0.0.1:11434/v1'
$env:ARTICLE_AGENT_MODEL = 'hf.co/ggml-org/Qwen3-4B-GGUF:Q4_K_M'
poetry run python run_agent.py
```

| Переменная | Назначение |
| --- | --- |
| `ARTICLE_AGENT_MODEL` | Обязательное имя модели, известное провайдеру. |
| `ARTICLE_AGENT_BASE_URL` | Базовый URL API. По умолчанию `http://127.0.0.1:11434/v1`. |
| `ARTICLE_AGENT_API_KEY` | Ключ API для провайдера, который требует авторизацию. |
| `ARTICLE_AGENT_REASONING_EFFORT` | Необязательное значение `reasoning_effort`, если его поддерживает модель. |

Агент запускает дочерний MCP-сервер в том же окружении Poetry и подключается к нему по `stdio`. CLI и MCP-сервер обращаются к Chat Completions через адаптер LangChain `ChatOpenAI`. Для локальной Ollama `ARTICLE_AGENT_API_KEY` можно оставить пустой. Текст выбранных статей передаётся настроенному провайдеру модели. [Документация Ollama](https://docs.ollama.com/api/openai-compatibility)

## Запросы

- «Какое целевое время первого ответа для P1 в статье с ID 3?» читает исходный текст статьи и выводит ответ с названием и ID источника в терминале.
- «При каких условиях можно купить билет вне экономкласса?» просит ID или полный заголовок статьи. После уточнения «Статья с ID 1» агент отвечает на исходный вопрос.
- «Сделай выжимки по всем статьям» вызывает `summarize_all_articles`.
- «Суммаризируй статьи 2 и 4» или «Суммаризируй статью „Политика SLA службы технической поддержки“» вызывает `summarize_selected_articles`.
- «Заверши работу» вызывает `stop_agent`. Сессию также можно прервать через `Ctrl+C`.

Ответы на вопросы выводятся в терминал. Если в выбранных статьях недостаточно сведений, агент сообщает об этом. Каждый успешный запрос суммаризации создаёт новый файл `data/output/summaries-<id>.json` с массивом объектов `id`, `title` и `summary`. Агент выводит путь и количество выжимок.

## Проверки

```powershell
poetry check
poetry run python -m unittest discover -s tests
```
