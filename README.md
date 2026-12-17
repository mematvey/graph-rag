# Graph RAG

Исследование поиска на корпусе MultiHopRAG. Сравниваем векторный RAG, поиск по графу и гибридный подход по качеству поиска и расходу токенов

Сейчас реализован индексатор корпуса и графа знаний

## Установка

Требуются Python 3.12+ и [uv](https://docs.astral.sh/uv/)

```powershell
uv sync
uv run pytest
```

Для локальных эмбеддингов установите дополнительную группу

```powershell
uv sync --group embeddings
```

CI запускает pre-commit, Ruff, проверку типов, тесты и сборку для PR в `deploy` и `main`, а также при изменениях в этих ветках

## Индексация

```powershell
uv run python -m graph_rag.indexing.cli download --output-dir data/raw
uv run python -m graph_rag.indexing.cli build --corpus data/raw/corpus.json --markup-dir graph-markup --output-dir data/index
uv run python -m graph_rag.indexing.cli inspect --index-dir data/index --entity Amazon --limit 12
```

Форматы данных и результаты проверки описаны в [документации индексатора](docs/indexing.md)

Настройки модельного API находятся в `.env.example`. Правила разработки описаны в [CONTRIBUTING.md](docs/CONTRIBUTING.md)
