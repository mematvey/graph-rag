# Graph RAG

Python-пакет для проекта Graph RAG. Сейчас репозиторий содержит базовый каркас.

## Установка

Требуются Python 3.12+ и [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
uv run pytest
```

Для эмбеддингов на sentence-transformers установите дополнительную группу: `uv sync --group embeddings`. Настройки модельного API приведены в `.env.example`. Порядок разработки описан в [CONTRIBUTING.md](docs/CONTRIBUTING.md).
