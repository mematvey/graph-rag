"""Схемы входных файлов оценки: SearchResult поиска и журнал генерации"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from graph_rag.evaluation.files import read_jsonl

SEARCH_SCHEMA_VERSION = 1
GENERATION_SCHEMA_VERSION = 1


class HitRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str = Field(min_length=1)
    score: float


class ContextRow(BaseModel):
    model_config = ConfigDict(extra="ignore")
    kind: Literal["document", "triplet"] = "document"
    chunk_id: str | None = None
    doc_id: str = Field(min_length=1)
    url: str | None = None
    title: str | None = None
    published_at: str | None = None
    start: int | None = None
    end: int | None = None
    source: str | None = None
    relation: str | None = None
    target: str | None = None
    legacy_chunk_id: str | None = None
    qualifiers: list[dict[str, object]] = Field(default_factory=list)


class PathEdgeRow(BaseModel):
    model_config = ConfigDict(extra="ignore")
    source: str
    target: str
    relation: str
    doc_id: str
    legacy_chunk_id: str | None = None
    qualifiers: list[dict[str, object]] = Field(default_factory=list)


class GraphPathRow(BaseModel):
    model_config = ConfigDict(extra="ignore")
    nodes: list[str]
    labels: list[str]
    relations: list[str]
    doc_ids: list[str]
    edges: list[PathEdgeRow]
    score: float


class SearchRow(BaseModel):
    """Поля результата поиска, которые нужны оценке и генерации"""

    model_config = ConfigDict(extra="ignore")
    schema_version: int
    query_id: str = Field(min_length=1)
    query: str
    method: str
    config_id: str
    hits: list[HitRow]
    context: list[ContextRow]
    context_text: str
    context_mode: Literal["passages", "triplets"] = "passages"
    graph_paths: list[GraphPathRow]
    context_tokens_estimate: int = Field(ge=0)
    confidence: float
    abstain: bool
    latency_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_context(self) -> SearchRow:
        triplet_docs = {part.doc_id for part in self.context if part.kind == "triplet"}
        if self.context_mode == "triplets" or triplet_docs:
            for part in self.context:
                if part.kind == "triplet" and not (part.source and part.relation and part.target):
                    raise ValueError("Triplet context requires source, relation and target")
                if part.doc_id not in triplet_docs:
                    raise ValueError("Triplet context document has no evidence triplets")
                if part.start is not None or part.end is not None:
                    raise ValueError("Triplet context must not claim passage offsets")
        else:
            for part in self.context:
                if (
                    not part.chunk_id
                    or part.start is None
                    or part.end is None
                    or not 0 <= part.start < part.end
                ):
                    raise ValueError("Passage context requires chunk ID and valid offsets")

        return self


class AttemptRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: str
    http_status: int | None
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    retry_after_s: float | None = None
    error: str | None = None


class GenerationRow(BaseModel):
    """Одна запись ответа; при resume действует последняя запись вопроса"""

    model_config = ConfigDict(extra="forbid")
    schema_version: int = GENERATION_SCHEMA_VERSION
    query_id: str = Field(min_length=1)
    method: str
    config_id: str
    cache_key: str
    prompt_version: str
    model: str
    llm_prompt_tokens: int
    llm_completion_tokens: int
    llm_total_tokens: int
    llm_calls: int
    usage_unknown_calls: int
    usage_complete: bool
    answer: str | None
    raw_answer: str | None
    abstain: bool
    abstain_reason: str | None
    cited_doc_ids: list[str]
    latency_ms: float
    wait_s: float
    error: str | None
    finish_reason: str | None
    reasoning_detected: bool
    context_tokens_estimate: int
    prompt_tokens_estimate: int
    attempts: list[AttemptRow]


def _validate_lines[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    rows: list[T] = []
    for number, row in enumerate(read_jsonl(path), start=1):
        try:
            rows.append(model.model_validate(row))
        except ValidationError as exc:
            raise ValueError(f"{path}:{number}: {exc.errors()[0]['msg']}") from exc
    return rows


def load_search_results(path: Path) -> list[SearchRow]:
    rows = _validate_lines(path, SearchRow)
    if not rows:
        raise ValueError(f"{path}: no search results")
    return rows


def load_generation_log(path: Path) -> list[GenerationRow]:
    return _validate_lines(path, GenerationRow)


def latest_records(records: Sequence[GenerationRow]) -> dict[str, GenerationRow]:
    """Последняя запись каждого вопроса в порядке первого появления"""
    latest: dict[str, GenerationRow] = {}
    for record in records:
        latest[record.query_id] = record
    order = list(dict.fromkeys(record.query_id for record in records))
    return {query_id: latest[query_id] for query_id in order}


def single_configuration(rows: Sequence[SearchRow | GenerationRow], path: Path) -> tuple[str, str]:
    configs = Counter((row.config_id, row.method) for row in rows)
    if len(configs) != 1:
        raise ValueError(f"{path}: expected one config_id/method, found {sorted(configs)}")
    return next(iter(configs))
