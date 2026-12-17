"""Живая демонстрация: новый поиск, графовые пути, ответ модели и фактический usage"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

from graph_rag.evaluation.contracts import GenerationRow, GraphPathRow, PathEdgeRow, SearchRow
from graph_rag.evaluation.datasets import (
    DocumentRef,
    GoldRecord,
    load_documents,
    load_gold,
    load_queries,
)
from graph_rag.evaluation.files import read_json, to_json
from graph_rag.evaluation.generation import GenerationParams, generate_answer
from graph_rag.evaluation.llm import LLMClient, load_settings

RULE = "=" * 78


def _qualifiers(edge: PathEdgeRow) -> str:
    parts = [
        f"{item.get('relation')}={item.get('object')}"
        for item in edge.qualifiers
        if item.get("relation") and item.get("object")
    ]
    return f"; {', '.join(parts)}" if parts else ""


def format_path(path: GraphPathRow) -> list[str]:
    """Шаги в порядке обхода; стрелка показывает исходное направление факта"""
    labels = dict(zip(path.nodes, path.labels, strict=False))
    lines: list[str] = []
    for step, edge in enumerate(path.edges):
        if step + 1 < len(path.nodes):
            left, right = path.nodes[step], path.nodes[step + 1]
        else:
            left, right = edge.source, edge.target
        legacy = f"; legacy {edge.legacy_chunk_id}" if edge.legacy_chunk_id else ""
        detail = f"{edge.relation}; {edge.doc_id}{legacy}{_qualifiers(edge)}"
        left_label = labels.get(left, left)
        right_label = labels.get(right, right)
        if edge.source == left:
            lines.append(f"{left_label} —[{detail}]→ {right_label}")
        else:
            lines.append(f"{left_label} ←[{detail}]— {right_label}")
    return lines


def render_search(
    search: SearchRow,
    documents: Mapping[str, DocumentRef],
    gold: GoldRecord | None,
    *,
    max_hits: int = 5,
    max_paths: int = 3,
) -> list[str]:
    gold_ids = set(gold.gold_doc_ids) if gold else set()
    lines = [
        f"search: {search.method}/{search.config_id}; {search.latency_ms:.0f} ms; "
        f"confidence {search.confidence:.3f}; abstain={search.abstain}; "
        f"context ≈{search.context_tokens_estimate} tokens (estimate)",
        "top articles:",
    ]
    for rank, hit in enumerate(search.hits[:max_hits], start=1):
        document = documents.get(hit.doc_id)
        mark = " [gold]" if hit.doc_id in gold_ids else ""
        title = document.title if document else "?"
        url = document.url if document else "?"
        lines.append(f"  {rank}. {hit.doc_id}{mark} {title}")
        lines.append(f"     {url}")
    context_docs = list(dict.fromkeys(part.doc_id for part in search.context))
    lines.append(f"context articles: {', '.join(context_docs) or '—'}")
    if search.graph_paths:
        lines.append("graph paths:")
        for path in search.graph_paths[:max_paths]:
            lines.extend(f"  {line}" for line in format_path(path))
            lines.append(f"  (score {path.score:.3f}; sources {', '.join(path.doc_ids)})")
    return lines


def render_answer(record: GenerationRow, documents: Mapping[str, DocumentRef]) -> list[str]:
    if record.error is not None:
        return [f"LLM error: {record.error}"]
    lines = [f"answer: {record.answer}"]
    if record.abstain_reason in ("retrieval", "empty_context"):
        lines.append("abstain before the API call: 0 requests, 0 tokens")
    for doc_id in record.cited_doc_ids:
        document = documents.get(doc_id)
        lines.append(f"  source {doc_id}: {document.url if document else 'not in the index'}")
    lines.append(
        f"usage (API): prompt {record.llm_prompt_tokens}, completion "
        f"{record.llm_completion_tokens}, total {record.llm_total_tokens}; requests "
        f"{record.llm_calls}; unknown-usage requests {record.usage_unknown_calls}; "
        f"latency {record.latency_ms:.0f} ms"
    )
    if record.reasoning_detected:
        lines.append("note: the model returned reasoning text despite enable_thinking=false")
    return lines


def load_demo_questions(path: Path) -> list[dict[str, str]]:
    data = read_json(path)
    questions = data.get("questions") if isinstance(data, dict) else None
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"{path}: expected a non-empty questions list")
    return [
        {"query_id": str(item["query_id"]), "question_type": str(item.get("question_type", ""))}
        for item in questions
        if isinstance(item, dict) and "query_id" in item
    ]


def run_demo(
    index_dir: Path,
    retrieval_dir: Path,
    queries_path: Path,
    sample_path: Path,
    config_ids: Sequence[str],
    *,
    env_file: Path | None = None,
    offline: bool = False,
    gold_path: Path | None = None,
    log_path: Path | None = None,
    out: TextIO = sys.stdout,
) -> None:
    """Заново выполнить поиск и генерацию для демонстрационных вопросов"""
    from graph_rag.retrieval import SearchConfig, SearchEngine

    def say(line: str = "") -> None:
        print(line, file=out, flush=True)

    questions = load_demo_questions(sample_path)
    queries = {row.query_id: row.query for row in load_queries(queries_path)}
    missing = [q["query_id"] for q in questions if q["query_id"] not in queries]
    if missing:
        raise ValueError(f"Demo questions are not in {queries_path}: {missing}")
    documents = {d.doc_id: d for d in load_documents(index_dir / "documents.jsonl")}
    gold = {g.query_id: g for g in load_gold(gold_path)} if gold_path else {}
    settings = load_settings(env_file)
    params = GenerationParams.from_settings(settings)
    reason = "--offline" if offline else None
    if reason is None and not settings.api_key.get_secret_value().strip():
        reason = "LLM_API_KEY is not set"
    client: LLMClient | None = None

    def provide() -> LLMClient:
        nonlocal client
        if client is None:
            client = LLMClient.from_settings(settings)
        return client

    def unavailable() -> LLMClient:
        raise RuntimeError("offline")

    say(RULE)
    if reason is None:
        say(f"LIVE: retrieval on this machine, answers from {params.model} at {params.base_url}")
    else:
        say(f"OFFLINE MODE ({reason}): retrieval is live, the model is NOT called")
    for config_id in config_ids:
        manifest_path = retrieval_dir / config_id / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"Unknown retrieval config {config_id}: {manifest_path} not found")
        frozen = json.loads(manifest_path.read_text(encoding="utf-8"))["config"]
        engine = SearchEngine.load(index_dir, retrieval_dir, SearchConfig(**frozen))
        for question in questions:
            query_id = question["query_id"]
            say(RULE)
            say(f"{query_id} [{question['question_type']}] {queries[query_id]}")
            reference = gold.get(query_id)
            result = engine.search(queries[query_id], query_id=query_id)
            search = SearchRow.model_validate(asdict(result))
            for line in render_search(search, documents, reference):
                say(line)
            factory: Callable[[], LLMClient] = provide if reason is None else unavailable
            if reason is not None and not search.abstain and search.context_text.strip():
                say(
                    f"[OFFLINE] answer not generated; prompt would carry ≈"
                    f"{search.context_tokens_estimate} context tokens (estimate)"
                )
            else:
                record = generate_answer(search, params, factory)
                for line in render_answer(record, documents):
                    say(line)
                if log_path is not None:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with log_path.open("a", encoding="utf-8", newline="\n") as stream:
                        stream.write(to_json(record.model_dump()) + "\n")
            if reference is not None:
                say(
                    f"reference answer: {reference.answer}; gold: "
                    f"{', '.join(reference.gold_doc_ids) or '— (null_query)'}"
                )
    say(RULE)
