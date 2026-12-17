"""Одинаковый prompt, фиксированная подвыборка, resume и фактический usage ответов"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from graph_rag.evaluation.contracts import (
    AttemptRow,
    GenerationRow,
    SearchRow,
    latest_records,
    load_generation_log,
    load_search_results,
    single_configuration,
)
from graph_rag.evaluation.datasets import load_queries
from graph_rag.evaluation.files import read_json, sha256_file, sha256_text, to_json, write_json
from graph_rag.evaluation.llm import Completion, LLMClient, LLMSettings

PROMPT_VERSION = "answer-v1"
SYSTEM_PROMPT = (
    "You answer questions about news articles. Use only the articles given in the context; "
    "do not use outside knowledge. Reply in exactly two lines:\n"
    "Answer: <a short answer: a name, a number, a date, Yes or No, or a short phrase>\n"
    "Sources: <the doc IDs of the articles you used, for example d:12, d:40>\n"
    "If the articles do not contain enough evidence, reply with the single line "
    "'Answer: Insufficient information.'"
)
USER_TEMPLATE = "Articles:\n{context}\n\nQuestion: {query}"
TEMPERATURE = 0.0
MAX_TOKENS = 256
DISABLE_REASONING: dict[str, object] = {"chat_template_kwargs": {"enable_thinking": False}}
ABSTAIN_TEXT = "Insufficient information."

ANSWER_LINE = re.compile(r"^\W*answer\W*?:[\s*_]*(.*)$", re.IGNORECASE)
SOURCES_LINE = re.compile(r"^\W*sources?\W*?:[\s*_]*(.*)$", re.IGNORECASE)
DOC_ID = re.compile(r"\bd:\d+\b")
ARTICLES = {"a", "an", "the"}


@dataclass(frozen=True, slots=True)
class GenerationParams:
    model: str
    base_url: str
    temperature: float = TEMPERATURE
    max_tokens: int = MAX_TOKENS
    extra_body: dict[str, object] = field(default_factory=lambda: dict(DISABLE_REASONING))
    prompt_version: str = PROMPT_VERSION

    @classmethod
    def from_settings(cls, settings: LLMSettings) -> GenerationParams:
        return cls(model=settings.model, base_url=settings.base_url)

    def describe(self) -> dict[str, object]:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "extra_body": self.extra_body,
            "prompt_version": self.prompt_version,
            "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
            "user_template_sha256": sha256_text(USER_TEMPLATE),
        }


@dataclass(frozen=True, slots=True)
class ParsedAnswer:
    answer: str
    abstain: bool
    cited_doc_ids: list[str]


def build_messages(query: str, context_text: str) -> list[dict[str, str]]:
    """Только вопрос и фактический контекст с doc_id; без типа, эталона и evidence"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=context_text, query=query)},
    ]


def estimate_prompt_tokens(messages: Sequence[Mapping[str, str]]) -> int:
    """Та же условная оценка, что у контекста поиска: ceil(utf8_bytes / 4)"""
    size = sum(len(message["content"].encode("utf-8")) for message in messages)
    return (size + 3) // 4


def cache_key(
    params: GenerationParams, messages: Sequence[Mapping[str, str]], config_id: str
) -> str:
    payload = {
        "config_id": config_id,
        "messages": list(messages),
        **params.describe(),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def normalize_answer(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(word for word in text.split() if word not in ARTICLES)


def is_abstain(answer: str) -> bool:
    return normalize_answer(answer).startswith("insufficient information")


def parse_answer(text: str) -> ParsedAnswer:
    answer: str | None = None
    cited: list[str] = []
    for line in (line.strip() for line in text.splitlines()):
        if not line:
            continue
        sources = SOURCES_LINE.match(line)
        if sources is not None:
            cited.extend(DOC_ID.findall(sources.group(1)))
            continue
        if answer is None:
            match = ANSWER_LINE.match(line)
            answer = (match.group(1) if match else line).strip()
    answer = answer or ""
    return ParsedAnswer(answer, is_abstain(answer), list(dict.fromkeys(cited)))


def answer_match(prediction: str, gold: str) -> tuple[bool, bool]:
    """Нормализованное точное совпадение и вхождение эталона целыми словами"""
    predicted = normalize_answer(prediction)
    expected = normalize_answer(gold)
    exact = bool(expected) and predicted == expected
    contains = bool(expected) and f" {expected} " in f" {predicted} "
    return exact, contains


def attempt_rows(completion: Completion) -> list[AttemptRow]:
    return [
        AttemptRow(
            status=attempt.status,
            http_status=attempt.http_status,
            latency_ms=attempt.latency_ms,
            prompt_tokens=attempt.usage.prompt_tokens if attempt.usage else None,
            completion_tokens=attempt.usage.completion_tokens if attempt.usage else None,
            total_tokens=attempt.usage.total_tokens if attempt.usage else None,
            retry_after_s=attempt.retry_after_s,
            error=attempt.error,
        )
        for attempt in completion.attempts
    ]


def early_abstain_reason(search: SearchRow) -> str | None:
    if search.abstain:
        return "retrieval"
    if not search.context_text.strip():
        return "empty_context"
    return None


def generate_answer(
    search: SearchRow,
    params: GenerationParams,
    client: Callable[[], LLMClient],
) -> GenerationRow:
    """Ответ на один вопрос; отказ поиска не вызывает API и стоит 0 токенов"""
    messages = build_messages(search.query, search.context_text)
    key = cache_key(params, messages, search.config_id)
    prompt_estimate = estimate_prompt_tokens(messages)
    common: dict[str, object] = {
        "query_id": search.query_id,
        "method": search.method,
        "config_id": search.config_id,
        "cache_key": key,
        "prompt_version": params.prompt_version,
        "model": params.model,
        "context_tokens_estimate": search.context_tokens_estimate,
        "prompt_tokens_estimate": prompt_estimate,
    }
    reason = early_abstain_reason(search)
    if reason is not None:
        return GenerationRow.model_validate(
            {
                **common,
                "llm_prompt_tokens": 0,
                "llm_completion_tokens": 0,
                "llm_total_tokens": 0,
                "llm_calls": 0,
                "usage_unknown_calls": 0,
                "usage_complete": True,
                "answer": ABSTAIN_TEXT,
                "raw_answer": None,
                "abstain": True,
                "abstain_reason": reason,
                "cited_doc_ids": [],
                "latency_ms": 0.0,
                "wait_s": 0.0,
                "error": None,
                "finish_reason": None,
                "reasoning_detected": False,
                "attempts": [],
            }
        )
    completion = client().complete(
        messages,
        max_tokens=params.max_tokens,
        temperature=params.temperature,
        extra_body=params.extra_body,
        estimated_tokens=prompt_estimate + params.max_tokens,
    )
    parsed = parse_answer(completion.text) if completion.text is not None else None
    usage = completion.usage
    final_usage_known = bool(completion.attempts) and completion.attempts[-1].usage is not None
    return GenerationRow.model_validate(
        {
            **common,
            "llm_prompt_tokens": usage.prompt_tokens,
            "llm_completion_tokens": usage.completion_tokens,
            "llm_total_tokens": usage.total_tokens,
            "llm_calls": len(completion.attempts),
            "usage_unknown_calls": completion.usage_unknown_calls,
            "usage_complete": completion.error is None and final_usage_known,
            "answer": parsed.answer if parsed else None,
            "raw_answer": completion.text,
            "abstain": parsed.abstain if parsed else False,
            "abstain_reason": "model" if parsed and parsed.abstain else None,
            "cited_doc_ids": parsed.cited_doc_ids if parsed else [],
            "latency_ms": completion.latency_ms,
            "wait_s": completion.waited_s,
            "error": completion.error,
            "finish_reason": completion.finish_reason,
            "reasoning_detected": completion.reasoning_detected,
            "attempts": [row.model_dump() for row in attempt_rows(completion)],
        }
    )


def load_sample(path: Path) -> list[str]:
    data = read_json(path)
    ids = data.get("query_ids") if isinstance(data, dict) else None
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
        raise ValueError(f"{path}: expected a non-empty query_ids list")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate query_ids")
    return [str(i) for i in ids]


def register_manifest(path: Path, manifest: dict[str, object]) -> None:
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError(f"{path} differs from this run; use a new output file")
        return
    write_json(path, manifest)


def run_generation(
    results_path: Path,
    queries_path: Path,
    sample_path: Path,
    output_path: Path,
    settings: LLMSettings,
    *,
    client_factory: Callable[[], LLMClient] | None = None,
    params: GenerationParams | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    log: Callable[[str], None] = lambda text: print(text, file=sys.stderr),
) -> dict[str, object]:
    """Ответы на фиксированную выборку; уже измеренные ответы повторно не запрашиваются"""
    if output_path.suffix != ".jsonl":
        raise ValueError("Generation output must be a .jsonl file")
    params = params or GenerationParams.from_settings(settings)
    results = load_search_results(results_path)
    config_id, method = single_configuration(results, results_path)
    by_id = {row.query_id: row for row in results}
    if len(by_id) != len(results):
        raise ValueError(f"{results_path}: duplicate query_id")
    queries = {row.query_id: row.query for row in load_queries(queries_path)}
    sample_ids = load_sample(sample_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        sample_ids = sample_ids[:limit]
    missing = [i for i in sample_ids if i not in by_id or i not in queries]
    if missing:
        raise ValueError(f"Sample questions without search results or query: {missing[:5]}")
    changed = [i for i in sample_ids if by_id[i].query != queries[i].strip()]
    if changed:
        raise ValueError(f"Search results were produced for different query text: {changed[:5]}")

    existing = latest_records(load_generation_log(output_path)) if output_path.exists() else {}
    jobs: list[SearchRow] = []
    reused = early = 0
    estimated_prompt = 0
    for query_id in sample_ids:
        search = by_id[query_id]
        messages = build_messages(search.query, search.context_text)
        key = cache_key(params, messages, config_id)
        previous = existing.get(query_id)
        if previous is not None and previous.cache_key == key and previous.error is None:
            reused += 1
            continue
        jobs.append(search)
        if early_abstain_reason(search) is not None:
            early += 1
        else:
            estimated_prompt += estimate_prompt_tokens(messages)
    requests = len(jobs) - early
    plan: dict[str, object] = {
        "config_id": config_id,
        "sample": len(sample_ids),
        "reused": reused,
        "early_abstain_without_api": early,
        "api_requests_needed": requests,
        "estimated_prompt_tokens": estimated_prompt,
        "max_completion_tokens": requests * params.max_tokens,
        "safe_rpm": settings.safe_rpm,
        "safe_tpm": settings.safe_tpm,
        "minimum_minutes": round(requests / settings.safe_rpm, 2),
        "estimate_note": "ceil(utf8_bytes/4) estimate, not the bonsai tokenizer",
    }
    log(to_json({"plan": plan}))
    if dry_run:
        return {"plan": plan}

    manifest: dict[str, object] = {
        "schema_version": 1,
        "config_id": config_id,
        "method": method,
        "params": params.describe(),
        "search_results_sha256": sha256_file(results_path),
        "queries_sha256": sha256_file(queries_path),
        "sample_sha256": sha256_file(sample_path),
    }
    register_manifest(output_path.with_suffix(".manifest.json"), manifest)
    factory = client_factory or (lambda: LLMClient.from_settings(settings))
    client: LLMClient | None = None

    def provide() -> LLMClient:
        nonlocal client
        if client is None:
            client = factory()
        return client

    counts = {"written": 0, "errors": 0, "api_requests": 0, "total_tokens": 0}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8", newline="\n") as stream:
        for search in jobs:
            record = generate_answer(search, params, provide)
            stream.write(to_json(record.model_dump()) + "\n")
            stream.flush()
            counts["written"] += 1
            counts["errors"] += int(record.error is not None)
            counts["api_requests"] += record.llm_calls
            counts["total_tokens"] += record.llm_total_tokens
            status = record.error or ("abstain" if record.abstain else "ok")
            calls, tokens = record.llm_calls, record.llm_total_tokens
            log(f"{record.query_id}: {status}; calls={calls}; tokens={tokens}")
    return {"plan": plan, **counts}
