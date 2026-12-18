"""Соединение gold с результатами поиска и генерации, проверки контракта и агрегаты"""

from __future__ import annotations

import csv
import io
import subprocess
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from graph_rag.evaluation.contracts import (
    GenerationRow,
    SearchRow,
    latest_records,
    load_generation_log,
    load_search_results,
    single_configuration,
)
from graph_rag.evaluation.datasets import (
    ANSWERABLE_TYPES,
    NULL_TYPE,
    SPLIT_MANIFEST,
    GoldRecord,
    QuestionType,
    load_documents,
    load_gold,
    row_number,
    split_name,
)
from graph_rag.evaluation.files import (
    read_json,
    sha256_file,
    write_json,
    write_jsonl,
    write_text_atomic,
)
from graph_rag.evaluation.generation import answer_match
from graph_rag.evaluation.metrics import (
    K_VALUES,
    RetrievalMetrics,
    context_recall,
    fact_recall,
    mean,
    percentile,
    rate,
    score_at_k,
)

GROUPS: tuple[str, ...] = ("all", *ANSWERABLE_TYPES, NULL_TYPE)
METRIC_NAMES = ("recall", "hit", "mrr", "all_evidence")
Row = dict[str, object]


@dataclass(frozen=True, slots=True)
class QueryScore:
    query_id: str
    question_type: QuestionType
    gold_count: int
    unmapped_gold: int
    hit_count: int
    at_k: dict[int, RetrievalMetrics]
    context_recall: float | None
    fact_recall: float | None
    context_docs: int
    abstain: bool
    confidence: float
    context_tokens_estimate: int
    latency_ms: float
    graph_paths: int

    @property
    def answerable(self) -> bool:
        return self.question_type != NULL_TYPE

    def metric(self, name: str, k: int) -> float:
        metrics = self.at_k[k]
        return {
            "recall": metrics.recall,
            "hit": metrics.hit,
            "mrr": metrics.reciprocal_rank,
            "all_evidence": metrics.all_evidence,
        }[name]

    def to_row(self, k_values: Sequence[int]) -> Row:
        row: Row = {
            "query_id": self.query_id,
            "question_type": self.question_type,
            "answerable": self.answerable,
            "gold_count": self.gold_count,
            "unmapped_gold": self.unmapped_gold,
            "hit_count": self.hit_count,
        }
        for k in k_values:
            for name in METRIC_NAMES:
                row[f"{name}_at_{k}"] = self.metric(name, k) if self.answerable else None
        row.update(
            {
                "context_recall": self.context_recall,
                "fact_recall": self.fact_recall,
                "context_docs": self.context_docs,
                "abstain": self.abstain,
                "confidence": self.confidence,
                "context_tokens_estimate": self.context_tokens_estimate,
                "latency_ms": self.latency_ms,
                "graph_paths": self.graph_paths,
            }
        )
        return row


def score_query(
    gold: GoldRecord, result: SearchRow, k_values: Sequence[int] = K_VALUES
) -> QueryScore:
    """Метрики одного вопроса; для null_query определены только отказ и расход"""
    ranked = [hit.doc_id for hit in result.hits]
    context_docs = list(dict.fromkeys(part.doc_id for part in result.context))
    keys = gold.gold_keys
    answerable = gold.answerable
    spans: dict[str, list[tuple[int, int]]] = {}
    for part in result.context:
        if part.kind == "document" and part.start is not None and part.end is not None:
            spans.setdefault(part.doc_id, []).append((part.start, part.end))
    facts = [(fact.doc_id, fact.spans) for fact in gold.gold_facts]
    has_triplet_context = result.context_mode == "triplets" or any(
        part.kind == "triplet" for part in result.context
    )
    return QueryScore(
        query_id=gold.query_id,
        question_type=gold.question_type,
        gold_count=len(keys),
        unmapped_gold=len(gold.unmapped_evidence),
        hit_count=len(ranked),
        at_k={k: score_at_k(ranked, keys, k=k) for k in k_values} if answerable else {},
        context_recall=context_recall(context_docs, keys) if answerable else None,
        fact_recall=(
            fact_recall(spans, facts) if answerable and facts and not has_triplet_context else None
        ),
        context_docs=len(context_docs),
        abstain=result.abstain,
        confidence=result.confidence,
        context_tokens_estimate=result.context_tokens_estimate,
        latency_ms=result.latency_ms,
        graph_paths=len(result.graph_paths),
    )


def _examples(items: Sequence[str]) -> str:
    shown = ", ".join(items[:5])
    return f"{len(items)} (e.g. {shown})"


def check_results(
    results: Sequence[SearchRow],
    gold: Mapping[str, GoldRecord],
    valid_doc_ids: set[str],
    *,
    top_k: int | None = None,
    context_budget: int | None = None,
) -> None:
    """Собрать все нарушения контракта и сообщить их вместе, ничего не отбрасывая"""
    problems: list[str] = []
    configs = sorted({(row.config_id, row.method) for row in results})
    if len(configs) > 1:
        problems.append(f"mixed config_id/method: {configs}")
    counts = Counter(row.query_id for row in results)
    checks: dict[str, list[str]] = {
        "duplicate query_id": sorted(q for q, n in counts.items() if n > 1),
        "missing rows for gold questions": sorted(set(gold) - set(counts), key=row_number),
        "extra rows outside the gold split": sorted(set(counts) - set(gold)),
        "unsupported schema_version": [],
        "duplicate doc_id in hits": [],
        "unknown doc_id": [],
        "context while abstain=true": [],
        "context over budget": [],
        "more hits than top_k": [],
    }
    for row in results:
        hit_ids = [hit.doc_id for hit in row.hits]
        if row.schema_version != 1:
            checks["unsupported schema_version"].append(row.query_id)
        if len(set(hit_ids)) != len(hit_ids):
            checks["duplicate doc_id in hits"].append(row.query_id)
        unknown = sorted({*hit_ids, *(part.doc_id for part in row.context)} - valid_doc_ids)
        if unknown:
            checks["unknown doc_id"].append(f"{row.query_id}:{unknown[0]}")
        if row.abstain and row.context:
            checks["context while abstain=true"].append(row.query_id)
        if context_budget is not None and row.context_tokens_estimate > context_budget:
            checks["context over budget"].append(row.query_id)
        if top_k is not None and len(hit_ids) > top_k:
            checks["more hits than top_k"].append(row.query_id)
    problems.extend(f"{label}: {_examples(items)}" for label, items in checks.items() if items)
    if problems:
        raise ValueError("Invalid search results:\n  " + "\n  ".join(problems))


def _group_members[T](items: Sequence[T], group: str, kind: Callable[[T], str]) -> list[T]:
    return list(items) if group == "all" else [item for item in items if kind(item) == group]


def aggregate_scores(scores: Sequence[QueryScore], k_values: Sequence[int] = K_VALUES) -> list[Row]:
    """Macro-средние по вопросам: общий итог и отдельно каждый тип"""
    rows: list[Row] = []
    for group in GROUPS:
        members = _group_members(scores, group, lambda score: score.question_type)
        if not members:
            continue
        answerable = [score for score in members if score.answerable]
        null = [score for score in members if not score.answerable]
        row: Row = {
            "group": group,
            "n_questions": len(members),
            "n_answerable": len(answerable),
            "n_null": len(null),
        }
        for k in k_values:
            for name in METRIC_NAMES:
                row[f"{name}_at_{k}"] = mean(score.metric(name, k) for score in answerable)
        row["context_recall"] = mean(
            s.context_recall for s in answerable if s.context_recall is not None
        )
        row["fact_recall"] = mean(s.fact_recall for s in answerable if s.fact_recall is not None)
        row["false_abstain_rate"] = rate(score.abstain for score in answerable)
        row["null_abstain_rate"] = rate(score.abstain for score in null)
        row["abstain_rate"] = rate(score.abstain for score in members)
        tokens = [float(score.context_tokens_estimate) for score in members]
        latency = [score.latency_ms for score in members]
        row["context_tokens_mean"] = mean(tokens)
        row["context_tokens_p95"] = percentile(tokens, 95)
        row["latency_ms_mean"] = mean(latency)
        row["latency_ms_p95"] = percentile(latency, 95)
        row["context_docs_mean"] = mean(float(score.context_docs) for score in members)
        rows.append(row)
    return rows


@dataclass(frozen=True, slots=True)
class AnswerScore:
    query_id: str
    question_type: QuestionType
    record: GenerationRow
    exact: bool | None
    contains: bool | None
    retrieval: QueryScore

    @property
    def answerable(self) -> bool:
        return self.question_type != NULL_TYPE

    @property
    def ok(self) -> bool:
        return self.record.error is None

    def to_row(self) -> Row:
        record = self.record
        return {
            "query_id": self.query_id,
            "question_type": self.question_type,
            "answerable": self.answerable,
            "answer": record.answer,
            "abstain": record.abstain,
            "abstain_reason": record.abstain_reason,
            "answer_exact": self.exact,
            "answer_contains": self.contains,
            "error": record.error,
            "llm_calls": record.llm_calls,
            "llm_prompt_tokens": record.llm_prompt_tokens,
            "llm_completion_tokens": record.llm_completion_tokens,
            "llm_total_tokens": record.llm_total_tokens,
            "usage_complete": record.usage_complete,
            "usage_unknown_calls": record.usage_unknown_calls,
            "latency_ms": record.latency_ms,
            "context_tokens_estimate": record.context_tokens_estimate,
            "context_recall": self.retrieval.context_recall,
            "fact_recall": self.retrieval.fact_recall,
        }


def score_answers(
    gold: Mapping[str, GoldRecord],
    scores: Mapping[str, QueryScore],
    records: Sequence[GenerationRow],
) -> list[AnswerScore]:
    answers: list[AnswerScore] = []
    for query_id, record in latest_records(records).items():
        if query_id not in gold:
            raise ValueError(f"Generation record outside the gold split: {query_id}")
        reference = gold[query_id]
        exact = contains = None
        if reference.answerable and record.error is None and record.answer is not None:
            exact, contains = answer_match(record.answer, reference.answer)
        answers.append(
            AnswerScore(
                query_id, reference.question_type, record, exact, contains, scores[query_id]
            )
        )
    return answers


def aggregate_answers(answers: Sequence[AnswerScore], records: Sequence[GenerationRow]) -> Row:
    """Расход и качество на одной подвыборке; сравнение с поиском по тем же query_id"""
    groups: list[Row] = []
    for group in GROUPS:
        members = _group_members(answers, group, lambda answer: answer.question_type)
        if not members:
            continue
        complete = [a for a in members if a.ok and a.record.usage_complete]
        answered = [a for a in members if a.ok and a.answerable]
        null_ok = [a for a in members if a.ok and not a.answerable]
        retrieval = [a.retrieval for a in members if a.answerable]
        total = [float(a.record.llm_total_tokens) for a in complete]
        groups.append(
            {
                "group": group,
                "n_queries": len(members),
                "n_complete_pairs": len(complete),
                "n_errors": sum(1 for a in members if not a.ok),
                "api_requests": sum(a.record.llm_calls for a in members),
                "api_calls_mean": mean(float(a.record.llm_calls) for a in members),
                "api_prompt_tokens_mean": mean(float(a.record.llm_prompt_tokens) for a in complete),
                "api_completion_tokens_mean": mean(
                    float(a.record.llm_completion_tokens) for a in complete
                ),
                "api_total_tokens_mean": mean(total),
                "api_total_tokens_p95": percentile(total, 95),
                "llm_latency_ms_mean": mean(a.record.latency_ms for a in members if a.ok),
                "llm_latency_ms_p95": percentile(
                    [a.record.latency_ms for a in members if a.ok], 95
                ),
                "answer_exact_rate": rate(bool(a.exact) for a in answered),
                "answer_contains_rate": rate(bool(a.contains) for a in answered),
                "false_abstain_rate": rate(a.record.abstain for a in answered),
                "null_abstain_rate": rate(a.record.abstain for a in null_ok),
                "context_recall": mean(
                    s.context_recall for s in retrieval if s.context_recall is not None
                ),
                "fact_recall": mean(s.fact_recall for s in retrieval if s.fact_recall is not None),
                "recall_at_5": mean(s.metric("recall", 5) for s in retrieval if 5 in s.at_k),
                "mrr_at_10": mean(s.metric("mrr", 10) for s in retrieval if 10 in s.at_k),
                "context_tokens_mean": mean(
                    float(a.retrieval.context_tokens_estimate) for a in members
                ),
                "reasoning_detected": sum(1 for a in members if a.record.reasoning_detected),
            }
        )
    spend: Row = {
        "records": len(records),
        "api_requests": sum(r.llm_calls for r in records),
        "usage_unknown_requests": sum(r.usage_unknown_calls for r in records),
        "prompt_tokens": sum(r.llm_prompt_tokens for r in records),
        "completion_tokens": sum(r.llm_completion_tokens for r in records),
        "total_tokens": sum(r.llm_total_tokens for r in records),
        "note": "all logged attempts including superseded records and errors",
    }
    return {"groups": groups, "spend_all_attempts": spend}


def evaluation_commit() -> dict[str, object]:
    root = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", "."],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


def csv_text(rows: Sequence[Row]) -> str:
    if not rows:
        return ""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: "" if row.get(key) is None else row[key] for key in fields})
    return buffer.getvalue()


def _mapping(value: object) -> dict[str, object]:
    return {str(key): item for key, item in value.items()} if isinstance(value, dict) else {}


def _optional_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def score_run(
    gold_path: Path,
    results_path: Path,
    output_dir: Path,
    *,
    documents_path: Path | None = None,
    generation_path: Path | None = None,
    k_values: Sequence[int] = K_VALUES,
) -> dict[str, object]:
    """Проверить и оценить один batch поиска; при наличии добавить ответы генератора"""
    warnings: list[str] = []
    split = split_name(gold_path)
    split_manifest_path = gold_path.parent / SPLIT_MANIFEST
    split_manifest = (
        _mapping(read_json(split_manifest_path)) if split_manifest_path.exists() else {}
    )
    files = _mapping(split_manifest.get("files"))
    documents_info = _mapping(split_manifest.get("documents"))
    if split_manifest:
        if files.get(gold_path.name) != sha256_file(gold_path):
            raise ValueError(f"{gold_path} does not match {split_manifest_path}")
    else:
        warnings.append("split manifest not found next to gold")
    if documents_path is None:
        recorded = documents_info.get("path")
        if not isinstance(recorded, str):
            raise ValueError("Pass --documents: the split manifest does not record documents")
        documents_path = Path(recorded)
    documents_sha256 = sha256_file(documents_path)
    if documents_info and documents_info.get("sha256") != documents_sha256:
        raise ValueError(f"{documents_path} differs from the documents used for the split")

    gold_records = load_gold(gold_path)
    gold = {record.query_id: record for record in gold_records}
    results = load_search_results(results_path)
    config_id, method = single_configuration(results, results_path)

    retrieval_manifest_path = results_path.with_suffix(".manifest.json")
    retrieval_manifest: dict[str, object] | None = None
    retrieval_config: dict[str, object] = {}
    if retrieval_manifest_path.exists():
        retrieval_manifest = _mapping(read_json(retrieval_manifest_path))
        retrieval_config = _mapping(retrieval_manifest.get("config"))
        queries_hash = files.get(f"queries.{split}.jsonl")
        if queries_hash and retrieval_manifest.get("queries_sha256") != queries_hash:
            raise ValueError(f"{results_path} was produced for other queries than {split} split")
        if retrieval_config.get("config_id", config_id) != config_id:
            raise ValueError(f"{retrieval_manifest_path} names another config_id")
        index_hash = documents_info.get("index_manifest_sha256")
        if index_hash and retrieval_manifest.get("index_manifest_sha256") != index_hash:
            raise ValueError("Search results were produced on another index version")
    else:
        warnings.append(f"retrieval manifest not found: {retrieval_manifest_path.name}")

    valid_doc_ids = {document.doc_id for document in load_documents(documents_path)}
    check_results(
        results,
        gold,
        valid_doc_ids,
        top_k=_optional_int(retrieval_config.get("top_k")),
        context_budget=_optional_int(retrieval_config.get("context_budget")),
    )
    by_id = {row.query_id: row for row in results}
    scores = [score_query(record, by_id[record.query_id], k_values) for record in gold_records]
    scores_by_id = {score.query_id: score for score in scores}

    if generation_path is None and (output_dir / "generation.jsonl").exists():
        generation_path = output_dir / "generation.jsonl"
    generation: Row | None = None
    generation_info: Row | None = None
    answer_rows: list[Row] = []
    if generation_path is not None:
        records = load_generation_log(generation_path)
        if records:
            generation_config = single_configuration(records, generation_path)
            if generation_config != (config_id, method):
                raise ValueError(f"{generation_path} belongs to {generation_config}")
            answers = score_answers(gold, scores_by_id, records)
            answer_rows = [answer.to_row() for answer in answers]
            generation = aggregate_answers(answers, records)
            manifest_path = generation_path.with_suffix(".manifest.json")
            generation_manifest = (
                _mapping(read_json(manifest_path)) if manifest_path.exists() else None
            )
            if generation_manifest and generation_manifest.get(
                "search_results_sha256"
            ) != sha256_file(results_path):
                raise ValueError(f"{generation_path} used another search results file")
            generation_info = {
                "path": generation_path.name,
                "sha256": sha256_file(generation_path),
                "manifest": generation_manifest,
            }

    aggregates = aggregate_scores(scores, k_values)
    summary: Row = {
        "config_id": config_id,
        "method": method,
        "split": split,
        "retrieval_config": retrieval_config,
        "k_values": list(k_values),
        "retrieval": aggregates,
        "generation": generation,
    }
    dataset = _mapping(split_manifest.get("dataset"))
    split_info = _mapping(split_manifest.get("split"))
    manifest: Row = {
        "schema_version": 1,
        "config_id": config_id,
        "method": method,
        "split": split,
        "dataset_revision": dataset.get("revision"),
        "seed": split_info.get("seed"),
        "split_manifest_sha256": (
            sha256_file(split_manifest_path) if split_manifest_path.exists() else None
        ),
        "gold": {"path": gold_path.name, "sha256": sha256_file(gold_path)},
        "results": {"path": str(results_path), "sha256": sha256_file(results_path)},
        "documents_sha256": documents_sha256,
        "index_manifest_sha256": documents_info.get("index_manifest_sha256"),
        "retrieval_manifest": retrieval_manifest,
        "generation": generation_info,
        "evaluation_code": evaluation_commit(),
        "metric_notes": {
            "macro": "mean over questions",
            "null_query": "Recall/Hit/MRR undefined; only abstain and cost",
            "context_recall": "unique context doc_ids after packing and abstain",
            "fact_recall": "gold evidence fact span fully inside context passages (offsets)",
            "cost": "mean over all questions of the group, zero-cost abstain included",
            "unmapped_gold": "kept in the Recall denominator",
        },
        "warnings": warnings,
    }
    write_jsonl(output_dir / "metrics.jsonl", (score.to_row(k_values) for score in scores))
    write_text_atomic(
        output_dir / "aggregate.csv",
        csv_text(
            [
                {"config_id": config_id, "method": method, "split": split, **row}
                for row in aggregates
            ]
        ),
    )
    write_json(output_dir / "aggregate.json", summary)
    if answer_rows:
        write_jsonl(output_dir / "generation_metrics.jsonl", answer_rows)
    write_json(output_dir / "manifest.json", manifest)
    return summary
