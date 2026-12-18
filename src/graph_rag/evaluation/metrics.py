"""Чистые метрики поиска, отказа и Парето-фронт без чтения файлов"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

K_VALUES: tuple[int, ...] = (1, 3, 5, 10)


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    recall: float
    hit: float
    reciprocal_rank: float
    all_evidence: float


@dataclass(frozen=True, slots=True)
class ExperimentPoint:
    config_id: str
    tokens_per_query: float
    quality: float


def score_at_k(
    ranked_doc_ids: Sequence[str],
    gold_doc_ids: set[str] | frozenset[str],
    *,
    k: int,
) -> RetrievalMetrics:
    """Recall/Hit/MRR/AllEvidence для вопроса с непустым эталоном"""
    if k < 1:
        raise ValueError("k must be positive")
    if not gold_doc_ids:
        raise ValueError("Retrieval metrics are undefined for an empty gold set (null_query)")
    if len(set(ranked_doc_ids)) != len(ranked_doc_ids):
        raise ValueError("Ranked doc_ids must be unique")
    top = ranked_doc_ids[:k]
    found = gold_doc_ids.intersection(top)
    reciprocal_rank = next(
        (1 / rank for rank, doc_id in enumerate(top, start=1) if doc_id in gold_doc_ids), 0.0
    )
    return RetrievalMetrics(
        recall=len(found) / len(gold_doc_ids),
        hit=float(bool(found)),
        reciprocal_rank=reciprocal_rank,
        all_evidence=float(len(found) == len(gold_doc_ids)),
    )


def context_recall(
    context_doc_ids: Iterable[str], gold_doc_ids: set[str] | frozenset[str]
) -> float:
    """Доля эталонных статей среди уникальных doc_id переданного генератору контекста"""
    if not gold_doc_ids:
        raise ValueError("ContextRecall is undefined for an empty gold set (null_query)")
    return len(gold_doc_ids.intersection(context_doc_ids)) / len(gold_doc_ids)


def covered(intervals: Iterable[tuple[int, int]], start: int, end: int) -> bool:
    """Покрыт ли полуинтервал [start, end) объединением интервалов контекста"""
    position = start
    for left, right in sorted(intervals):
        if position >= end:
            break
        if left > position:
            return False
        position = max(position, right)
    return position >= end


def fact_recall(
    context_spans: Mapping[str, Sequence[tuple[int, int]]],
    facts: Sequence[tuple[str | None, Sequence[tuple[int, int]]]],
) -> float:
    """Доля эталонных фактов, хотя бы одно вхождение которых целиком попало в контекст"""
    if not facts:
        raise ValueError("FactRecall is undefined without gold facts")
    found = sum(
        1
        for doc_id, spans in facts
        if doc_id is not None
        and any(covered(context_spans.get(doc_id, ()), start, end) for start, end in spans)
    )
    return found / len(facts)


def mean(values: Iterable[float]) -> float | None:
    items = list(values)
    return math.fsum(items) / len(items) if items else None


def rate(flags: Iterable[bool]) -> float | None:
    return mean(float(flag) for flag in flags)


def percentile(values: Iterable[float], q: float) -> float | None:
    items = list(values)
    if not items:
        return None
    return float(np.percentile(np.asarray(items, dtype=float), q, method="linear"))


def dominates(first: ExperimentPoint, second: ExperimentPoint) -> bool:
    """Не дороже и не хуже, причём строго лучше хотя бы по одной оси"""
    return (
        first.tokens_per_query <= second.tokens_per_query
        and first.quality >= second.quality
        and (first.tokens_per_query < second.tokens_per_query or first.quality > second.quality)
    )


def pareto_frontier(points: Sequence[ExperimentPoint]) -> list[ExperimentPoint]:
    """Недоминируемые точки по возрастанию стоимости; совпадающие точки сохраняются обе"""
    frontier = [p for p in points if not any(dominates(other, p) for other in points)]
    return sorted(frontier, key=lambda p: (p.tokens_per_query, -p.quality, p.config_id))
