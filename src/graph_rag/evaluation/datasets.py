"""Эталон MultiHopRAG: связь evidence со статьями, разбиение и фиксированные выборки"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from graph_rag.evaluation.files import (
    json_text,
    jsonl_text,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_text_atomic,
)
from graph_rag.indexing.corpus import DATASET_HASHES, REVISION

QuestionType = Literal["inference_query", "comparison_query", "temporal_query", "null_query"]
Split = Literal["dev", "test"]

QUESTION_TYPES: tuple[QuestionType, ...] = (
    "comparison_query",
    "inference_query",
    "null_query",
    "temporal_query",
)
ANSWERABLE_TYPES: tuple[QuestionType, ...] = (
    "inference_query",
    "comparison_query",
    "temporal_query",
)
NULL_TYPE: QuestionType = "null_query"
NULL_ANSWER = "Insufficient information."
SPLITS: tuple[Split, ...] = ("dev", "test")

DEFAULT_SEED = 42
DEFAULT_DEV_FRACTION = 0.2
GENERATION_PER_TYPE = 16
DEMO_TYPES: tuple[QuestionType, ...] = (
    "comparison_query",
    "temporal_query",
    "null_query",
    "inference_query",
)
DEMO_MAX_QUERY_CHARS = 240

SPLIT_MANIFEST = "split_manifest.json"
EVIDENCE_REPORT = "evidence_mapping.json"
GENERATION_SAMPLE = "generation_sample.json"
DEMO_SAMPLE = "demo_sample.json"
UNMAPPED_PREFIX = "unmapped:"


class RawEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore")
    url: str = Field(min_length=1)
    title: str
    fact: str = ""


class RawQuestion(BaseModel):
    model_config = ConfigDict(extra="ignore")
    query: str = Field(min_length=1)
    answer: str
    question_type: QuestionType
    evidence_list: list[RawEvidence]


class DocumentRef(BaseModel):
    model_config = ConfigDict(extra="ignore")
    doc_id: str = Field(min_length=1)
    url: str = Field(min_length=1)
    title: str
    body: str = ""


class QueryRecord(BaseModel):
    """Единственное, что получает поиск: идентификатор и текст вопроса"""

    model_config = ConfigDict(extra="forbid")
    query_id: str = Field(min_length=1)
    query: str


class GoldFact(BaseModel):
    """Эталонный факт evidence и все его вхождения body[start:end] в статье"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    doc_id: str | None
    spans: list[tuple[int, int]]


class GoldRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    query_id: str = Field(min_length=1)
    question_type: QuestionType
    answer: str
    gold_doc_ids: list[str]
    unmapped_evidence: list[str] = Field(default_factory=list)
    gold_facts: list[GoldFact] = Field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return self.question_type != NULL_TYPE

    @property
    def gold_keys(self) -> frozenset[str]:
        """Знаменатель Recall: статьи индекса и ссылки, которые не удалось сопоставить"""
        return frozenset(
            [*self.gold_doc_ids, *(UNMAPPED_PREFIX + url for url in self.unmapped_evidence)]
        )


@dataclass(frozen=True, slots=True)
class EvidenceMapping:
    gold_doc_ids: list[list[str]]
    unmapped: list[list[str]]
    facts: list[list[GoldFact]]
    report: dict[str, object]


@dataclass(frozen=True, slots=True)
class SplitRows:
    dev: list[int]
    test: list[int]
    duplicate_groups: int


def query_id(row: int) -> str:
    return f"q:{row}"


def row_number(identifier: str) -> int:
    prefix, _, number = identifier.partition(":")
    if prefix != "q" or not number.isdigit():
        raise ValueError(f"Unexpected query_id: {identifier}")
    return int(number)


def normalize_query(text: str) -> str:
    return " ".join(text.casefold().split())


def load_questions(path: Path) -> list[RawQuestion]:
    data = read_json(path)
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty list of questions")
    questions = TypeAdapter(list[RawQuestion]).validate_python(data)
    for row, question in enumerate(questions):
        has_evidence = bool(question.evidence_list)
        if question.question_type == NULL_TYPE and has_evidence:
            raise ValueError(f"{query_id(row)}: null_query must not have evidence")
        if question.question_type != NULL_TYPE and not has_evidence:
            raise ValueError(f"{query_id(row)}: answerable question without evidence")
    return questions


def load_documents(path: Path) -> list[DocumentRef]:
    documents = [DocumentRef.model_validate(row) for row in read_jsonl(path)]
    if not documents:
        raise ValueError(f"{path}: no documents")
    for field in ("doc_id", "url"):
        counts = Counter(getattr(document, field) for document in documents)
        repeated = sorted(value for value, count in counts.items() if count > 1)
        if repeated:
            raise ValueError(f"{path}: duplicate {field}: {repeated[:3]}")
    return documents


def fact_spans(body: str, fact: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = body.find(fact) if fact else -1
    while start != -1:
        spans.append((start, start + len(fact)))
        start = body.find(fact, start + 1)
    return spans


def map_evidence(
    questions: Sequence[RawQuestion], documents: Sequence[DocumentRef]
) -> EvidenceMapping:
    """Сопоставить evidence по точному URL; уникальный заголовок только как отмеченный запас"""
    by_url = {document.url: document for document in documents}
    title_counts = Counter(document.title for document in documents)
    by_title = {d.title: d for d in documents if title_counts[d.title] == 1}
    gold: list[list[str]] = []
    unmapped: list[list[str]] = []
    facts: list[list[GoldFact]] = []
    fallbacks: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []
    counts = Counter[str]()
    for row, question in enumerate(questions):
        doc_ids: list[str] = []
        missing: list[str] = []
        question_facts: dict[tuple[str | None, str], GoldFact] = {}
        for evidence in question.evidence_list:
            counts["evidence"] += 1
            document = by_url.get(evidence.url)
            if document is not None:
                counts["by_url"] += 1
            else:
                document = by_title.get(evidence.title)
                if document is None:
                    counts["unmapped"] += 1
                    failures.append(
                        {
                            "query_id": query_id(row),
                            "evidence_url": evidence.url,
                            "title": evidence.title,
                            "reason": "no exact URL and no unique title match",
                        }
                    )
                    if evidence.url not in missing:
                        missing.append(evidence.url)
                    question_facts.setdefault(
                        (None, evidence.fact or evidence.url), GoldFact(doc_id=None, spans=[])
                    )
                    continue
                counts["by_title"] += 1
                fallbacks.append(
                    {
                        "query_id": query_id(row),
                        "evidence_url": evidence.url,
                        "title": evidence.title,
                        "doc_id": document.doc_id,
                        "document_url": document.url,
                    }
                )
            if document.doc_id not in doc_ids:
                doc_ids.append(document.doc_id)
            key = (document.doc_id, evidence.fact)
            if key not in question_facts:
                spans = fact_spans(document.body, evidence.fact)
                counts["facts"] += 1
                if not spans:
                    counts["facts_not_located"] += 1
                question_facts[key] = GoldFact(doc_id=document.doc_id, spans=spans)
        if len(doc_ids) + len(missing) < len(question.evidence_list):
            counts["questions_with_repeated_articles"] += 1
        if question.question_type != NULL_TYPE and not doc_ids:
            counts["answerable_without_mapped_gold"] += 1
        gold.append(doc_ids)
        unmapped.append(missing)
        facts.append(list(question_facts.values()))
    report: dict[str, object] = {
        "evidence_items": counts["evidence"],
        "mapped_by_url": counts["by_url"],
        "mapped_by_unique_title": counts["by_title"],
        "unmapped": counts["unmapped"],
        "questions_with_repeated_articles": counts["questions_with_repeated_articles"],
        "answerable_without_mapped_gold": counts["answerable_without_mapped_gold"],
        "unique_facts_in_mapped_articles": counts["facts"],
        "facts_not_found_verbatim": counts["facts_not_located"],
        "title_fallbacks": fallbacks,
        "unmapped_evidence": failures,
        "policy": (
            "exact evidence URL; otherwise a title that is unique in the corpus, reported "
            "with the primary URL; unmapped evidence stays in the Recall denominator"
        ),
    }
    return EvidenceMapping(gold, unmapped, facts, report)


def split_questions(
    questions: Sequence[RawQuestion],
    *,
    seed: int = DEFAULT_SEED,
    dev_fraction: float = DEFAULT_DEV_FRACTION,
) -> SplitRows:
    """Стратифицированный split групп одинаковых вопросов с одним генератором на все типы"""
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be in (0, 1)")
    groups: dict[str, list[int]] = {}
    for row, question in enumerate(questions):
        groups.setdefault(normalize_query(question.query), []).append(row)
    strata: dict[str, list[list[int]]] = defaultdict(list)
    for rows in groups.values():
        types = {questions[row].question_type for row in rows}
        if len(types) != 1:
            raise ValueError(f"Duplicate question with different types: {rows}")
        strata[types.pop()].append(rows)
    rng = random.Random(seed)
    dev: list[int] = []
    for question_type in sorted(strata):
        ordered = sorted(strata[question_type], key=lambda rows: rows[0])
        rng.shuffle(ordered)
        for rows in ordered[: round(dev_fraction * len(ordered))]:
            dev.extend(rows)
    selected = set(dev)
    test = [row for row in range(len(questions)) if row not in selected]
    duplicates = sum(1 for rows in groups.values() if len(rows) > 1)
    return SplitRows(sorted(dev), test, duplicates)


def stratified_sample(
    ids_by_type: Mapping[str, Sequence[str]], *, per_type: int, seed: int
) -> list[str]:
    """Случайная выборка поровну из каждого типа; не зависит от результатов поиска"""
    if per_type < 1:
        raise ValueError("per_type must be positive")
    rng = random.Random(seed)
    sample: list[str] = []
    for question_type in sorted(ids_by_type):
        candidates = sorted(ids_by_type[question_type], key=row_number)
        if len(candidates) < per_type:
            raise ValueError(f"{question_type}: only {len(candidates)} questions for sample")
        sample.extend(rng.sample(candidates, per_type))
    return sample


def select_demo(
    sample_ids: Sequence[str],
    questions: Mapping[str, RawQuestion],
    *,
    max_chars: int = DEMO_MAX_QUERY_CHARS,
) -> list[dict[str, str]]:
    """Первый по порядку выборки вопрос каждого типа, умещающийся на экране"""
    chosen: list[dict[str, str]] = []
    for question_type in DEMO_TYPES:
        candidates = [i for i in sample_ids if questions[i].question_type == question_type]
        if not candidates:
            continue
        short = [i for i in candidates if len(questions[i].query) <= max_chars]
        chosen.append({"query_id": (short or candidates)[0], "question_type": question_type})
    return chosen


def type_counts(records: Sequence[GoldRecord]) -> dict[str, int]:
    counts = Counter(record.question_type for record in records)
    return {**{name: counts[name] for name in QUESTION_TYPES}, "total": len(records)}


def prepare_evaluation(
    questions_path: Path,
    documents_path: Path,
    output_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    dev_fraction: float = DEFAULT_DEV_FRACTION,
    generation_per_type: int = GENERATION_PER_TYPE,
    require_pinned: bool = True,
) -> dict[str, object]:
    """Записать query-only входы поиска, отдельный gold, выборки и manifest разбиения"""
    questions_sha256 = sha256_file(questions_path)
    pinned = questions_sha256 == DATASET_HASHES["MultiHopRAG.json"]
    if require_pinned and not pinned:
        raise ValueError(f"{questions_path} does not match MultiHopRAG revision {REVISION}")
    questions = load_questions(questions_path)
    documents = load_documents(documents_path)
    mapping = map_evidence(questions, documents)
    split = split_questions(questions, seed=seed, dev_fraction=dev_fraction)
    by_id = {query_id(row): question for row, question in enumerate(questions)}

    texts: dict[str, str] = {}
    gold_by_split: dict[str, list[GoldRecord]] = {}
    for name, rows in (("dev", split.dev), ("test", split.test)):
        gold_by_split[name] = [
            GoldRecord(
                query_id=query_id(row),
                question_type=questions[row].question_type,
                answer=questions[row].answer,
                gold_doc_ids=mapping.gold_doc_ids[row],
                unmapped_evidence=mapping.unmapped[row],
                gold_facts=mapping.facts[row],
            )
            for row in rows
        ]
        texts[f"queries.{name}.jsonl"] = jsonl_text(
            QueryRecord(query_id=query_id(row), query=questions[row].query).model_dump()
            for row in rows
        )
        texts[f"gold.{name}.jsonl"] = jsonl_text(
            record.model_dump() for record in gold_by_split[name]
        )
    dev_queries = {normalize_query(questions[row].query) for row in split.dev}
    if any(normalize_query(questions[row].query) in dev_queries for row in split.test):
        raise ValueError("The same question appears in dev and test")

    test_by_type: dict[str, list[str]] = defaultdict(list)
    for record in gold_by_split["test"]:
        test_by_type[record.question_type].append(record.query_id)
    sample_ids = stratified_sample(test_by_type, per_type=generation_per_type, seed=seed)
    generation_sample: dict[str, object] = {
        "split": "test",
        "seed": seed,
        "per_type": generation_per_type,
        "selection": (
            "random.Random(seed).sample per question type (types sorted, candidates sorted by "
            "row); chosen before any retrieval or generation result is seen"
        ),
        "counts": dict(Counter(by_id[i].question_type for i in sample_ids)),
        "query_ids": sample_ids,
    }
    demo_sample: dict[str, object] = {
        "split": "test",
        "criteria": (
            f"for comparison, temporal, null and inference types: the first question of the "
            f"fixed generation sample order with at most {DEMO_MAX_QUERY_CHARS} characters; "
            "no retrieval, answer or success signal is used"
        ),
        "questions": select_demo(sample_ids, by_id),
    }
    texts[GENERATION_SAMPLE] = json_text(generation_sample)
    texts[DEMO_SAMPLE] = json_text(demo_sample)
    texts[EVIDENCE_REPORT] = json_text(mapping.report)

    index_manifest = documents_path.parent / "manifest.json"
    report = mapping.report
    manifest: dict[str, object] = {
        "schema_version": 1,
        "dataset": {
            "name": "yixuantt/MultiHopRAG",
            "revision": REVISION,
            "questions_file": questions_path.name,
            "questions_sha256": questions_sha256,
            "pinned_revision_verified": pinned,
            "question_count": len(questions),
            "type_counts": dict(Counter(question.question_type for question in questions)),
        },
        "documents": {
            "path": str(documents_path.resolve()),
            "sha256": sha256_file(documents_path),
            "count": len(documents),
            "index_manifest_sha256": (
                sha256_file(index_manifest) if index_manifest.is_file() else None
            ),
        },
        "split": {
            "seed": seed,
            "dev_fraction": dev_fraction,
            "stratify_by": "question_type",
            "grouping": "casefold + whitespace collapse; duplicate groups never cross splits",
            "algorithm": (
                "types sorted; groups ordered by first row; one random.Random(seed) shuffles "
                "each type in turn; first round(dev_fraction * groups) groups form dev"
            ),
            "duplicate_groups": split.duplicate_groups,
            "counts": {name: type_counts(records) for name, records in gold_by_split.items()},
            "query_ids": {
                name: [record.query_id for record in records]
                for name, records in gold_by_split.items()
            },
        },
        "evidence_mapping": {
            key: report[key]
            for key in (
                "evidence_items",
                "mapped_by_url",
                "mapped_by_unique_title",
                "unmapped",
                "questions_with_repeated_articles",
                "answerable_without_mapped_gold",
                "unique_facts_in_mapped_articles",
                "facts_not_found_verbatim",
            )
        },
        "null_gold": {"gold_doc_ids": [], "answer": NULL_ANSWER},
        "files": {name: sha256_text(text) for name, text in sorted(texts.items())},
    }
    manifest_path = output_dir / SPLIT_MANIFEST
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError(f"{manifest_path} differs; use a new output directory for a new split")
    for name, text in texts.items():
        write_text_atomic(output_dir / name, text)
    write_json(manifest_path, manifest)
    return manifest


def load_gold(path: Path) -> list[GoldRecord]:
    records = [GoldRecord.model_validate(row) for row in read_jsonl(path)]
    counts = Counter(record.query_id for record in records)
    repeated = sorted((key for key, count in counts.items() if count > 1), key=row_number)
    if repeated:
        raise ValueError(f"{path}: duplicate query_id {repeated[:5]}")
    return records


def load_queries(path: Path) -> list[QueryRecord]:
    records = [QueryRecord.model_validate(row) for row in read_jsonl(path)]
    counts = Counter(record.query_id for record in records)
    repeated = sorted(key for key, count in counts.items() if count > 1)
    if repeated:
        raise ValueError(f"{path}: duplicate query_id {repeated[:5]}")
    return records


def split_name(gold_path: Path) -> str:
    parts = gold_path.name.split(".")
    return parts[1] if len(parts) == 3 and parts[0] == "gold" else "unknown"
