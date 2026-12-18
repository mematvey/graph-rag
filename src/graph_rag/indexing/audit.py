"""Проверка исторической разметки и расхода токенов"""

from __future__ import annotations

import gzip
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Extraction(BaseModel):
    chunk_id: str
    doc_id: int = Field(ge=0)
    ok: bool
    triplets: list[dict[str, object]]
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)


class GraphNode(BaseModel):
    id: str
    kind: Literal["entity", "article", "source"]
    label: str
    doc_id: str | None = None
    url: str | None = None
    source: str | None = None
    published_at: str | None = None
    docs: list[str] = Field(default_factory=list)


class GraphLink(BaseModel):
    source: str
    target: str
    relation: str
    doc_id: str | None = None
    legacy_chunk_id: str | None = None
    qualifiers: list[dict[str, object]] = Field(default_factory=list)


class GraphArtifact(BaseModel):
    directed: Literal[True]
    multigraph: Literal[True]
    nodes: list[GraphNode]
    links: list[GraphLink]


class SourceUsage(BaseModel):
    chunks: int
    failed_chunks: int
    prompt_tokens: int
    completion_tokens: int


class SourceStats(BaseModel):
    model_config = ConfigDict(extra="allow")

    articles: int
    articles_with_triplets: int
    triplets: int
    indexing_llm: SourceUsage


def read_graph(path: Path) -> GraphArtifact:
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return GraphArtifact.model_validate_json(file.read())


def read_extractions(path: Path) -> list[Extraction]:
    records: list[Extraction] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                records.append(Extraction.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid extraction record") from exc
    return records


def usage_totals(records: list[Extraction]) -> dict[str, int]:
    prompt = sum(record.prompt_tokens for record in records)
    completion = sum(record.completion_tokens for record in records)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def audit_extractions(
    markup_dir: Path, raw_graph: GraphArtifact, document_ids: set[str]
) -> dict[str, object]:
    records = read_extractions(markup_dir / "extractions.jsonl")
    source = SourceStats.model_validate_json(
        (markup_dir / "stats.json").read_text(encoding="utf-8")
    )

    successful: dict[str, Extraction] = {}
    seen_chunks: set[str] = set()

    for record in records:
        doc_id = f"d:{record.doc_id}"
        expected_prefix = f"{record.doc_id}:"

        if doc_id not in document_ids or not record.chunk_id.startswith(expected_prefix):
            raise ValueError(f"Invalid chunk source {record.chunk_id}: {doc_id}")

        seen_chunks.add(record.chunk_id)
        if record.ok:
            if record.chunk_id in successful:
                raise ValueError(f"Duplicate successful chunk {record.chunk_id}")

            successful[record.chunk_id] = record

    graph_counts: Counter[str] = Counter()
    for link in raw_graph.links:
        if link.legacy_chunk_id is None:
            continue

        record = successful.get(link.legacy_chunk_id)
        if record is None or link.doc_id != f"d:{record.doc_id}":
            raise ValueError(f"Edge with an unknown source: {link.legacy_chunk_id}")

        graph_counts[record.chunk_id] += 1

    discrepancies = [
        {
            "legacy_chunk_id": chunk_id,
            "extraction_triplets": len(record.triplets),
            "graph_edges": graph_counts[chunk_id],
        }
        for chunk_id, record in sorted(successful.items())
        if len(record.triplets) != graph_counts[chunk_id]
    ]
    success_records = list(successful.values())
    successful_usage = usage_totals(success_records)
    all_usage = usage_totals(records)

    return {
        "records": len(records),
        "successful_chunks": len(success_records),
        "failed_records": len(records) - len(success_records),
        "unique_chunks": len(seen_chunks),
        "chunks_without_success": sorted(seen_chunks - successful.keys()),
        "articles_with_success": len({record.doc_id for record in success_records}),
        "extraction_triplets": sum(len(record.triplets) for record in success_records),
        "graph_factual_edges": sum(graph_counts.values()),
        "triplet_discrepancies": discrepancies,
        "successful_usage": successful_usage,
        "all_record_usage": all_usage,
        "source_stats": source.model_dump(),
        "source_usage_matches_successful": (
            source.indexing_llm.prompt_tokens == successful_usage["prompt_tokens"]
            and source.indexing_llm.completion_tokens == successful_usage["completion_tokens"]
            and source.indexing_llm.chunks == len(success_records)
        ),
    }
