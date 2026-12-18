"""Контракт поиска и параметры воспроизводимого запуска"""

import math
import re
from dataclasses import dataclass
from typing import Literal

Method = Literal["vector", "graph", "hybrid", "bm25"]


@dataclass(frozen=True, slots=True)
class Hit:
    doc_id: str
    score: float


@dataclass(frozen=True, slots=True)
class EvidenceChunk:
    chunk_id: str
    doc_id: str
    url: str
    title: str
    published_at: str
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class ContextDocument:
    kind: Literal["document"]
    doc_id: str
    title: str
    url: str
    published_at: str


@dataclass(frozen=True, slots=True)
class ContextTriplet:
    kind: Literal["triplet"]
    doc_id: str
    source: str
    relation: str
    target: str
    legacy_chunk_id: str | None
    qualifiers: list[dict[str, object]]


@dataclass(frozen=True, slots=True)
class PathEdge:
    source: str
    target: str
    relation: str
    doc_id: str
    legacy_chunk_id: str | None
    qualifiers: list[dict[str, object]]


@dataclass(frozen=True, slots=True)
class GraphPath:
    nodes: list[str]
    labels: list[str]
    relations: list[str]
    doc_ids: list[str]
    edges: list[PathEdge]
    score: float


@dataclass(frozen=True, slots=True)
class SearchConfig:
    config_id: str
    method: Method = "hybrid"
    top_k: int = 10
    context_budget: int = 2000
    max_context_docs: int = 5
    graph_variant: Literal["raw", "dedup"] = "dedup"
    max_hops: int = 2
    max_neighbors: int = 12
    max_seeds: int = 6
    max_paths: int = 20
    depth_decay: float = 0.6
    hub_penalty: float = 0.5
    graph_text_weight: float = 1.0
    rrf_constant: int = 60
    include_bm25: bool = False
    abstain_threshold: float | None = None
    context_mode: Literal["passages", "triplets"] = "passages"

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.config_id):
            raise ValueError("config_id must be a simple name, not a path")
        if self.method not in ("vector", "graph", "hybrid", "bm25"):
            raise ValueError("Unknown retrieval method")
        if self.context_mode not in ("passages", "triplets"):
            raise ValueError("Unknown context mode")
        if self.graph_variant not in ("raw", "dedup"):
            raise ValueError("Unknown graph variant")
        for name in ("top_k", "max_context_docs", "max_neighbors", "max_seeds", "max_paths"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.context_budget < 0 or self.rrf_constant < 0 or self.max_hops not in (0, 1, 2):
            raise ValueError("Invalid budget, RRF constant or max_hops (0..2)")
        if not 0 < self.depth_decay <= 1:
            raise ValueError("depth_decay must be in (0, 1]")
        if not math.isfinite(self.hub_penalty) or self.hub_penalty < 0:
            raise ValueError("hub_penalty must be finite and non-negative")
        if not math.isfinite(self.graph_text_weight) or self.graph_text_weight < 0:
            raise ValueError("graph_text_weight must be finite and non-negative")
        if self.abstain_threshold is not None and not 0 <= self.abstain_threshold <= 1:
            raise ValueError("abstain_threshold must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class SearchResult:
    query_id: str
    query: str
    method: Method
    config_id: str
    hits: list[Hit]
    context: list[EvidenceChunk | ContextDocument | ContextTriplet]
    context_text: str
    graph_paths: list[GraphPath]
    context_tokens_estimate: int
    confidence: float
    abstain: bool
    latency_ms: float
    schema_version: int = 1
    context_mode: Literal["passages", "triplets"] = "passages"


def sort_hits(scores: dict[str, float]) -> list[Hit]:
    return sorted(
        (Hit(key, value) for key, value in scores.items()), key=lambda h: (-h.score, h.doc_id)
    )
