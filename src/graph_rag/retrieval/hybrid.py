"""Объединение полных ранжировок Reciprocal Rank Fusion"""

from collections import defaultdict
from collections.abc import Sequence

from graph_rag.retrieval.models import Hit, sort_hits


def fuse_rankings(rankings: Sequence[Sequence[Hit]], *, constant: int = 60) -> list[Hit]:
    if constant < 0:
        raise ValueError("RRF constant must be non-negative")
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        seen: set[str] = set()
        for hit in ranking:
            if hit.doc_id in seen:
                continue
            seen.add(hit.doc_id)
            scores[hit.doc_id] += 1 / (constant + len(seen))
    return sort_hits(scores)
