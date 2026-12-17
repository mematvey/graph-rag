"""Упаковка первичного текста с точными смещениями и общим бюджетом"""

from dataclasses import replace

from graph_rag.indexing.corpus import Chunk
from graph_rag.retrieval.corpus import Corpus
from graph_rag.retrieval.models import EvidenceChunk, Hit


def render_context(context: list[EvidenceChunk]) -> str:
    return "\n\n".join(
        f"[{part.doc_id} | {part.chunk_id} | {part.start}:{part.end}]\n"
        f"{part.title}\n{part.url}\nPublished: {part.published_at}\n{part.text}"
        for part in context
    )


def estimate_tokens(text: str) -> int:
    return (len(text.encode("utf-8")) + 3) // 4


def uncovered(chunk: Chunk, context: list[EvidenceChunk]) -> list[tuple[int, int]]:
    intervals = [(chunk.start, chunk.end)]
    for part in context:
        if part.doc_id != chunk.doc_id:
            continue
        remaining = []
        for start, end in intervals:
            if part.end <= start or part.start >= end:
                remaining.append((start, end))
            else:
                if start < part.start:
                    remaining.append((start, part.start))
                if part.end < end:
                    remaining.append((part.end, end))
        intervals = remaining
    return intervals


def pack_context(
    corpus: Corpus,
    hits: list[Hit],
    chunk_scores: dict[str, float],
    *,
    budget: int,
    max_docs: int,
) -> list[EvidenceChunk]:
    if budget < 0 or max_docs < 1:
        raise ValueError("Invalid context budget or document limit")
    candidates = [
        sorted(
            corpus.by_doc[hit.doc_id], key=lambda c: (-chunk_scores.get(c.chunk_id, 0), c.chunk_id)
        )
        for hit in hits[:max_docs]
    ]
    result: list[EvidenceChunk] = []
    seen_text: set[str] = set()
    # Сначала по одному отрывку от каждой статьи, затем дополнительные пассажи.
    for round_index in range(max((len(chunks) for chunks in candidates), default=0)):
        for doc_index, chunks in enumerate(candidates):
            if round_index >= len(chunks):
                continue
            chunk = chunks[round_index]
            doc = corpus.documents[chunk.doc_id]
            intervals = uncovered(chunk, result)
            if not intervals:
                continue
            start, end = max(intervals, key=lambda span: (span[1] - span[0], -span[0]))
            text = doc.body[start:end]
            canonical = " ".join(text.lower().split())
            if not canonical or canonical in seen_text:
                continue
            part = EvidenceChunk(
                chunk.chunk_id, doc.doc_id, doc.url, doc.title, doc.published_at, text, start, end
            )
            current_cost = estimate_tokens(render_context(result))
            slots = len(candidates) - doc_index if round_index == 0 else 1
            allowance = current_cost + (budget - current_cost) // slots
            low, high = 0, len(text)
            while low < high:
                middle = (low + high + 1) // 2
                preview = replace(part, text=text[:middle], end=start + middle)
                if estimate_tokens(render_context([*result, preview])) <= allowance:
                    low = middle
                else:
                    high = middle - 1
            if low < len(text):
                boundary = text.rfind(" ", 0, low + 1)
                low = boundary if boundary > 0 else low
            clipped = text[:low].rstrip()
            if not clipped:
                continue
            part = replace(part, text=clipped, end=start + len(clipped))
            result.append(part)
            seen_text.add(canonical)
            seen_text.add(" ".join(clipped.lower().split()))
    return result
