"""BM25 по общим пассажам, максимум оценки на документ"""

import re
from collections import defaultdict

from rank_bm25 import BM25Okapi

from graph_rag.retrieval.corpus import Corpus
from graph_rag.retrieval.models import Hit, sort_hits


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+|[0-9]+", text.lower())


class LexicalRetriever:
    def __init__(self, corpus: Corpus) -> None:
        self.corpus = corpus
        self.index = BM25Okapi([tokenize(chunk.text) for chunk in corpus.chunks])

    def chunk_scores(self, query: str) -> dict[str, float]:
        tokens = tokenize(query)
        if not tokens:
            return {}
        scores = self.index.get_scores(tokens)
        return {
            chunk.chunk_id: float(score)
            for chunk, score in zip(self.corpus.chunks, scores, strict=True)
        }

    def search(self, query: str, *, top_k: int | None = None) -> list[Hit]:
        return rank_chunks(self.corpus, self.chunk_scores(query), positive_only=True)[:top_k]


def rank_chunks(
    corpus: Corpus, scores: dict[str, float], *, positive_only: bool = False
) -> list[Hit]:
    documents: dict[str, float] = defaultdict(lambda: float("-inf"))
    for chunk_id, score in scores.items():
        if positive_only and score <= 0:
            continue
        doc_id = corpus.by_id[chunk_id].doc_id
        documents[doc_id] = max(documents[doc_id], score)
    return sort_hits(documents)
