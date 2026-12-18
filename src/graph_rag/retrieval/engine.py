"""Один загруженный индекс для одиночных и пакетных запросов"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from graph_rag.indexing.corpus import sha256_file
from graph_rag.retrieval.context import estimate_tokens, pack_context, render_context
from graph_rag.retrieval.corpus import Corpus, verify_index
from graph_rag.retrieval.graph import GraphRetriever, terms
from graph_rag.retrieval.hybrid import fuse_rankings
from graph_rag.retrieval.lexical import LexicalRetriever, rank_chunks
from graph_rag.retrieval.models import (
    ContextDocument,
    ContextTriplet,
    EvidenceChunk,
    GraphPath,
    Hit,
    SearchConfig,
    SearchResult,
)
from graph_rag.retrieval.vector import SentenceEncoder, VectorRetriever, load_embeddings

ALGORITHM_VERSION = 1


class SearchEngine:
    def __init__(
        self,
        corpus: Corpus,
        config: SearchConfig,
        *,
        vector: VectorRetriever | None = None,
        graph: GraphRetriever | None = None,
    ) -> None:
        if config.method in ("vector", "hybrid") and vector is None:
            raise ValueError("Vector index required")
        if config.method in ("graph", "hybrid") and graph is None:
            raise ValueError("Graph index required")
        self.corpus = corpus
        self.config = config
        self.vector = vector
        self.graph = graph
        self.lexical = graph.lexical if graph is not None else LexicalRetriever(corpus)

    @classmethod
    def load(cls, index_dir: Path, retrieval_dir: Path, config: SearchConfig) -> SearchEngine:
        corpus = Corpus.load(index_dir)
        vector = None
        graph = None
        if config.method in ("vector", "hybrid"):
            index_hash = verify_index(index_dir, ["documents.jsonl", "chunks.jsonl"])
            embeddings = load_embeddings(corpus, index_hash, retrieval_dir)
            vector = VectorRetriever(corpus, embeddings, SentenceEncoder())
        if config.method in ("graph", "hybrid") or config.context_mode == "triplets":
            graph = GraphRetriever.load(corpus, index_dir, config.graph_variant)
        return cls(corpus, config, vector=vector, graph=graph)

    def search(self, query: str, *, query_id: str = "interactive") -> SearchResult:
        started = perf_counter()
        config = self.config
        query = query.strip()
        vector_scores = self.vector.chunk_scores(query) if self.vector is not None and query else {}
        lexical_scores = self.lexical.chunk_scores(query)
        vector_hits = rank_chunks(self.corpus, vector_scores)
        lexical_hits = rank_chunks(self.corpus, lexical_scores, positive_only=True)
        paths: list[GraphPath] = []
        graph_hits: list[Hit] = []
        if self.graph is not None and query:
            graph_result = self.graph.rank(query, config, lexical_hits=lexical_hits)
            graph_hits = graph_result.hits
            paths = graph_result.paths
        if config.method == "hybrid" or (
            config.include_bm25 and config.method in ("vector", "graph")
        ):
            rankings = (
                [vector_hits, graph_hits]
                if config.method == "hybrid"
                else [vector_hits if config.method == "vector" else graph_hits]
            )
            if config.include_bm25:
                rankings.append(lexical_hits)
            hits = fuse_rankings(rankings, constant=config.rrf_constant)
        else:
            hits = {"vector": vector_hits, "graph": graph_hits, "bm25": lexical_hits}[config.method]
        hits = hits[: config.top_k]
        selected = {hit.doc_id for hit in hits}
        paths = select_paths(paths, hits, config.max_paths)
        confidence = 0.0
        if hits:
            if config.method in ("vector", "hybrid"):
                confidence = max(0.0, min(1.0, max(vector_scores.values(), default=0.0)))
            else:
                confidence = hits[0].score / (1 + hits[0].score)
            confidence *= min(1.0, len(hits) / 2)
        abstain = not hits or (
            config.abstain_threshold is not None and confidence < config.abstain_threshold
        )
        passage_scores = vector_scores if config.method in ("vector", "hybrid") else lexical_scores
        if config.context_mode == "passages" and config.method in ("graph", "hybrid"):
            support: dict[str, set[str]] = {}
            for path in paths:
                labels = terms(" ".join([*path.labels, *path.relations]))
                for doc_id in path.doc_ids:
                    support.setdefault(doc_id, set()).update(labels)
            passage_scores = dict(passage_scores)
            for doc_id in selected:
                for chunk in self.corpus.by_doc[doc_id]:
                    labels = support.get(doc_id, set())
                    bonus = len(terms(chunk.text) & labels) / max(1, len(labels))
                    passage_scores[chunk.chunk_id] = passage_scores.get(chunk.chunk_id, 0) + bonus
        context: list[EvidenceChunk | ContextDocument | ContextTriplet]
        if abstain:
            context, text = [], ""
        elif config.context_mode == "triplets":
            triplets, text = pack_triplets(self.corpus, hits, self.graph, config, query)
            context = list(triplets)
        else:
            passages = pack_context(
                self.corpus,
                hits,
                passage_scores,
                budget=config.context_budget,
                max_docs=config.max_context_docs,
            )
            context = list(passages)
            text = render_context(passages)

        return SearchResult(
            query_id,
            query,
            config.method,
            config.config_id,
            hits,
            context,
            text,
            paths,
            estimate_tokens(text),
            confidence,
            abstain,
            (perf_counter() - started) * 1000,
            context_mode=config.context_mode,
        )


def select_paths(paths: list[GraphPath], hits: list[Hit], limit: int) -> list[GraphPath]:
    selected: list[GraphPath] = []
    for hit in hits:
        match = next((p for p in paths if hit.doc_id in p.doc_ids and p not in selected), None)
        if match is not None:
            selected.append(match)
        if len(selected) == limit:
            return selected
    doc_ids = {hit.doc_id for hit in hits}
    for path in paths:
        if path not in selected and doc_ids.intersection(path.doc_ids):
            selected.append(path)
        if len(selected) == limit:
            break
    return selected


def search_manifest(
    index_dir: Path, retrieval_dir: Path, config: SearchConfig
) -> dict[str, object]:
    manifest: dict[str, object] = {
        "schema_version": 1,
        "algorithm_version": ALGORITHM_VERSION,
        "implementation_sha256": implementation_hash(),
        "config": asdict(config),
        "index_manifest_sha256": sha256_file(index_dir / "manifest.json"),
        "token_estimator": "ceil(utf8_bytes(context_text)/4)",
    }
    if config.method in ("vector", "hybrid"):
        manifest["embeddings_manifest_sha256"] = sha256_file(retrieval_dir / "embeddings.json")
    return manifest


def implementation_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def pack_triplets(
    corpus: Corpus,
    hits: list[Hit],
    graph: GraphRetriever | None,
    config: SearchConfig,
    query: str,
) -> tuple[list[ContextDocument | ContextTriplet], str]:
    context: list[ContextDocument | ContextTriplet] = []
    lines: list[str] = []
    if graph is None:
        return context, ""
    query_terms = terms(query)
    for hit in hits[: config.max_context_docs]:
        doc = corpus.documents[hit.doc_id]
        header = f"[{doc.doc_id}] {doc.title}\n{doc.url}\nPublished: {doc.published_at}"
        candidates = {}
        for edge in graph.edges_by_doc.get(doc.doc_id, []):
            source = graph.nodes[edge.source].label
            target = graph.nodes[edge.target].label
            qualifiers = json.dumps(edge.qualifiers, ensure_ascii=False, sort_keys=True)
            key = (
                edge.source,
                edge.relation,
                edge.target,
                edge.legacy_chunk_id or "",
                qualifiers,
            )
            relevance = len(query_terms & terms(f"{source} {edge.relation} {target}"))
            candidates[key] = (relevance, edge, source, target, qualifiers)
        ranked = sorted(candidates.items(), key=lambda item: (-item[1][0], item[0]))
        added = 0
        for _, (_, edge, source, target, qualifiers) in ranked:
            line = (
                f"[{doc.doc_id} | {edge.legacy_chunk_id}] "
                f"{source} | {edge.relation} | {target} | {qualifiers}"
            )
            additions = [header, line] if added == 0 else [line]
            if estimate_tokens("\n".join([*lines, *additions])) > config.context_budget:
                continue
            if added == 0:
                context.append(
                    ContextDocument("document", doc.doc_id, doc.title, doc.url, doc.published_at)
                )
            context.append(
                ContextTriplet(
                    "triplet",
                    doc.doc_id,
                    source,
                    edge.relation,
                    target,
                    edge.legacy_chunk_id,
                    edge.qualifiers,
                )
            )
            lines.extend(additions)
            added += 1
            if added == 3:
                break
    return context, "\n".join(lines)
