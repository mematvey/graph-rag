"""Ограниченный обход семантических связей с происхождением фактов"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from graph_rag.indexing.audit import GraphArtifact, GraphLink, read_graph
from graph_rag.retrieval.corpus import Corpus, verify_index
from graph_rag.retrieval.lexical import LexicalRetriever, tokenize
from graph_rag.retrieval.models import GraphPath, Hit, PathEdge, SearchConfig, sort_hits

STOP_WORDS = frozenset(
    "a an and are as at be by for from had has have how in is it its of on or that the "
    "their these they this to was were what when where which who with would did does do".split()
)


def terms(text: str) -> set[str]:
    return set(tokenize(text)) - STOP_WORDS


def edge_key(edge: GraphLink) -> tuple[str, str, str, str, str, str]:
    return (
        edge.source,
        edge.target,
        edge.relation,
        edge.doc_id or "",
        edge.legacy_chunk_id or "",
        json.dumps(edge.qualifiers, sort_keys=True, ensure_ascii=False),
    )


@dataclass(frozen=True, slots=True)
class GraphRanking:
    hits: list[Hit]
    paths: list[GraphPath]
    seeds: list[str]


class GraphRetriever:
    def __init__(self, corpus: Corpus, graph: GraphArtifact) -> None:
        self.corpus = corpus
        self.lexical = LexicalRetriever(corpus)
        self.nodes = {node.id: node for node in graph.nodes}
        if len(self.nodes) != len(graph.nodes):
            raise ValueError("Duplicate graph node ID")
        self.entities = {key: node for key, node in self.nodes.items() if node.kind == "entity"}
        self.names = {key: " ".join(tokenize(node.label)) for key, node in self.entities.items()}
        self.name_terms = {key: terms(node.label) for key, node in self.entities.items()}
        publishers = {" ".join(tokenize(doc.source)) for doc in corpus.documents.values()}
        self.blocked = {
            key
            for key, name in self.names.items()
            if name in publishers or not any(char.isalpha() for char in name)
        }
        self.postings: dict[str, set[str]] = defaultdict(set)
        self.adjacency: dict[str, list[GraphLink]] = defaultdict(list)
        self.edges_by_doc: dict[str, list[GraphLink]] = defaultdict(list)
        for key, node in self.entities.items():
            if not set(node.docs) <= corpus.documents.keys():
                raise ValueError(f"Unknown entity document: {key}")
            for term in self.name_terms[key]:
                self.postings[term].add(key)
        for edge in graph.links:
            if edge.source not in self.nodes or edge.target not in self.nodes:
                raise ValueError("Unknown graph endpoint")
            if edge.doc_id is not None and edge.doc_id not in corpus.documents:
                raise ValueError("Unknown graph evidence document")
            if edge.doc_id and edge.source in self.entities and edge.target in self.entities:
                self.edges_by_doc[edge.doc_id].append(edge)
                self.adjacency[edge.source].append(edge)
                if edge.target != edge.source:
                    self.adjacency[edge.target].append(edge)
        self.degree = {
            key: len({edge.target if edge.source == key else edge.source for edge in edges})
            for key, edges in self.adjacency.items()
        }

    @classmethod
    def load(cls, corpus: Corpus, index_dir: Path, variant: str) -> GraphRetriever:
        name = "graph.raw.json.gz" if variant == "raw" else "graph.json.gz"
        verify_index(index_dir, [name])
        return cls(corpus, read_graph(index_dir / name))

    def specificity(self, node_id: str, penalty: float) -> float:
        frequency = len(self.entities[node_id].docs)
        degree = self.degree.get(node_id, 0)
        return 1 / (1 + penalty * (math.log1p(frequency) + math.log1p(degree)))

    def find_seeds(self, query: str, limit: int) -> list[str]:
        query_terms = terms(query)
        normalized = " " + " ".join(tokenize(query)) + " "
        candidates = set().union(*(self.postings.get(term, set()) for term in query_terms))
        scored: list[tuple[float, str]] = []
        for key in candidates - self.blocked:
            label_terms = self.name_terms[key]
            overlap = len(query_terms & label_terms)
            exact = bool(self.names[key]) and f" {self.names[key]} " in normalized
            if not exact and (overlap < 2 or overlap / max(1, len(label_terms)) < 0.75):
                continue
            score = (2 * exact + overlap / max(1, len(label_terms))) * math.log2(2 + overlap)
            score *= self.specificity(key, 0.15)
            scored.append((score, key))
        scored.sort(key=lambda item: (-item[0], item[1]))
        selected: list[str] = []
        selected_names: list[str] = []
        for _, key in scored:
            name = self.names[key]
            if any(f" {name} " in f" {existing} " for existing in selected_names):
                continue
            selected.append(key)
            selected_names.append(name)
            if len(selected) == limit:
                break
        return selected

    def rank(
        self, query: str, config: SearchConfig, *, lexical_hits: list[Hit] | None = None
    ) -> GraphRanking:
        seeds = self.find_seeds(query, config.max_seeds)
        query_terms = terms(query)
        if lexical_hits is None:
            lexical_hits = self.lexical.search(query)
        max_score = max((hit.score for hit in lexical_hits), default=1.0)
        affinity = {hit.doc_id: hit.score / max_score for hit in lexical_hits}
        contributions: dict[str, dict[tuple[str, ...], float]] = defaultdict(dict)
        paths: list[GraphPath] = []
        for seed in seeds:
            weight = self.specificity(seed, config.hub_penalty)
            for doc_id in self.entities[seed].docs:
                contributions[doc_id][(seed,)] = weight
            frontier: list[tuple[list[str], list[PathEdge], float]] = [([seed], [], weight)]
            for depth in range(1, config.max_hops + 1):
                following: list[tuple[list[str], list[PathEdge], float]] = []
                for visited, trail, path_weight in frontier:
                    current = visited[-1]
                    neighbors: list[tuple[float, GraphLink, str]] = []
                    for edge in self.adjacency.get(current, []):
                        target = edge.target if edge.source == current else edge.source
                        if target in visited or target in self.blocked:
                            continue
                        relevance = len(
                            query_terms & (terms(edge.relation) | self.name_terms[target])
                        )
                        quality = (1 + relevance) * self.specificity(target, config.hub_penalty)
                        quality *= 1 + config.graph_text_weight * affinity.get(edge.doc_id or "", 0)
                        neighbors.append((quality, edge, target))
                    neighbors.sort(key=lambda item: (-item[0], edge_key(item[1])))
                    unique: set[tuple[str, str, str, str, str, str]] = set()
                    for quality, edge, target in neighbors:
                        key = edge_key(edge)
                        if key in unique:
                            continue
                        unique.add(key)
                        if len(unique) > config.max_neighbors:
                            break
                        if edge.doc_id is None:
                            continue
                        score = path_weight * config.depth_decay * quality
                        support = (seed, *key)
                        previous = contributions[edge.doc_id].get(support, 0)
                        contributions[edge.doc_id][support] = max(score, previous)
                        evidence = PathEdge(
                            edge.source,
                            edge.target,
                            edge.relation,
                            edge.doc_id,
                            edge.legacy_chunk_id,
                            edge.qualifiers,
                        )
                        chain = [*visited, target]
                        edges = [*trail, evidence]
                        paths.append(
                            GraphPath(
                                chain,
                                [self.entities[key].label for key in chain],
                                [link.relation for link in edges],
                                list(dict.fromkeys(link.doc_id for link in edges)),
                                edges,
                                score,
                            )
                        )
                        following.append((chain, edges, score))
                frontier = following
        scores = {
            doc_id: sum(support.values())
            / math.sqrt(len(support))
            * (1 + config.graph_text_weight * affinity.get(doc_id, 0))
            for doc_id, support in contributions.items()
        }
        paths.sort(key=lambda path: (-path.score, path.nodes, path.doc_ids, path.relations))
        return GraphRanking(sort_hits(scores), paths, seeds)

    def search(self, query: str, *, top_k: int = 10) -> list[Hit]:
        return self.rank(query, SearchConfig("graph", method="graph", top_k=top_k)).hits[:top_k]
