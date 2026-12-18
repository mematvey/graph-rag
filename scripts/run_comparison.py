"""Повторяет сравнение на фиксированном split с общими кешами поиска"""

import argparse
import json
import os
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal

import numpy as np

from graph_rag.evaluation.experiment import score_run
from graph_rag.indexing.corpus import sha256_file
from graph_rag.retrieval.cli import Query, read_queries, register_manifest
from graph_rag.retrieval.corpus import Corpus, verify_index
from graph_rag.retrieval.engine import SearchEngine, search_manifest
from graph_rag.retrieval.graph import GraphRanking, GraphRetriever
from graph_rag.retrieval.lexical import LexicalRetriever
from graph_rag.retrieval.models import Hit, SearchConfig
from graph_rag.retrieval.vector import Matrix, SentenceEncoder, VectorRetriever, load_embeddings


def configurations() -> list[SearchConfig]:
    configs = [
        SearchConfig("v-2000", method="vector"),
        SearchConfig("g-2000", method="graph"),
        SearchConfig("hvg-2000", method="hybrid"),
        SearchConfig("h-2000", method="hybrid", include_bm25=True),
        SearchConfig("bm25-2000", method="bm25"),
        SearchConfig("v-bm25-2000", method="vector", include_bm25=True),
        SearchConfig("g-bm25-2000", method="graph", include_bm25=True),
    ]
    for config in list(configs):
        if config.method in ("graph", "hybrid"):
            configs.append(
                replace(
                    config,
                    config_id=config.config_id.replace("-2000", "-triplets"),
                    context_mode="triplets",
                )
            )

    for prefix in ("v", "g", "h"):
        base = next(config for config in configs if config.config_id == f"{prefix}-2000")
        for budget in (1000, 4000):
            configs.append(replace(base, config_id=f"{prefix}-{budget}", context_budget=budget))

    base = next(config for config in configs if config.config_id == "h-2000")
    configs.extend(
        [
            replace(base, config_id="h-prune-2000", max_seeds=4, max_neighbors=6, max_hops=1),
            replace(base, config_id="h-abstain-2000", abstain_threshold=0.64),
            SearchConfig("g-raw-2000", method="graph", graph_variant="raw"),
        ]
    )
    return configs


class CachedVector(VectorRetriever):
    query: str | None = None
    scores: dict[str, float]

    def chunk_scores(self, query: str) -> dict[str, float]:
        if query != self.query:
            self.scores = super().chunk_scores(query)
            self.query = query

        return self.scores


class QueryEncoder:
    def __init__(self, queries: Sequence[str]) -> None:
        texts = list(dict.fromkeys(query.strip() for query in queries))
        encoded = SentenceEncoder().encode(texts, query=True)
        self.vectors = dict(zip(texts, encoded, strict=True))

    def encode(self, texts: Sequence[str], query: bool = False) -> Matrix:
        if not query:
            raise ValueError("Query encoder only accepts query texts")

        return np.stack([self.vectors[text] for text in texts])


class CachedLexical(LexicalRetriever):
    query: str | None = None
    scores: dict[str, float]

    def chunk_scores(self, query: str) -> dict[str, float]:
        if query != self.query:
            self.scores = super().chunk_scores(query)
            self.query = query

        return self.scores


class CachedGraph(GraphRetriever):
    query: str | None = None
    rankings: dict[tuple[int, int, int, float, float, float], GraphRanking]

    def rank(
        self, query: str, config: SearchConfig, lexical_hits: list[Hit] | None = None
    ) -> GraphRanking:
        if query != self.query:
            self.rankings = {}
            self.query = query

        key = (
            config.max_seeds,
            config.max_hops,
            config.max_neighbors,
            config.depth_decay,
            config.hub_penalty,
            config.graph_text_weight,
        )
        if key not in self.rankings:
            self.rankings[key] = super().rank(query, config, lexical_hits=lexical_hits)

        return self.rankings[key]


def resume_prefix(paths: list[Path], queries: list[Query]) -> int:
    offsets_by_path: list[list[int]] = []
    for path in paths:
        offsets = [0]
        if path.exists():
            with path.open("rb") as stream:
                for query in queries:
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    if row["query_id"] != query.query_id or row["query"] != query.query.strip():
                        raise ValueError(f"Invalid query prefix in {path}")
                    offsets.append(stream.tell())
        offsets_by_path.append(offsets)

    completed = min(len(offsets) - 1 for offsets in offsets_by_path)
    for path, offsets in zip(paths, offsets_by_path, strict=True):
        if path.exists():
            with path.open("r+b") as stream:
                stream.truncate(offsets[completed])

    return completed


def run(split: Literal["dev", "test"], selected: list[str] | None = None) -> None:
    index = Path("data/index")
    retrieval = Path("data/retrieval")
    evaluation = Path("data/evaluation")
    queries_path = evaluation / f"queries.{split}.jsonl"
    queries = read_queries(queries_path)
    configs = [
        config for config in configurations() if selected is None or config.config_id in selected
    ]
    if not configs:
        raise ValueError("No matching configurations")

    pending = []
    for config in configs:
        result = retrieval / config.config_id / f"{split}.jsonl"
        manifest = search_manifest(index, retrieval, config)
        run_manifest = {
            **manifest,
            "queries_sha256": sha256_file(queries_path),
            "query_count": len(queries),
            "split": split,
            "latency_scope": "shared per-query caches; not a standalone timing benchmark",
        }
        if config.method in ("vector", "hybrid"):
            run_manifest["query_encoding"] = "batched, same pinned encoder and query instruction"

        if (result.exists() or result.with_suffix(".tmp").exists()) and (
            not (result.parent / "manifest.json").exists()
            or not result.with_suffix(".manifest.json").exists()
        ):
            raise ValueError(f"Existing result without matching manifests: {result}")

        register_manifest(result.parent / "manifest.json", manifest)
        register_manifest(result.with_suffix(".manifest.json"), run_manifest)
        if not result.exists():
            pending.append(config)

    if pending:
        corpus = Corpus.load(index)
        vector = None
        if any(c.method in ("vector", "hybrid") for c in pending):
            index_hash = verify_index(index, ["documents.jsonl", "chunks.jsonl"])
            print(f"{split}: encoding {len(queries)} questions", flush=True)
            vector = CachedVector(
                corpus,
                load_embeddings(corpus, index_hash, retrieval),
                QueryEncoder([query.query for query in queries]),
            )
        lexical = CachedLexical(corpus)
        graph = (
            CachedGraph.load(corpus, index, "dedup")
            if any(c.method in ("graph", "hybrid") and c.graph_variant == "dedup" for c in pending)
            else None
        )
        raw_graph = (
            CachedGraph.load(corpus, index, "raw")
            if any(c.graph_variant == "raw" for c in pending)
            else None
        )
        engines = []
        for config in pending:
            engine = SearchEngine(
                corpus,
                config,
                vector=vector if config.method in ("vector", "hybrid") else None,
                graph=(raw_graph if config.graph_variant == "raw" else graph)
                if config.method in ("graph", "hybrid")
                else None,
            )
            engine.lexical = lexical
            engines.append(engine)

        temporary_paths = [retrieval / c.config_id / f"{split}.tmp" for c in pending]
        completed = resume_prefix(temporary_paths, queries)
        print(
            f"{split}: {len(queries)} queries, {len(engines)} configurations, resume {completed}",
            flush=True,
        )
        with ExitStack() as stack:
            streams = [
                stack.enter_context(path.open("a", encoding="utf-8")) for path in temporary_paths
            ]
            for position, query in enumerate(queries[completed:], completed + 1):
                for engine, stream in zip(engines, streams, strict=True):
                    result = engine.search(query.query, query_id=query.query_id)
                    stream.write(
                        json.dumps(asdict(result), ensure_ascii=False, allow_nan=False) + "\n"
                    )

                if position % 100 == 0 or position == len(queries):
                    print(f"{split}: {position}/{len(queries)}", flush=True)

        for config in pending:
            path = retrieval / config.config_id / f"{split}.jsonl"
            os.replace(path.with_suffix(".tmp"), path)

    for config in configs:
        result = retrieval / config.config_id / f"{split}.jsonl"
        output = (
            evaluation / config.config_id
            if split == "test"
            else evaluation / "dev" / config.config_id
        )
        score_run(evaluation / f"gold.{split}.jsonl", result, output)
        print(f"Scored {split}: {config.config_id}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сравнение методов поиска на фиксированном split")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--config-id", action="append")
    args = parser.parse_args()
    run(args.split, args.config_id)
