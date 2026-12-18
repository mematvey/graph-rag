"""Проверка и нормализация графа разметки"""

import gzip
import json
from pathlib import Path

from graph_rag.indexing.corpus import Document


def normalize_graph(
    markup_dir: Path, documents: list[Document], output_dir: Path
) -> dict[str, int]:
    """Проверить соответствие корпусу и записать исходный и очищенный графы"""
    with gzip.open(markup_dir / "graph.json.gz", "rt", encoding="utf-8") as stream:
        graph = json.load(stream)

    if graph.get("directed") is not True or graph.get("multigraph") is not True:
        raise ValueError("Graph must be a directed multigraph")

    docs = {doc.doc_id: doc for doc in documents}
    if len(docs) != len(documents):
        raise ValueError("Duplicate document identifiers")

    ids: set[str] = set()
    articles: set[str] = set()
    for node in graph["nodes"]:
        node_id = node["id"]
        if node_id in ids:
            raise ValueError(f"Duplicate node: {node_id}")

        ids.add(node_id)
        if node["kind"] == "article":
            doc = docs.get(node_id)
            if doc is None or (node["label"], node["source"], node["published_at"]) != (
                doc.title,
                doc.source,
                doc.published_at,
            ):
                raise ValueError(f"Article does not match the corpus: {node_id}")

            articles.add(node_id)
            node["doc_id"] = node_id
            node["url"] = doc.url
        elif node["kind"] == "entity":
            converted = []

            for value in node["docs"]:
                if type(value) is not int or f"d:{value}" not in docs:
                    raise ValueError(f"Unknown entity document: {value}")

                converted.append(f"d:{value}")

            node["docs"] = converted

    if articles != set(docs):
        raise ValueError("Graph articles do not match the corpus")

    seen: set[str] = set()
    dedup = []
    factual = duplicates = self_loops = 0

    for edge in graph["links"]:
        if edge["source"] not in ids or edge["target"] not in ids:
            raise ValueError("Edge references a missing node")

        self_loops += edge["source"] == edge["target"]
        if "doc" in edge:
            value = edge.pop("doc")
            if type(value) is not int or f"d:{value}" not in docs:
                raise ValueError(f"Unknown edge document: {value}")

            edge["doc_id"] = f"d:{value}"
            edge["legacy_chunk_id"] = edge.pop("chunk")
            factual += 1
            key = json.dumps(
                [
                    edge["source"],
                    edge["target"],
                    edge["relation"],
                    edge["doc_id"],
                    edge["legacy_chunk_id"],
                    edge.get("qualifiers", []),
                ],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            if key in seen:
                duplicates += 1
                continue

            seen.add(key)

        dedup.append(edge)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in (("graph.raw.json.gz", graph), ("graph.json.gz", {**graph, "links": dedup})):
        data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        with (output_dir / name).open("wb") as stream:
            with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed:
                compressed.write(data)
    return {
        "nodes": len(ids),
        "edges": len(graph["links"]),
        "factual_edges": factual,
        "dedup_edges": len(dedup),
        "dedup_factual_edges": factual - duplicates,
        "exact_duplicates": duplicates,
        "self_loops": self_loops,
    }
