import gzip
import json
from pathlib import Path

import pytest

from graph_rag.indexing.corpus import Document
from graph_rag.indexing.graph import normalize_graph


def test_dedup_and_references(tmp_path: Path) -> None:
    doc = Document("d:0", "url", "title", "source", "date", "body")
    graph = {
        "directed": True,
        "multigraph": True,
        "nodes": [
            {
                "id": "d:0",
                "kind": "article",
                "label": "title",
                "source": "source",
                "published_at": "date",
            },
            {"id": "e:0", "kind": "entity", "label": "entity", "docs": [0]},
        ],
        "links": [
            {
                "source": "e:0",
                "target": "d:0",
                "relation": "r",
                "doc": 0,
                "chunk": "0:0",
                "qualifiers": [],
            },
        ],
    }
    graph["links"] = graph["links"] * 2 + [{**graph["links"][0], "chunk": "0:1"}]
    path = tmp_path / "graph.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(graph, stream)

    stats = normalize_graph(tmp_path, [doc], tmp_path / "out")

    assert stats["exact_duplicates"] == 1
    assert stats["dedup_factual_edges"] == 2

    graph["links"][0]["target"] = "missing"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(graph, stream)
    with pytest.raises(ValueError, match="missing node"):
        normalize_graph(tmp_path, [doc], tmp_path / "out")

    graph["links"][0]["target"] = "d:0"
    graph["nodes"][0]["label"] = "wrong"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(graph, stream)
    with pytest.raises(ValueError, match="does not match the corpus"):
        normalize_graph(tmp_path, [doc], tmp_path / "out")
