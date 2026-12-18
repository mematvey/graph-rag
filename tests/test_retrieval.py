import gzip
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from graph_rag.indexing.audit import GraphArtifact
from graph_rag.indexing.corpus import Chunk, Document, sha256_file
from graph_rag.retrieval.cli import read_queries, register_manifest, run_search
from graph_rag.retrieval.context import estimate_tokens, pack_context, render_context
from graph_rag.retrieval.corpus import Corpus
from graph_rag.retrieval.engine import SearchEngine
from graph_rag.retrieval.graph import GraphRanking, GraphRetriever
from graph_rag.retrieval.hybrid import fuse_rankings
from graph_rag.retrieval.lexical import LexicalRetriever, tokenize
from graph_rag.retrieval.models import ContextTriplet, Hit, SearchConfig
from graph_rag.retrieval.vector import (
    VectorRetriever,
    build_embeddings,
    load_embeddings,
    normalize,
)


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, *, query=False):
        self.calls.append((texts, query))
        return np.array([[1.0, 0.0] if query else [1.0, i + 1] for i, _ in enumerate(texts)])


@pytest.fixture
def corpus():
    bodies = [
        "Orion acquired Beacon in 2020. " * 12,
        "Beacon launched Cedar in 2021. " * 12,
        "Cedar supplied Delta in 2022. " * 12,
        "Daily News reports unrelated weather in 2023. " * 12,
    ]
    docs = [
        Document(f"d:{i}", f"https://example.org/{i}", f"Article {i}", "Daily News", "2023", body)
        for i, body in enumerate(bodies)
    ]
    chunks = [
        Chunk(f"p:{i}:{j}", doc.doc_id, doc.body[start:end], start, end)
        for i, doc in enumerate(docs)
        for j, (start, end) in enumerate(((0, 200), (150, len(doc.body))))
    ]
    return Corpus(docs, chunks)


@pytest.fixture
def graph_data():
    labels = ["Orion", "Beacon", "Cedar", "Delta", "Daily News", "2020"]
    nodes = [
        {"id": f"e:{i}", "kind": "entity", "label": label, "docs": [f"d:{min(i, 3)}"]}
        for i, label in enumerate(labels)
    ]
    nodes += [{"id": "s:0", "kind": "source", "label": "Daily News"}]
    edges = [
        ("e:0", "e:1", "acquired", "d:0"),
        ("e:1", "e:2", "launched", "d:1"),
        ("e:2", "e:0", "partnered", "d:2"),
        ("e:0", "e:4", "featured", "d:3"),
        ("e:4", "e:3", "covered", "d:3"),
        ("e:0", "e:5", "dated", "d:0"),
    ]
    return {
        "directed": True,
        "multigraph": True,
        "nodes": nodes,
        "links": [
            {
                "source": a,
                "target": b,
                "relation": r,
                "doc_id": d,
                "legacy_chunk_id": f"{d[2:]}:99",
                "qualifiers": [{"year": "2020"}],
            }
            for a, b, r, d in edges
        ]
        + [{"source": "e:0", "target": "s:0", "relation": "publisher"}],
    }


@pytest.fixture
def index_dir(tmp_path, corpus, graph_data):
    directory = tmp_path / "index"
    directory.mkdir()
    for name, rows in (
        ("documents.jsonl", corpus.documents.values()),
        ("chunks.jsonl", corpus.chunks),
    ):
        (directory / name).write_text(
            "".join(json.dumps(asdict(row)) + "\n" for row in rows), encoding="utf-8"
        )
    for name in ("graph.json.gz", "graph.raw.json.gz"):
        with gzip.open(directory / name, "wt", encoding="utf-8") as stream:
            json.dump(graph_data, stream)
    manifest = {"artifact_hashes": {p.name: sha256_file(p) for p in directory.iterdir()}}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def test_cosine_ranks_unique_documents_after_scoring_all_chunks(corpus):
    matrix = np.array([[1, 0], [1, 0], [0.8, 0.2], [0.9, 0.1], [0, 1], [0, 1], [0, 1], [0, 1]])
    encoder = FakeEncoder()
    retriever = VectorRetriever(corpus, matrix, encoder)
    hits = retriever.search("Orion", top_k=3)
    assert [hit.doc_id for hit in hits] == ["d:0", "d:1", "d:2"]
    assert hits[0].score == pytest.approx(1)
    assert hits[1].score == pytest.approx(0.9 / np.sqrt(0.82))
    assert encoder.calls[0][1] is True
    assert retriever.search("  ") == []
    assert len(encoder.calls) == 1


def test_bm25_and_rrf(corpus):
    assert tokenize("Orion's 2020-21 ACQUISITION") == ["orion", "s", "2020", "21", "acquisition"]
    lexical = LexicalRetriever(corpus)
    assert lexical.search("acquired")[0].doc_id == "d:0"
    assert lexical.search("notincorpus") == []
    ranking = fuse_rankings([[Hit("a", 100), Hit("a", 1), Hit("b", 1)], [Hit("b", 0.1)]])
    assert ranking == [Hit("b", 1 / 62 + 1 / 61), Hit("a", 1 / 61)]
    assert fuse_rankings([[Hit("b", 1)], [Hit("a", 1)]])[0].doc_id == "a"


def test_graph_discovers_cross_document_chain_and_preserves_direction(corpus, graph_data):
    graph_data["links"] = graph_data["links"][:2]
    graph = GraphRetriever(corpus, GraphArtifact.model_validate(graph_data))
    result = graph.rank("Orion", SearchConfig("chain", method="graph"))
    assert result.seeds == ["e:0"]
    assert {hit.doc_id for hit in result.hits} == {"d:0", "d:1"}
    path = next(p for p in result.paths if len(p.edges) == 2)
    assert path.nodes == ["e:0", "e:1", "e:2"]
    assert path.doc_ids == ["d:0", "d:1"]
    assert path.edges[1].legacy_chunk_id == "1:99"
    assert path.edges[0].qualifiers == [{"year": "2020"}]
    reverse = graph.rank("Cedar", SearchConfig("reverse", method="graph"))
    path = next(p for p in reverse.paths if len(p.edges) == 2)
    assert path.nodes == ["e:2", "e:1", "e:0"]
    assert path.edges[0].source == "e:1"
    assert path.edges[0].target == "e:2"


def test_graph_cycles_hubs_duplicate_support_and_pruning(corpus, graph_data):
    graph = GraphRetriever(corpus, GraphArtifact.model_validate(graph_data))
    config = SearchConfig("graph", method="graph")
    result = graph.rank("Orion", config)
    assert all(len(p.nodes) == len(set(p.nodes)) for p in result.paths)
    assert all(not {"e:4", "e:5", "s:0"}.intersection(p.nodes) for p in result.paths)
    assert graph.search("Daily News") == []
    assert graph.search("2020") == []
    assert graph.search("unfindable") == []
    graph_data["links"] *= 3
    duplicate = GraphRetriever(corpus, GraphArtifact.model_validate(graph_data))
    assert duplicate.rank("Orion", config) == result
    pruned = graph.rank("Orion", replace(config, max_neighbors=1, max_hops=1))
    assert len(pruned.paths) == 1
    assert all(len(p.edges) == 1 for p in pruned.paths)


def test_graph_keeps_qualifiers_and_does_not_fall_back_to_lexical(corpus, graph_data):
    edge = graph_data["links"][0]
    graph_data["links"] = [edge, {**edge, "qualifiers": [{"year": "2021"}]}]
    graph = GraphRetriever(corpus, GraphArtifact.model_validate(graph_data))
    paths = graph.rank("Orion", SearchConfig("g", method="graph", max_hops=1)).paths
    assert len(paths) == 2
    assert {p.edges[0].qualifiers[0]["year"] for p in paths} == {"2020", "2021"}
    assert graph.lexical.search("acquired")
    assert not graph.search("acquired")


def test_hybrid_fuses_full_rankings_before_top_k(corpus, graph_data, monkeypatch):
    graph = GraphRetriever(corpus, GraphArtifact.model_validate(graph_data))
    vector = VectorRetriever(corpus, np.tile([1.0, 0.0], (len(corpus.chunks), 1)), FakeEncoder())
    monkeypatch.setattr(vector, "chunk_scores", lambda _: {"p:0:0": 0.9, "p:1:0": 0.8})
    monkeypatch.setattr(
        graph, "rank", lambda *a, **k: GraphRanking([Hit("d:2", 4), Hit("d:1", 3)], [], [])
    )
    engine = SearchEngine(corpus, SearchConfig("h", top_k=1), graph=graph, vector=vector)
    result = engine.search("Orion")
    assert result.hits == [Hit("d:1", 2 / 62)]
    assert {part.doc_id for part in result.context} == {"d:1"}


@pytest.mark.parametrize("budget", [0, 30, 250, 1000, 2000, 4000])
def test_context_budget_provenance_overlap_and_document_diversity(corpus, budget):
    hits = [Hit(doc_id, 1) for doc_id in corpus.documents]
    context = pack_context(corpus, hits, {}, budget=budget, max_docs=3)
    assert estimate_tokens(render_context(context)) <= budget
    assert len({part.doc_id for part in context}) <= 3
    for i, part in enumerate(context):
        assert part.text == corpus.documents[part.doc_id].body[part.start : part.end]
        assert part.chunk_id in corpus.by_id
        for other in context[i + 1 :]:
            assert part.doc_id != other.doc_id or part.end <= other.start or other.end <= part.start
    if budget >= 1000:
        assert [part.doc_id for part in context[:3]] == ["d:0", "d:1", "d:2"]


def test_unicode_budget_counts_metadata_and_duplicate_text():
    body = "Данные о запуске 🚀. " * 50
    docs = [
        Document(f"d:{i}", "https://example.org/пуск", "Пуск", "Source", "2020", body)
        for i in range(2)
    ]
    chunks = [Chunk(f"p:{i}:0", d.doc_id, body, 0, len(body)) for i, d in enumerate(docs)]
    corpus = Corpus(docs, chunks)
    context = pack_context(corpus, [Hit("d:0", 1), Hit("d:1", 0.5)], {}, budget=150, max_docs=2)
    assert estimate_tokens(render_context(context)) <= 150
    assert len(context) == 1
    assert context[0].text == body[: context[0].end]
    assert estimate_tokens(render_context(context)) > estimate_tokens(context[0].text)


def test_abstention_preserves_hits_and_empty_queries_do_not_encode(corpus):
    encoder = FakeEncoder()
    vector = VectorRetriever(corpus, np.tile([0.6, 0.8], (len(corpus.chunks), 1)), encoder)
    config = SearchConfig("v", method="vector", abstain_threshold=0.9)
    engine = SearchEngine(corpus, config, vector=vector)
    result = engine.search("Orion", query_id="q:1")
    assert result.abstain and result.hits and not result.context
    assert result.context_text == "" and result.context_tokens_estimate == 0
    engine.config = replace(config, abstain_threshold=None)
    assert not engine.search("Orion").abstain
    before = len(encoder.calls)
    empty = engine.search(" ")
    assert empty.abstain and not empty.hits and not empty.context
    assert len(encoder.calls) == before


def test_cache_reuse_and_stale_or_corrupt_cache_rejected(index_dir, tmp_path, corpus):
    cache = tmp_path / "cache"
    encoder = FakeEncoder()
    assert build_embeddings(index_dir, cache, encoder=encoder)
    assert not build_embeddings(index_dir, cache, encoder=encoder)
    assert len(encoder.calls) == 1
    index_hash = sha256_file(index_dir / "manifest.json")
    matrix = load_embeddings(corpus, index_hash, cache)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1)
    with pytest.raises(ValueError, match="index_manifest"):
        load_embeddings(corpus, "different", cache)
    manifest_path = cache / "embeddings.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["chunk_ids"].reverse()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="chunk_ids"):
        load_embeddings(corpus, index_hash, cache)
    manifest["chunk_ids"].reverse()
    manifest_path.write_text(json.dumps(manifest))
    with (cache / "embeddings.npy").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_embeddings(corpus, index_hash, cache)


def test_index_validation_and_invalid_vectors(index_dir, corpus):
    assert len(Corpus.load(index_dir).documents) == 4
    with (index_dir / "chunks.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="hash"):
        Corpus.load(index_dir)
    with pytest.raises(ValueError, match="offsets"):
        Corpus(list(corpus.documents.values()), [replace(corpus.chunks[0], text="wrong")])
    for matrix in (np.zeros((2, 2)), np.array([[np.nan, 1]]), np.array([1.0])):
        with pytest.raises(ValueError):
            normalize(matrix)


def test_queries_forbid_gold_duplicate_ids_and_manifest_reuse(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_text('{"query_id":"q:0","query":"Orion","answer":"gold"}\n')
    with pytest.raises(ValueError, match="query_id/query"):
        read_queries(path)
    path.write_text('{"query_id":"q:0","query":"Orion"}\n' * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        read_queries(path)
    manifest = tmp_path / "manifest.json"
    register_manifest(manifest, {"top_k": 10})
    register_manifest(manifest, {"top_k": 10})
    with pytest.raises(ValueError, match="conflict"):
        register_manifest(manifest, {"top_k": 5})


def test_batch_loads_once_and_matches_single_query(index_dir, tmp_path, monkeypatch, capsys):
    queries = tmp_path / "queries.jsonl"
    queries.write_text('{"query_id":"q:0","query":"Orion"}\n{"query_id":"q:1","query":"Cedar"}\n')
    cache = tmp_path / "cache"
    config = SearchConfig("g", method="graph")
    original = SearchEngine.load
    loads = []

    def load(*args):
        loads.append(args)
        return original(*args)

    monkeypatch.setattr(SearchEngine, "load", load)
    run_search(index_dir, cache, config, queries_path=queries)
    assert len(loads) == 1
    results = [json.loads(line) for line in (cache / "g/dev.jsonl").read_text().splitlines()]
    assert [row["query_id"] for row in results] == ["q:0", "q:1"]
    run_search(index_dir, cache, config, query="Orion", query_id="q:0")
    single = json.loads(capsys.readouterr().out)
    assert single["hits"] == results[0]["hits"]
    assert single["context"] == results[0]["context"]
    assert single["graph_paths"] == results[0]["graph_paths"]


def test_failed_batch_preserves_previous_complete_result(index_dir, tmp_path, monkeypatch):
    queries = tmp_path / "queries.jsonl"
    queries.write_text('{"query_id":"q:0","query":"Orion"}\n{"query_id":"q:1","query":"Cedar"}\n')
    cache = tmp_path / "cache"
    config = SearchConfig("atomic", method="graph")
    run_search(index_dir, cache, config, queries_path=queries)
    output = cache / "atomic/dev.jsonl"
    original_bytes = output.read_bytes()
    original_search = SearchEngine.search

    def failing_search(self, query, *, query_id):
        if query_id == "q:1":
            raise RuntimeError("interrupted")
        return original_search(self, query, query_id=query_id)

    monkeypatch.setattr(SearchEngine, "search", failing_search)
    with pytest.raises(RuntimeError, match="interrupted"):
        run_search(index_dir, cache, config, queries_path=queries)
    assert output.read_bytes() == original_bytes
    assert not list(output.parent.glob("tmp*"))


@pytest.mark.parametrize("name", ["documents.jsonl", "graph.json.gz"])
def test_batch_cannot_overwrite_index(index_dir, tmp_path, name):
    queries = tmp_path / "queries.jsonl"
    queries.write_text('{"query_id":"q:0","query":"Orion"}\n')
    output = index_dir / name
    before = output.read_bytes()
    with pytest.raises(ValueError, match="outside the source index"):
        run_search(
            index_dir,
            tmp_path / "cache",
            SearchConfig("protect", method="graph"),
            queries_path=queries,
            output=output,
        )
    assert output.read_bytes() == before


@pytest.mark.parametrize(
    "changes",
    [
        {"max_hops": 3},
        {"max_seeds": 0},
        {"config_id": "../escape"},
        {"context_budget": -1},
        {"depth_decay": float("nan")},
        {"abstain_threshold": 1.1},
        {"hub_penalty": float("inf")},
    ],
)
def test_invalid_config(changes):
    with pytest.raises(ValueError):
        replace(SearchConfig("test"), **changes)


def test_triplet_context_preserves_ranking_and_budget(corpus, graph_data):
    graph = GraphRetriever(corpus, GraphArtifact.model_validate(graph_data))
    baseline = SearchEngine(corpus, SearchConfig("base", method="graph"), graph=graph)
    compact = SearchEngine(
        corpus, SearchConfig("compact", method="graph", context_mode="triplets"), graph=graph
    )

    original = baseline.search("Orion acquired Beacon")
    result = compact.search("Orion acquired Beacon")

    assert result.hits == original.hits
    assert estimate_tokens(result.context_text) == result.context_tokens_estimate <= 2000
    assert any(isinstance(part, ContextTriplet) for part in result.context)
    assert '"year": "2020"' in result.context_text
    assert all(not hasattr(part, "start") for part in result.context)


def test_graph_bm25_fusion_changes_ranking(corpus, graph_data):
    graph = GraphRetriever(corpus, GraphArtifact.model_validate(graph_data))
    config = SearchConfig("combined", method="graph", include_bm25=True)
    engine = SearchEngine(corpus, config, graph=graph)
    query = "Orion acquired Beacon"

    result = engine.search(query)
    lexical = engine.lexical.search(query)
    graph_hits = graph.rank(query, config, lexical_hits=lexical).hits

    assert result.hits == fuse_rankings([graph_hits, lexical], constant=config.rrf_constant)[:10]


def test_vector_bm25_uses_both_rankings(corpus):
    matrix = np.array([[0, 1], [0, 1], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [0, 1]])
    vector = VectorRetriever(corpus, matrix, FakeEncoder())
    config = SearchConfig("vector-lexical", method="vector", include_bm25=True)
    engine = SearchEngine(corpus, config, vector=vector)

    result = engine.search("Orion acquired Beacon")
    expected = fuse_rankings(
        [vector.search("Orion acquired Beacon"), engine.lexical.search("Orion acquired Beacon")]
    )

    assert result.hits == expected[: config.top_k]
    assert result.hits != vector.search("Orion acquired Beacon")[: config.top_k]
