"""Команды подготовки и проверки локального индекса"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from graph_rag.indexing.audit import audit_extractions, read_graph
from graph_rag.indexing.corpus import (
    CORPUS_ARTICLE_COUNT,
    DATASET_HASHES,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    REVISION,
    download_dataset,
    load_documents,
    sha256_file,
    write_corpus,
)
from graph_rag.indexing.graph import normalize_graph

ARTIFACT_FILES = (
    "documents.jsonl",
    "chunks.jsonl",
    "graph.raw.json.gz",
    "graph.json.gz",
)
SOURCE_FILES = ("graph.json.gz", "extractions.jsonl", "stats.json")
MANIFEST_NAME = "manifest.json"


def write_manifest(path: Path, manifest: dict[str, object]) -> None:
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def publish_index(staged_dir: Path, output_dir: Path, backup: Path) -> None:
    """Заменяет исключительно каталог артефактов индексатора"""
    if not output_dir.exists():
        staged_dir.rename(output_dir)
        return

    if not output_dir.is_dir() or output_dir.is_symlink():
        raise ValueError(f"Invalid index directory: {output_dir}")

    managed_files = {*ARTIFACT_FILES, MANIFEST_NAME}
    for path in output_dir.iterdir():
        if not path.is_file() or path.name not in managed_files:
            raise ValueError(f"Index directory contains an unexpected file: {path.name}")

    output_dir.rename(backup)
    try:
        staged_dir.rename(output_dir)
    except OSError:
        backup.rename(output_dir)
        raise


def build_index(
    corpus_path: Path,
    markup_dir: Path,
    output_dir: Path,
    max_chars: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict[str, object]:
    if output_dir.is_symlink():
        raise ValueError(f"Invalid index directory: {output_dir}")

    corpus_hash = sha256_file(corpus_path)

    if corpus_hash != DATASET_HASHES["corpus.json"]:
        raise ValueError(f"Corpus does not match revision {REVISION}")

    documents = load_documents(corpus_path)
    if len(documents) != CORPUS_ARTICLE_COUNT:
        raise ValueError(
            f"Corpus contains {len(documents)} articles; expected {CORPUS_ARTICLE_COUNT}"
        )

    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    source_hashes = {name: sha256_file(markup_dir / name) for name in SOURCE_FILES}

    with TemporaryDirectory(prefix=".index-", dir=output_dir.parent) as temp:
        staging = Path(temp) / "index"
        staging.mkdir()

        chunk_count = write_corpus(documents, staging, max_chars=max_chars, overlap=overlap)
        graph_stats = normalize_graph(markup_dir, documents, staging)
        raw_graph = read_graph(staging / "graph.raw.json.gz")

        graph_stats.update(
            {
                "entities": sum(node.kind == "entity" for node in raw_graph.nodes),
                "articles": sum(node.kind == "article" for node in raw_graph.nodes),
                "sources": sum(node.kind == "source" for node in raw_graph.nodes),
                "relations": len(
                    {edge.relation for edge in raw_graph.links if edge.doc_id is not None}
                ),
            }
        )
        audit = audit_extractions(
            markup_dir, raw_graph, {document.doc_id for document in documents}
        )

        manifest: dict[str, object] = {
            "schema_version": 1,
            "revision": REVISION,
            "corpus_hash": corpus_hash,
            "source_artifact_hashes": source_hashes,
            "artifact_hashes": {name: sha256_file(staging / name) for name in ARTIFACT_FILES},
            "articles": len(documents),
            "chunks": chunk_count,
            "chunking": {
                "unit": "characters",
                "max_chars": max_chars,
                "overlap": overlap,
                "offsets": "body[start:end]",
            },
            "graph": graph_stats,
            "audit": audit,
            "current_indexing_llm_tokens": 0,
        }
        write_manifest(staging / MANIFEST_NAME, manifest)
        publish_index(staging, output_dir, Path(temp) / "previous")
    return manifest


def inspect_index(index_dir: Path, entity: str | None = None, limit: int = 12) -> dict[str, object]:
    if limit < 1:
        raise ValueError("Limit must be positive")

    manifest = json.loads((index_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    result: dict[str, object] = {
        "articles": manifest["articles"],
        "chunks": manifest["chunks"],
        "graph": manifest["graph"],
        "indexing_usage": manifest["audit"]["successful_usage"],
        "current_indexing_llm_tokens": manifest["current_indexing_llm_tokens"],
    }
    if entity is None:
        return result

    graph = read_graph(index_dir / "graph.json.gz")
    nodes = {node.id: node for node in graph.nodes}
    term = entity.casefold().strip()
    if not term:
        raise ValueError("Entity name cannot be empty")

    candidates = [
        node
        for node in graph.nodes
        if node.kind == "entity" and (term == node.id.casefold() or term in node.label.casefold())
    ]
    if not candidates:
        raise ValueError(f"Entity not found: {entity}")

    selected = min(
        candidates, key=lambda node: (node.label.casefold() != term, len(node.label), node.id)
    )
    neighbors = []

    for edge in graph.links:
        if edge.source != selected.id and edge.target != selected.id:
            continue

        source = nodes[edge.source]
        target = nodes[edge.target]
        doc_id = edge.doc_id or target.doc_id or source.doc_id
        article = nodes.get(doc_id or "")
        neighbors.append(
            {
                "source": source.label,
                "relation": edge.relation,
                "target": target.label,
                "qualifiers": edge.qualifiers,
                "doc_id": doc_id,
                "url": article.url if article is not None else target.url or source.url,
                "legacy_chunk_id": edge.legacy_chunk_id,
            }
        )
        if len(neighbors) == limit:
            break

    result.update(
        {
            "entity": {"id": selected.id, "label": selected.label},
            "neighbors": neighbors,
        }
    )
    return result


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Подготовка индекса MultiHopRAG")
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="скачать корпус и вопросы")
    download.add_argument("--output-dir", type=Path, required=True)

    build = commands.add_parser("build", help="импортировать и проверить граф")
    build.add_argument("--corpus", type=Path, required=True)
    build.add_argument("--markup-dir", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--max-chars", type=int, default=DEFAULT_CHUNK_SIZE)
    build.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)

    inspect = commands.add_parser("inspect", help="просмотреть индекс и связи сущности")
    inspect.add_argument("--index-dir", type=Path, required=True)
    inspect.add_argument("--entity")
    inspect.add_argument("--limit", type=int, default=12)
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    try:
        if args.command == "download":
            download_dataset(args.output_dir)
            print(f"Данные готовы: {args.output_dir}")
            return

        if args.command == "build":
            result = build_index(
                args.corpus,
                args.markup_dir,
                args.output_dir,
                max_chars=args.max_chars,
                overlap=args.overlap,
            )
        else:
            result = inspect_index(args.index_dir, entity=args.entity, limit=args.limit)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
