"""Команды подготовки embeddings и поиска без доступа к gold"""

import argparse
import io
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from graph_rag.indexing.corpus import sha256_file
from graph_rag.retrieval.engine import SearchEngine, search_manifest
from graph_rag.retrieval.models import SearchConfig
from graph_rag.retrieval.vector import build_embeddings


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query_id: str = Field(min_length=1)
    query: str


def read_queries(path: Path) -> list[Query]:
    queries = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                query = Query.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid query at line {line_number}: expected query_id/query"
                ) from exc
            if query.query_id in seen:
                raise ValueError(f"Duplicate query_id: {query.query_id}")
            seen.add(query.query_id)
            queries.append(query)
    if not queries:
        raise ValueError("Query file is empty")
    return queries


def register_manifest(path: Path, manifest: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    except FileExistsError:
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Manifest conflict: {path}; use a new config_id/output") from None


def run_search(
    index_dir: Path,
    retrieval_dir: Path,
    config: SearchConfig,
    *,
    query: str | None = None,
    query_id: str = "interactive",
    queries_path: Path | None = None,
    output: Path | None = None,
    split: Literal["dev", "test", "smoke"] = "dev",
) -> None:
    if (query is None) == (queries_path is None):
        raise ValueError("Provide exactly one of query or queries")
    if query is not None and output is not None:
        raise ValueError("Single-query results are written to stdout; omit --output")
    if queries_path is not None:
        queries = read_queries(queries_path)
    elif query is not None:
        queries = [Query(query_id=query_id, query=query)]
    else:
        raise ValueError("Missing query")
    manifest = search_manifest(index_dir, retrieval_dir, config)
    config_dir = retrieval_dir / config.config_id
    register_manifest(config_dir / "manifest.json", manifest)
    run_manifest: dict[str, object] | None = None
    if queries_path is not None:
        output = output or config_dir / f"{split}.jsonl"
        if output.resolve() == queries_path.resolve():
            raise ValueError("Output must not overwrite the query file")
        if output.suffix != ".jsonl" or output.resolve().is_relative_to(index_dir.resolve()):
            raise ValueError("Output must be a JSONL file outside the source index")
        output_manifest = output.with_suffix(".manifest.json")
        if output.exists() and not output_manifest.exists():
            raise ValueError("Refusing to overwrite an output without a matching manifest")
        run_manifest = {
            **manifest,
            "queries_sha256": sha256_file(queries_path),
            "query_count": len(queries),
            "split": split,
        }
        register_manifest(output_manifest, run_manifest)
    engine = SearchEngine.load(index_dir, retrieval_dir, config)
    if output is None:
        result = engine.search(queries[0].query, query_id=queries[0].query_id)
        print(json.dumps(asdict(result), ensure_ascii=False, allow_nan=False))
        return
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            for item in queries:
                result = engine.search(item.query, query_id=item.query_id)
                stream.write(json.dumps(asdict(result), ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Локальный поиск MultiHopRAG")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="подготовить кеш embeddings")
    build.add_argument("--index-dir", type=Path, required=True)
    build.add_argument("--retrieval-dir", type=Path, required=True)
    build.add_argument("--batch-size", type=int, default=32)
    search = commands.add_parser("search", help="найти статьи и подготовить контекст")
    search.add_argument("--index-dir", type=Path, required=True)
    search.add_argument("--retrieval-dir", type=Path, required=True)
    search.add_argument("--config-id", required=True)
    search.add_argument("--method", choices=["vector", "graph", "hybrid", "bm25"], default="hybrid")
    source = search.add_mutually_exclusive_group(required=True)
    source.add_argument("--query")
    source.add_argument("--queries", type=Path)
    search.add_argument("--query-id", default="interactive")
    search.add_argument("--output", type=Path)
    search.add_argument("--split", choices=["dev", "test", "smoke"], default="dev")
    for name, default in (
        ("top-k", 10),
        ("context-budget", 2000),
        ("max-context-docs", 5),
        ("max-hops", 2),
        ("max-neighbors", 12),
        ("max-seeds", 6),
        ("max-paths", 20),
        ("rrf-constant", 60),
    ):
        search.add_argument(f"--{name}", type=int, default=default)
    search.add_argument("--graph-variant", choices=["raw", "dedup"], default="dedup")
    search.add_argument("--depth-decay", type=float, default=0.6)
    search.add_argument("--hub-penalty", type=float, default=0.5)
    search.add_argument("--graph-text-weight", type=float, default=1.0)
    search.add_argument("--include-bm25", action="store_true")
    search.add_argument("--context-mode", choices=["passages", "triplets"], default="passages")
    search.add_argument("--abstain-threshold", type=float)
    return parser


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = make_parser()
    args = parser.parse_args()
    try:
        if args.command == "build":
            built = build_embeddings(args.index_dir, args.retrieval_dir, batch_size=args.batch_size)
            print(json.dumps({"built": built, "retrieval_dir": str(args.retrieval_dir)}))
            return
        names = SearchConfig.__dataclass_fields__
        config = SearchConfig(**{name: getattr(args, name) for name in names})
        run_search(
            args.index_dir,
            args.retrieval_dir,
            config,
            query=args.query,
            query_id=args.query_id,
            queries_path=args.queries,
            output=args.output,
            split=args.split,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
