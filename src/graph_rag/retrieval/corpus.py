"""Чтение проверенного индекса без эталонных ответов"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from pydantic import TypeAdapter

from graph_rag.indexing.corpus import Chunk, Document, sha256_file


class Corpus:
    def __init__(self, documents: list[Document], chunks: list[Chunk]) -> None:
        self.documents = {doc.doc_id: doc for doc in documents}
        self.chunks = chunks
        self.by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.by_doc: dict[str, list[Chunk]] = defaultdict(list)
        if not documents or not chunks:
            raise ValueError("Corpus and chunks must not be empty")
        if len(self.documents) != len(documents) or len(self.by_id) != len(chunks):
            raise ValueError("Duplicate document or chunk ID")
        for chunk in chunks:
            doc = self.documents.get(chunk.doc_id)
            if doc is None or not 0 <= chunk.start < chunk.end <= len(doc.body):
                raise ValueError(f"Invalid chunk reference: {chunk.chunk_id}")
            if doc.body[chunk.start : chunk.end] != chunk.text:
                raise ValueError(f"Chunk text does not match offsets: {chunk.chunk_id}")
            self.by_doc[chunk.doc_id].append(chunk)
        if set(self.by_doc) != set(self.documents):
            raise ValueError("Every document must have at least one chunk")

    @classmethod
    def load(cls, index_dir: Path) -> Corpus:
        verify_index(index_dir, ["documents.jsonl", "chunks.jsonl"])
        doc_adapter = TypeAdapter(Document)
        chunk_adapter = TypeAdapter(Chunk)
        with (index_dir / "documents.jsonl").open(encoding="utf-8") as stream:
            docs = [doc_adapter.validate_json(line) for line in stream]
        with (index_dir / "chunks.jsonl").open(encoding="utf-8") as stream:
            chunks = [chunk_adapter.validate_json(line) for line in stream]
        return cls(docs, chunks)


def verify_index(index_dir: Path, names: list[str]) -> str:
    manifest_path = index_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in names:
        if sha256_file(index_dir / name) != manifest["artifact_hashes"].get(name):
            raise ValueError(f"Index artifact hash mismatch: {name}")
    return sha256_file(manifest_path)
