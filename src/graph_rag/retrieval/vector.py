"""Локальные embeddings с проверкой происхождения кеша"""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from graph_rag.indexing.corpus import sha256_file
from graph_rag.retrieval.corpus import Corpus, verify_index
from graph_rag.retrieval.lexical import rank_chunks
from graph_rag.retrieval.models import Hit

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
MODEL_SPEC = {
    "model": MODEL_NAME,
    "revision": MODEL_REVISION,
    "query_instruction": QUERY_INSTRUCTION,
    "passage_instruction": "",
    "max_seq_length": 512,
    "normalize": True,
    "aggregation": "max",
    "dtype": "float32",
}
Matrix = NDArray[np.float32]


class Encoder(Protocol):
    def encode(self, texts: Sequence[str], *, query: bool = False) -> Matrix: ...


class _SentenceModel(Protocol):
    max_seq_length: int

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
    ) -> Matrix: ...


class SentenceEncoder:
    def __init__(self, *, batch_size: int = 32) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        try:
            module = importlib.import_module("sentence_transformers")
        except ModuleNotFoundError as exc:
            raise RuntimeError("Install embeddings: uv sync --group embeddings") from exc
        self.model = cast(
            _SentenceModel,
            module.SentenceTransformer(
                MODEL_NAME, revision=MODEL_REVISION, device="cpu", trust_remote_code=False
            ),
        )
        self.model.max_seq_length = 512
        self.batch_size = batch_size

    def encode(self, texts: Sequence[str], *, query: bool = False) -> Matrix:
        prefix = QUERY_INSTRUCTION if query else ""
        return normalize(
            self.model.encode(
                [prefix + text for text in texts],
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        )


def normalize(matrix: ArrayLike) -> Matrix:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Embeddings must be a non-empty finite matrix")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero embedding")
    return matrix / norms


def cache_identity(corpus: Corpus, index_hash: str) -> dict[str, object]:
    return {
        "schema_version": 1,
        "index_manifest_sha256": index_hash,
        "encoder": MODEL_SPEC,
        "chunk_ids": [chunk.chunk_id for chunk in corpus.chunks],
    }


def load_embeddings(corpus: Corpus, index_hash: str, retrieval_dir: Path) -> Matrix:
    manifest = json.loads((retrieval_dir / "embeddings.json").read_text(encoding="utf-8"))
    for key, value in cache_identity(corpus, index_hash).items():
        if manifest.get(key) != value:
            raise ValueError(f"Embedding cache mismatch: {key}; rebuild in a new directory")
    path = retrieval_dir / "embeddings.npy"
    if sha256_file(path) != manifest.get("sha256"):
        raise ValueError("Embedding cache checksum mismatch")
    matrix = np.load(path, allow_pickle=False)
    if (
        matrix.dtype != np.float32
        or list(matrix.shape) != manifest.get("shape")
        or matrix.shape[0] != len(corpus.chunks)
    ):
        raise ValueError("Embedding cache shape or dtype mismatch")
    normalize(matrix)
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
        raise ValueError("Cached embeddings are not normalized")
    return matrix


def build_embeddings(
    index_dir: Path, retrieval_dir: Path, *, encoder: Encoder | None = None, batch_size: int = 32
) -> bool:
    corpus = Corpus.load(index_dir)
    index_hash = verify_index(index_dir, ["documents.jsonl", "chunks.jsonl"])
    if (retrieval_dir / "embeddings.json").exists():
        load_embeddings(corpus, index_hash, retrieval_dir)
        return False
    model = encoder if encoder is not None else SentenceEncoder(batch_size=batch_size)
    matrix = normalize(model.encode([chunk.text for chunk in corpus.chunks]))
    if matrix.shape[0] != len(corpus.chunks):
        raise ValueError("Encoder returned the wrong number of rows")
    retrieval_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".embeddings-", dir=retrieval_dir) as temporary:
        path = Path(temporary) / "embeddings.npy"
        np.save(path, matrix, allow_pickle=False)
        manifest = {
            **cache_identity(corpus, index_hash),
            "shape": list(matrix.shape),
            "sha256": sha256_file(path),
        }
        metadata = Path(temporary) / "embeddings.json"
        metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(path, retrieval_dir / path.name)
        os.replace(metadata, retrieval_dir / metadata.name)
    return True


class VectorRetriever:
    def __init__(self, corpus: Corpus, embeddings: Matrix, encoder: Encoder) -> None:
        self.corpus = corpus
        self.embeddings = normalize(embeddings)
        if len(embeddings) != len(corpus.chunks):
            raise ValueError("Embedding rows must match chunks")
        self.encoder = encoder

    def chunk_scores(self, query: str) -> dict[str, float]:
        if not query.strip():
            return {}
        vector = normalize(self.encoder.encode([query], query=True))
        if vector.shape != (1, self.embeddings.shape[1]):
            raise ValueError("Query embedding shape mismatch")
        scores = self.embeddings @ vector[0]
        return {
            chunk.chunk_id: float(score)
            for chunk, score in zip(self.corpus.chunks, scores, strict=True)
        }

    def search(self, query: str, *, top_k: int | None = None) -> list[Hit]:
        return rank_chunks(self.corpus, self.chunk_scores(query))[:top_k]
