"""Загрузка и подготовка текстового корпуса"""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import urlopen

REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
CORPUS_ARTICLE_COUNT = 609
_BASE_URL = f"https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/{REVISION}"
DATASET_HASHES = {
    "corpus.json": "20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f",
    "MultiHopRAG.json": "03cfb4926461f868684903aadc8024447bdda5bb3f6804741424cce338515bff",
}
DEFAULT_CHUNK_SIZE = 1800
DEFAULT_CHUNK_OVERLAP = 200


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    url: str
    title: str
    source: str
    published_at: str
    body: str


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start: int
    end: int


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download_dataset(output_dir: Path) -> None:
    """Скачать JSON-файлы закреплённой версии, сохраняя корректный кеш"""
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, expected_hash in DATASET_HASHES.items():
        path = output_dir / name
        if path.is_file() and sha256_file(path) == expected_hash:
            continue

        with urlopen(f"{_BASE_URL}/{name}", timeout=60) as response:
            data = response.read()

        if hashlib.sha256(data).hexdigest() != expected_hash:
            raise ValueError(f"Hash of {name} does not match revision {REVISION}")

        parsed = json.loads(data)
        if not isinstance(parsed, list) or not parsed:
            raise ValueError(f"Invalid dataset JSON: {name}")

        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=output_dir, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)

            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def load_documents(corpus_path: Path) -> list[Document]:
    """Проверить статьи и присвоить им идентификаторы исходных строк"""
    rows = json.loads(corpus_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Corpus must be a non-empty list")

    documents = []
    urls: set[str] = set()
    titles: set[str] = set()
    for index, row in enumerate(rows):
        fields = ("url", "title", "source", "published_at", "body")

        if not isinstance(row, dict) or any(
            not isinstance(row.get(field), str) or not row[field].strip() for field in fields
        ):
            raise ValueError(f"Invalid article at row {index}")

        if row["url"] in urls or row["title"] in titles:
            raise ValueError(f"Duplicate URL or title at row {index}")

        urls.add(row["url"])
        titles.add(row["title"])
        documents.append(Document(doc_id=f"d:{index}", **{field: row[field] for field in fields}))
    return documents


def split_document(
    document: Document,
    max_chars: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Разбить текст на пересекающиеся отрывки с исходными смещениями"""
    if max_chars <= 0 or overlap < 0 or overlap >= max_chars:
        raise ValueError("Expected max_chars > overlap >= 0")

    chunks = []
    start = 0
    body = document.body
    while start < len(body):
        end = min(start + max_chars, len(body))
        if end < len(body) and not body[end].isspace():
            boundary = body.rfind(" ", start + max_chars // 2, end)

            if boundary > start:
                end = boundary

        chunks.append(
            Chunk(
                f"p:{document.doc_id.removeprefix('d:')}:{len(chunks)}",
                document.doc_id,
                body[start:end],
                start,
                end,
            )
        )
        if end == len(body):
            break

        next_start = max(start + 1, end - overlap)
        if overlap and next_start > start + 1:
            boundary = body.find(" ", next_start, end)

            if boundary != -1:
                next_start = boundary + 1

        start = next_start
    return chunks


def write_corpus(
    documents: list[Document],
    output_dir: Path,
    max_chars: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> int:
    """Записать документы и пассажи в каталог подготовки индекса"""
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    with (
        (output_dir / "documents.jsonl").open("w", encoding="utf-8", newline="\n") as docs,
        (output_dir / "chunks.jsonl").open("w", encoding="utf-8", newline="\n") as chunks,
    ):
        for document in documents:
            docs.write(json.dumps(asdict(document), ensure_ascii=False) + "\n")

            for chunk in split_document(document, max_chars=max_chars, overlap=overlap):
                chunks.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
                count += 1
    return count
