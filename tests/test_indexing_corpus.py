import itertools
import json
from dataclasses import asdict

import pytest

from graph_rag.indexing.corpus import Document, load_documents, split_document, write_corpus


def test_split_offsets_and_long_word():
    doc = Document("d:0", "url", "title", "source", "date", "abc " * 20 + "x" * 50)

    chunks = split_document(doc, 20, 4)

    assert all(c.text == doc.body[c.start : c.end] and len(c.text) <= 20 for c in chunks)
    assert chunks[-1].end == len(doc.body)
    assert [c.chunk_id for c in chunks] == [f"p:0:{i}" for i in range(len(chunks))]
    assert all(a.start < b.start <= a.end for a, b in itertools.pairwise(chunks))

    with pytest.raises(ValueError):
        split_document(doc, max_chars=4, overlap=4)


def test_load_and_write(tmp_path):
    row = dict(url="url", title="title", source="source", published_at="date", body="текст")
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps([row]), encoding="utf-8")

    docs = load_documents(path)
    chunk_count = write_corpus(docs, tmp_path / "out")

    assert docs[0].doc_id == "d:0"
    assert chunk_count == 1
    assert json.loads((tmp_path / "out/documents.jsonl").read_text(encoding="utf-8")) == asdict(
        docs[0]
    )

    first = (tmp_path / "out/chunks.jsonl").read_bytes()
    write_corpus(docs, tmp_path / "out")

    assert (tmp_path / "out/chunks.jsonl").read_bytes() == first

    path.write_text(json.dumps([row, row]), encoding="utf-8")

    with pytest.raises(ValueError):
        load_documents(path)
