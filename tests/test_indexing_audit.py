import json
from pathlib import Path

import pytest

from graph_rag.indexing.audit import GraphArtifact, audit_extractions
from graph_rag.indexing.cli import build_index, publish_index


def test_audit_counts_attempts_separately(tmp_path: Path) -> None:
    records = [
        {
            "chunk_id": "0:0",
            "doc_id": 0,
            "ok": False,
            "triplets": [],
            "prompt_tokens": 1,
            "completion_tokens": 2,
        },
        {
            "chunk_id": "0:0",
            "doc_id": 0,
            "ok": True,
            "triplets": [{"relation": "event"}],
            "prompt_tokens": 3,
            "completion_tokens": 4,
        },
    ]
    (tmp_path / "extractions.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records), encoding="utf-8"
    )
    (tmp_path / "stats.json").write_text(
        json.dumps(
            {
                "articles": 1,
                "articles_with_triplets": 1,
                "triplets": 1,
                "indexing_llm": {
                    "chunks": 1,
                    "failed_chunks": 0,
                    "prompt_tokens": 3,
                    "completion_tokens": 4,
                },
            }
        ),
        encoding="utf-8",
    )
    graph = GraphArtifact.model_validate(
        {
            "directed": True,
            "multigraph": True,
            "nodes": [],
            "links": [
                {
                    "source": "e:1",
                    "target": "e:2",
                    "relation": "event",
                    "doc_id": "d:0",
                    "legacy_chunk_id": "0:0",
                }
            ],
        }
    )

    result = audit_extractions(tmp_path, graph, {"d:0"})

    assert result["successful_usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "total_tokens": 7,
    }
    assert result["all_record_usage"] == {
        "prompt_tokens": 4,
        "completion_tokens": 6,
        "total_tokens": 10,
    }
    assert result["chunks_without_success"] == []
    assert result["triplet_discrepancies"] == []
    assert result["source_usage_matches_successful"] is True

    graph.links[0].legacy_chunk_id = "0:9"
    with pytest.raises(ValueError, match="unknown source"):
        audit_extractions(tmp_path, graph, {"d:0"})


def test_publish_preserves_unmanaged_files(tmp_path: Path) -> None:
    output = tmp_path / "index"
    output.mkdir()
    (output / "notes.txt").write_text("Пользовательские данные", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(
        ValueError, match=r"Index directory contains an unexpected file: notes\.txt"
    ):
        publish_index(staging, output, tmp_path / "backup")

    assert (output / "notes.txt").read_text(encoding="utf-8") == "Пользовательские данные"
    assert (staging / "manifest.json").exists()


def test_build_rejects_symlink_output(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    marker = target / "notes.txt"
    marker.write_text("Пользовательские данные", encoding="utf-8")
    output = tmp_path / "index"
    try:
        output.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("Создание символьных ссылок недоступно")

    with pytest.raises(ValueError, match="Invalid index directory"):
        build_index(tmp_path / "corpus.json", tmp_path, output)

    assert marker.read_text(encoding="utf-8") == "Пользовательские данные"
