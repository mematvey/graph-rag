import csv
import json

import pytest

from graph_rag.evaluation.contracts import GenerationRow, GraphPathRow, SearchRow
from graph_rag.evaluation.datasets import GoldRecord
from graph_rag.evaluation.demo import format_path
from graph_rag.evaluation.experiment import aggregate_answers, score_answers, score_query
from graph_rag.evaluation.files import write_json
from graph_rag.evaluation.plots import build_report


def gold(query_id, qtype, docs, answer="Yes"):
    return GoldRecord(query_id=query_id, question_type=qtype, answer=answer, gold_doc_ids=docs)


def search(query_id, hits, context, *, abstain=False):
    return SearchRow.model_validate(
        {
            "schema_version": 1,
            "query_id": query_id,
            "query": "q",
            "method": "hybrid",
            "config_id": "h-1",
            "hits": [{"doc_id": d, "score": 1.0} for d in hits],
            "context": [
                {
                    "chunk_id": "p",
                    "doc_id": d,
                    "url": "u",
                    "title": "t",
                    "published_at": "2023",
                    "start": 0,
                    "end": 1,
                }
                for d in context
            ],
            "context_text": "" if abstain else "ctx",
            "graph_paths": [],
            "context_tokens_estimate": 0 if abstain else 200,
            "confidence": 0.7,
            "abstain": abstain,
            "latency_ms": 1.0,
        }
    )


def record(query_id, answer, *, tokens=0, calls=1, error=None, abstain=False, complete=True):
    return GenerationRow(
        query_id=query_id,
        method="hybrid",
        config_id="h-1",
        cache_key="k",
        prompt_version="answer-v1",
        model="bonsai2-27b",
        llm_prompt_tokens=tokens,
        llm_completion_tokens=0,
        llm_total_tokens=tokens,
        llm_calls=calls,
        usage_unknown_calls=0 if complete else 1,
        usage_complete=complete,
        answer=answer,
        raw_answer=answer,
        abstain=abstain,
        abstain_reason="retrieval" if abstain and calls == 0 else None,
        cited_doc_ids=[],
        latency_ms=100.0 * calls,
        wait_s=0.0,
        error=error,
        finish_reason="stop",
        reasoning_detected=False,
        context_tokens_estimate=200,
        prompt_tokens_estimate=250,
        attempts=[],
    )


def test_answer_scores_and_usage_on_same_query_ids():
    references = {
        "q:1": gold("q:1", "comparison_query", ["d:1", "d:2"]),
        "q:2": gold("q:2", "temporal_query", ["d:3"], answer="No"),
        "q:3": gold("q:3", "null_query", [], answer="Insufficient information."),
        "q:4": gold("q:4", "inference_query", ["d:4"], answer="Apple"),
    }
    scores = {
        "q:1": score_query(references["q:1"], search("q:1", ["d:1", "d:9"], ["d:1"])),
        "q:2": score_query(references["q:2"], search("q:2", ["d:3"], ["d:3"])),
        "q:3": score_query(references["q:3"], search("q:3", ["d:5"], [], abstain=True)),
        "q:4": score_query(references["q:4"], search("q:4", ["d:4"], ["d:4"])),
    }
    records = [
        record("q:1", "Yes", tokens=1000),
        record("q:2", None, tokens=0, error="timeout", complete=False),
        record("q:2", "Yes", tokens=1200),
        record("q:3", "Insufficient information.", calls=0, abstain=True),
        record("q:4", "Insufficient information.", tokens=900, abstain=True, complete=False),
    ]
    answers = score_answers(references, scores, records)
    summary = aggregate_answers(answers, records)
    groups = summary["groups"]
    assert isinstance(groups, list)
    overall = {row["group"]: row for row in groups}["all"]
    assert overall["n_queries"] == 4
    assert overall["n_complete_pairs"] == 3
    assert overall["api_total_tokens_mean"] == pytest.approx((1000 + 1200 + 0) / 3)
    assert overall["answer_exact_rate"] == pytest.approx(1 / 3)
    assert overall["false_abstain_rate"] == pytest.approx(1 / 3)
    assert overall["null_abstain_rate"] == 1.0
    assert overall["context_recall"] == pytest.approx((0.5 + 1 + 1) / 3)
    spend = summary["spend_all_attempts"]
    assert isinstance(spend, dict)
    assert spend["records"] == 5
    assert spend["total_tokens"] == 1000 + 1200 + 900
    assert spend["api_requests"] == 4
    with pytest.raises(ValueError, match="outside"):
        score_answers(references, scores, [record("q:99", "x")])


def aggregate(config_id, method, budget, tokens, recall, generation=None):
    return {
        "config_id": config_id,
        "method": method,
        "split": "test",
        "retrieval_config": {"config_id": config_id, "context_budget": budget},
        "k_values": [5],
        "retrieval": [
            {
                "group": "all",
                "n_questions": 10,
                "n_answerable": 8,
                "context_tokens_mean": tokens,
                "context_recall": recall,
                "recall_at_5": recall,
            },
            {"group": "null_query", "n_questions": 2, "null_abstain_rate": 0.5},
        ],
        "generation": generation,
    }


def test_build_report_writes_tables_usage_and_both_frontiers(tmp_path):
    evaluation = tmp_path / "evaluation"
    index = tmp_path / "index"
    index.mkdir()
    write_json(
        index / "manifest.json",
        {
            "audit": {"successful_usage": {"total_tokens": 8}, "records": 3},
            "current_indexing_llm_tokens": 0,
        },
    )
    write_json(
        evaluation / "split_manifest.json",
        {"documents": {"path": str(index / "documents.jsonl")}},
    )
    generation = {
        "groups": [
            {
                "group": "all",
                "n_queries": 4,
                "n_complete_pairs": 3,
                "api_total_tokens_mean": 1500.0,
                "context_recall": 0.6,
            }
        ],
        "spend_all_attempts": {"total_tokens": 4500},
    }
    for config_id, method, budget, tokens, recall, gen in (
        ("v-1000", "vector", 1000, 990.0, 0.40, None),
        ("v-2000", "vector", 2000, 1990.0, 0.55, generation),
        ("g-2000", "graph", 2000, 1995.0, 0.45, None),
        ("h-2000", "hybrid", 2000, 1980.0, 0.60, None),
        ("bm25-2000", "bm25", 2000, 1999.0, 0.62, None),
    ):
        write_json(
            evaluation / config_id / "aggregate.json",
            aggregate(config_id, method, budget, tokens, recall, gen),
        )
    write_json(evaluation / "dev" / "v-2000" / "aggregate.json", aggregate("x", "vector", 1, 1, 1))
    (evaluation / "v-2000" / "generation.jsonl").write_text(
        json.dumps(record("q:1", "Yes", tokens=700).model_dump()) + "\n"
    )
    output = tmp_path / "results"
    paths = build_report(evaluation, output)
    names = {path.name for path in paths}
    assert {"comparison.csv", "pareto_context.png", "pareto_context.svg", "pareto_api.png"} <= names
    rows = list(csv.DictReader((output / "comparison.csv").open()))
    assert [row["config_id"] for row in rows] == [
        "v-1000",
        "v-2000",
        "g-2000",
        "h-2000",
        "bm25-2000",
    ]
    assert rows[1]["gen_api_total_tokens_mean"] == "1500.0"
    usage = json.loads((output / "usage.json").read_text())
    assert usage["historical_markup"]["records"] == 3
    assert usage["generation_total"]["total_tokens"] == 700
    assert all(path.stat().st_size > 0 for path in paths)


def test_graph_path_keeps_fact_direction():
    path = GraphPathRow.model_validate(
        {
            "nodes": ["e:1", "e:2", "e:3"],
            "labels": ["November 16", "Steam Deck OLED", "Valve"],
            "relations": ["publication date", "maker"],
            "doc_ids": ["d:524", "d:354"],
            "edges": [
                {
                    "source": "e:2",
                    "target": "e:1",
                    "relation": "publication date",
                    "doc_id": "d:524",
                    "legacy_chunk_id": "524:1935",
                    "qualifiers": [],
                },
                {
                    "source": "e:2",
                    "target": "e:3",
                    "relation": "maker",
                    "doc_id": "d:354",
                    "legacy_chunk_id": None,
                    "qualifiers": [{"relation": "point in time", "object": "2023"}],
                },
            ],
            "score": 0.5,
        }
    )
    assert format_path(path) == [
        "November 16 ←[publication date; d:524; legacy 524:1935]— Steam Deck OLED",
        "Steam Deck OLED —[maker; d:354; point in time=2023]→ Valve",
    ]
