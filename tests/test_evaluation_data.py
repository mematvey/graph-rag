import json

import pytest

from graph_rag.evaluation.contracts import SearchRow
from graph_rag.evaluation.datasets import (
    GoldRecord,
    RawQuestion,
    load_documents,
    load_gold,
    map_evidence,
    prepare_evaluation,
    split_questions,
    stratified_sample,
)
from graph_rag.evaluation.experiment import (
    aggregate_scores,
    check_results,
    score_query,
    score_run,
)
from graph_rag.evaluation.files import read_jsonl, sha256_file, write_json

TYPES = ["inference_query", "comparison_query", "temporal_query", "null_query"]


def question(query, qtype, urls=(), titles=None, answer="Yes"):
    titles = titles or [f"Title {url.rsplit('/', 1)[-1]}" for url in urls]
    return {
        "query": query,
        "answer": "Insufficient information." if qtype == "null_query" else answer,
        "question_type": qtype,
        "evidence_list": [
            {"url": url, "title": title, "fact": fact_text(url), "source": "S"}
            for url, title in zip(urls, titles, strict=True)
        ],
    }


def fact_text(url):
    return f"Fact number {url.rsplit('/', 1)[-1]} is here."


def write_documents(path, count=9):
    rows = [
        {
            "doc_id": f"d:{i}",
            "url": f"https://news.example/{i}",
            "title": f"Title {i}",
            "source": "S",
            "published_at": "2023-10-01",
            "body": f"Intro {i}. Fact number {i} is here. Outro.",
        }
        for i in range(count)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def make_questions(per_type=10):
    rows = []
    for qtype in TYPES:
        for i in range(per_type):
            urls = () if qtype == "null_query" else (f"https://news.example/{i % 8}",)
            rows.append(question(f"{qtype} question {i}?", qtype, urls))
    return rows


@pytest.fixture
def dataset(tmp_path):
    questions = make_questions()
    questions[0] = question(
        "Who? ",
        "inference_query",
        ["https://news.example/0", "https://news.example/1", "https://news.example/0"],
    )
    questions[1] = question(
        "Which?",
        "inference_query",
        ["https://news.example/2", "https://moved.example/3"],
        ["Title 2", "Title 3"],
    )
    questions[2] = question(
        "When?", "inference_query", ["https://gone.example/x"], ["Missing article"]
    )
    questions_path = tmp_path / "MultiHopRAG.json"
    questions_path.write_text(json.dumps(questions), encoding="utf-8")
    (tmp_path / "index").mkdir()
    documents_path = write_documents(tmp_path / "index" / "documents.jsonl")
    return questions_path, documents_path


def test_evidence_mapping_reports_fallback_and_unmapped(dataset):
    questions_path, documents_path = dataset
    questions = [RawQuestion.model_validate(q) for q in json.loads(questions_path.read_text())]
    mapping = map_evidence(questions, load_documents(documents_path))
    assert mapping.gold_doc_ids[0] == ["d:0", "d:1"]
    assert mapping.gold_doc_ids[1] == ["d:2", "d:3"]
    assert mapping.gold_doc_ids[2] == []
    assert mapping.unmapped[2] == ["https://gone.example/x"]
    first = mapping.facts[0]
    assert [(fact.doc_id, fact.spans) for fact in first] == [("d:0", [(9, 31)]), ("d:1", [(9, 31)])]
    assert mapping.facts[2][0].doc_id is None
    report = mapping.report
    assert report["mapped_by_unique_title"] == 1
    assert report["unmapped"] == 1
    assert report["questions_with_repeated_articles"] == 1
    assert report["answerable_without_mapped_gold"] == 1
    assert report["facts_not_found_verbatim"] == 0
    fallback = report["title_fallbacks"]
    assert isinstance(fallback, list)
    assert fallback[0]["evidence_url"] == "https://moved.example/3"


def test_unmapped_evidence_stays_in_denominator():
    gold = GoldRecord(
        query_id="q:2",
        question_type="inference_query",
        answer="x",
        gold_doc_ids=["d:1"],
        unmapped_evidence=["https://gone.example/x"],
    )
    result = SearchRow.model_validate(search_result("q:2", ["d:1"], ["d:1"]))
    score = score_query(gold, result)
    assert score.gold_count == 2
    assert score.at_k[5].recall == 0.5
    assert score.context_recall == 0.5


def test_split_is_stratified_stable_and_groups_duplicates():
    rows = make_questions(per_type=10)
    rows.append(question("  INFERENCE_QUERY   question 3? ", "inference_query", ["https://x/1"]))
    questions = [RawQuestion.model_validate(row) for row in rows]
    first = split_questions(questions, seed=42, dev_fraction=0.2)
    again = split_questions(questions, seed=42, dev_fraction=0.2)
    other = split_questions(questions, seed=7, dev_fraction=0.2)
    assert first == again
    assert first.dev != other.dev
    assert first.duplicate_groups == 1
    assert len(first.dev) + len(first.test) == len(questions)
    assert not set(first.dev) & set(first.test)
    assert (3 in first.dev) == (40 in first.dev)
    by_type = {
        qtype: sum(1 for r in first.dev if questions[r].question_type == qtype) for qtype in TYPES
    }
    assert by_type["comparison_query"] == 2
    assert by_type["null_query"] == 2


def test_duplicate_question_with_different_type_is_rejected():
    rows = [question("Same?", "inference_query", ["u"]), question("same?", "null_query")]
    with pytest.raises(ValueError, match="different types"):
        split_questions([RawQuestion.model_validate(row) for row in rows])


def test_stratified_sample_is_fixed_and_balanced():
    ids = {"a": [f"q:{i}" for i in range(10)], "b": [f"q:{i}" for i in range(10, 20)]}
    sample = stratified_sample(ids, per_type=3, seed=42)
    assert sample == stratified_sample(ids, per_type=3, seed=42)
    assert len(sample) == 6
    assert set(sample[:3]) <= set(ids["a"])
    with pytest.raises(ValueError):
        stratified_sample(ids, per_type=11, seed=42)


def test_prepare_writes_query_only_inputs_and_separate_gold(dataset, tmp_path):
    questions_path, documents_path = dataset
    output = tmp_path / "evaluation"
    manifest = prepare_evaluation(
        questions_path, documents_path, output, generation_per_type=2, require_pinned=False
    )
    for split in ("dev", "test"):
        for row in read_jsonl(output / f"queries.{split}.jsonl"):
            assert set(row) == {"query_id", "query"}
    gold = load_gold(output / "gold.test.jsonl") + load_gold(output / "gold.dev.jsonl")
    assert len(gold) == 40
    null = [record for record in gold if record.question_type == "null_query"]
    assert all(r.gold_doc_ids == [] and r.answer == "Insufficient information." for r in null)
    split = manifest["split"]
    assert isinstance(split, dict)
    assert split["counts"]["dev"]["total"] == 8
    sample = json.loads((output / "generation_sample.json").read_text())
    assert len(sample["query_ids"]) == 8
    assert "question_type" not in json.dumps(sample["query_ids"])
    demo = json.loads((output / "demo_sample.json").read_text())
    assert [q["question_type"] for q in demo["questions"]] == [
        "comparison_query",
        "temporal_query",
        "null_query",
        "inference_query",
    ]
    assert (
        prepare_evaluation(
            questions_path, documents_path, output, generation_per_type=2, require_pinned=False
        )
        == manifest
    )
    with pytest.raises(ValueError, match="new output directory"):
        prepare_evaluation(
            questions_path,
            documents_path,
            output,
            seed=1,
            generation_per_type=2,
            require_pinned=False,
        )


def test_prepare_requires_pinned_revision(dataset, tmp_path):
    questions_path, documents_path = dataset
    with pytest.raises(ValueError, match="revision"):
        prepare_evaluation(questions_path, documents_path, tmp_path / "out")


def search_result(query_id, hits, context=(), *, abstain=False, config="v-1", tokens=10):
    return {
        "schema_version": 1,
        "query_id": query_id,
        "query": f"question {query_id}",
        "method": "vector",
        "config_id": config,
        "hits": [{"doc_id": doc, "score": 1 - i / 10} for i, doc in enumerate(hits)],
        "context": [
            {
                "chunk_id": f"p:{doc[2:]}:0",
                "doc_id": doc,
                "url": f"https://news.example/{doc[2:]}",
                "title": doc,
                "published_at": "2023",
                "text": "t",
                "start": 0,
                "end": 1,
            }
            for doc in context
        ],
        "context_text": "" if abstain else "context",
        "graph_paths": [],
        "context_tokens_estimate": 0 if abstain else tokens,
        "confidence": 0.4,
        "abstain": abstain,
        "latency_ms": 5.0,
    }


def gold_record(query_id, qtype, docs):
    answer = "Insufficient information." if qtype == "null_query" else "Yes"
    return GoldRecord(query_id=query_id, question_type=qtype, answer=answer, gold_doc_ids=docs)


def test_aggregate_separates_null_and_counts_abstain_cost():
    gold = [
        gold_record("q:1", "inference_query", ["d:0", "d:1"]),
        gold_record("q:2", "comparison_query", ["d:2"]),
        gold_record("q:3", "null_query", []),
        gold_record("q:4", "null_query", []),
    ]
    results = [
        search_result("q:1", ["d:5", "d:0", "d:7"], ["d:0", "d:0"], tokens=100),
        search_result("q:2", ["d:2"], abstain=True),
        search_result("q:3", ["d:4"], abstain=True),
        search_result("q:4", ["d:4"], ["d:4"], tokens=300),
    ]
    scores = [
        score_query(g, SearchRow.model_validate(r)) for g, r in zip(gold, results, strict=True)
    ]
    rows = {row["group"]: row for row in aggregate_scores(scores)}
    overall = rows["all"]
    assert overall["n_answerable"] == 2
    assert overall["n_null"] == 2
    assert overall["recall_at_3"] == pytest.approx((0.5 + 1.0) / 2)
    assert overall["mrr_at_10"] == pytest.approx((0.5 + 1.0) / 2)
    assert overall["all_evidence_at_10"] == pytest.approx(0.5)
    assert overall["context_recall"] == pytest.approx((0.5 + 0.0) / 2)
    assert overall["false_abstain_rate"] == 0.5
    assert overall["null_abstain_rate"] == 0.5
    assert overall["context_tokens_mean"] == pytest.approx(100.0)
    assert rows["null_query"]["recall_at_5"] is None
    assert rows["null_query"]["null_abstain_rate"] == 0.5
    assert rows["comparison_query"]["false_abstain_rate"] == 1.0


def test_triplets_count_sources_without_claiming_exact_fact_spans():
    gold = GoldRecord.model_validate(
        {
            "query_id": "q:1",
            "question_type": "comparison_query",
            "answer": "Yes",
            "gold_doc_ids": ["d:0"],
            "gold_facts": [{"doc_id": "d:0", "spans": [[0, 4]]}],
        }
    )
    raw = search_result("q:1", ["d:0"], config="g-triplets")
    raw["context_mode"] = "triplets"
    raw["context"] = [
        {"kind": "triplet", "doc_id": "d:0", "source": "A", "relation": "owns", "target": "B"}
    ]

    score = score_query(gold, SearchRow.model_validate(raw))

    assert score.at_k[5].recall == 1
    assert score.context_recall == 1
    assert score.fact_recall is None

    raw["context"] = []
    empty_score = score_query(gold, SearchRow.model_validate(raw))

    assert empty_score.context_recall == 0
    assert empty_score.fact_recall is None


def test_check_results_reports_every_contract_violation():
    gold = {
        g.query_id: g for g in [gold_record(f"q:{i}", "inference_query", ["d:0"]) for i in range(4)]
    }
    rows = [
        search_result("q:0", ["d:0", "d:0"]),
        search_result("q:1", ["d:99"]),
        search_result("q:1", ["d:0"]),
        search_result("q:2", ["d:0"], tokens=5000),
        search_result("q:9", ["d:0"]),
        search_result("q:3", ["d:0"], config="other"),
    ]
    rows[2]["abstain"] = True
    rows[2]["context"] = search_result("q:1", [], ["d:0"])["context"]
    with pytest.raises(ValueError) as info:
        check_results(
            [SearchRow.model_validate(row) for row in rows],
            gold,
            {"d:0", "d:1"},
            top_k=10,
            context_budget=2000,
        )
    message = str(info.value)
    for expected in (
        "mixed config_id",
        "duplicate query_id: 1",
        "extra rows",
        "duplicate doc_id in hits",
        "unknown doc_id",
        "context while abstain",
        "over budget",
    ):
        assert expected in message


def write_results(path, rows, *, queries_sha256=None, config="v-1"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    if queries_sha256 is not None:
        write_json(
            path.with_suffix(".manifest.json"),
            {
                "config": {"config_id": config, "top_k": 10, "context_budget": 2000},
                "queries_sha256": queries_sha256,
                "index_manifest_sha256": None,
                "split": "test",
            },
        )


def test_score_run_end_to_end_and_split_mismatch(dataset, tmp_path):
    questions_path, documents_path = dataset
    evaluation = tmp_path / "evaluation"
    prepare_evaluation(
        questions_path, documents_path, evaluation, generation_per_type=2, require_pinned=False
    )
    gold = load_gold(evaluation / "gold.test.jsonl")
    rows = [
        search_result(
            g.query_id, [*g.gold_doc_ids, "d:8"] if g.answerable else ["d:8"], g.gold_doc_ids[:1]
        )
        for g in gold
        if g.gold_doc_ids or not g.answerable
    ]
    rows += [
        search_result(g.query_id, ["d:8"]) for g in gold if g.answerable and not g.gold_doc_ids
    ]
    results = tmp_path / "retrieval" / "v-1" / "test.jsonl"
    write_results(results, rows, queries_sha256=sha256_file(evaluation / "queries.test.jsonl"))
    summary = score_run(evaluation / "gold.test.jsonl", results, evaluation / "v-1")
    assert summary["config_id"] == "v-1"
    assert summary["split"] == "test"
    assert (evaluation / "v-1" / "metrics.jsonl").exists()
    assert (evaluation / "v-1" / "aggregate.csv").read_text().startswith("config_id,method,split")
    manifest = json.loads((evaluation / "v-1" / "manifest.json").read_text())
    assert manifest["retrieval_manifest"]["queries_sha256"]
    assert manifest["warnings"] == []

    dev_results = tmp_path / "retrieval" / "v-1" / "dev.jsonl"
    write_results(dev_results, rows, queries_sha256=sha256_file(evaluation / "queries.dev.jsonl"))
    with pytest.raises(ValueError, match="other queries"):
        score_run(evaluation / "gold.test.jsonl", dev_results, tmp_path / "x")

    partial = tmp_path / "retrieval" / "v-1" / "partial.jsonl"
    write_results(partial, rows[:-1])
    with pytest.raises(ValueError, match="missing rows"):
        score_run(evaluation / "gold.test.jsonl", partial, tmp_path / "y")
