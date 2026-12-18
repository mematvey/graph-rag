import pytest

from graph_rag.evaluation.metrics import (
    ExperimentPoint,
    context_recall,
    covered,
    dominates,
    fact_recall,
    mean,
    pareto_frontier,
    percentile,
    rate,
    score_at_k,
)


def test_known_example_at_3():
    metrics = score_at_k(["C", "A", "D"], {"A", "B"}, k=3)
    assert metrics.recall == 0.5
    assert metrics.hit == 1.0
    assert metrics.reciprocal_rank == 0.5
    assert metrics.all_evidence == 0.0


def test_cutoff_and_all_evidence():
    ranked = ["C", "A", "D", "B"]
    at_1 = score_at_k(ranked, {"A", "B"}, k=1)
    assert (at_1.recall, at_1.hit, at_1.reciprocal_rank, at_1.all_evidence) == (0, 0, 0, 0)
    at_10 = score_at_k(ranked, {"A", "B"}, k=10)
    assert at_10.recall == 1.0
    assert at_10.all_evidence == 1.0
    assert at_10.reciprocal_rank == 0.5


def test_first_rank_and_miss():
    assert score_at_k(["A", "X"], {"A"}, k=5).reciprocal_rank == 1.0
    miss = score_at_k([], {"A"}, k=5)
    assert (miss.recall, miss.hit, miss.reciprocal_rank) == (0, 0, 0)


def test_null_gold_and_bad_inputs_are_rejected():
    with pytest.raises(ValueError, match="null_query"):
        score_at_k(["A"], set(), k=5)
    with pytest.raises(ValueError, match="unique"):
        score_at_k(["A", "A"], {"A"}, k=5)
    with pytest.raises(ValueError, match="positive"):
        score_at_k(["A"], {"A"}, k=0)
    with pytest.raises(ValueError, match="null_query"):
        context_recall(["A"], set())


def test_context_recall_counts_unique_documents():
    assert context_recall(["A", "A", "C"], {"A", "B"}) == 0.5
    assert context_recall([], {"A"}) == 0.0


def test_aggregation_helpers():
    assert mean([]) is None
    assert rate([]) is None
    assert percentile([], 95) is None
    assert mean([1.0, 2.0]) == 1.5
    assert rate([True, False, False, True]) == 0.5
    assert percentile([0.0, 10.0], 95) == pytest.approx(9.5)


def test_pareto_dominance_and_ties():
    cheap = ExperimentPoint("cheap", 1000, 0.5)
    better = ExperimentPoint("better", 2000, 0.7)
    dominated = ExperimentPoint("dominated", 2500, 0.6)
    same_cost_worse = ExperimentPoint("same-cost", 2000, 0.65)
    twin = ExperimentPoint("twin", 2000, 0.7)
    assert dominates(better, dominated)
    assert dominates(better, same_cost_worse)
    assert not dominates(better, twin)
    assert not dominates(cheap, better)
    frontier = pareto_frontier([dominated, twin, better, same_cost_worse, cheap])
    assert [p.config_id for p in frontier] == ["cheap", "better", "twin"]


def test_pareto_single_and_empty():
    assert pareto_frontier([]) == []
    point = ExperimentPoint("only", 1, 0)
    assert pareto_frontier([point]) == [point]


def test_covered_requires_contiguous_context():
    assert covered([(0, 10), (10, 20)], 5, 15)
    assert covered([(12, 30), (0, 13)], 5, 15)
    assert not covered([(0, 10), (11, 20)], 5, 15)
    assert not covered([], 0, 1)


def test_fact_recall_counts_any_occurrence_and_unmapped_facts():
    context = {"d:1": [(0, 50)]}
    facts = [
        ("d:1", [(10, 20)]),
        ("d:1", [(40, 60)]),
        ("d:1", [(60, 70), (5, 9)]),
        ("d:2", [(0, 5)]),
        (None, []),
    ]
    assert fact_recall(context, facts) == pytest.approx(2 / 5)
    with pytest.raises(ValueError):
        fact_recall(context, [])
