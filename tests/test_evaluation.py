"""Unit tests for IR metrics, XOR-Retrieve token budgets, HarmRate, bootstrap, and Holm."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qsea.data.schemas import XORQuery
from qsea.evaluation.metrics import (
    evaluate_rankings,
    evaluate_xor_retrieve,
    harm_rate,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    recovery_rate,
)
from qsea.evaluation.stats import (
    aggregate_multi_seed_metrics,
    holm_bonferroni_correction,
    paired_bootstrap_test,
)


def test_standard_ir_metrics_and_missing_qrels_logging() -> None:
    # Ranked list: positive at rank 2 and rank 4
    ranked = ["d1", "p1", "d2", "p2", "d3"]
    pos = {"p1", "p2"}

    expected_dcg = 1.0 / math.log2(3.0) + 1.0 / math.log2(5.0)
    expected_idcg = 1.0 / math.log2(2.0) + 1.0 / math.log2(3.0)
    assert ndcg_at_k(ranked, pos, k=10) == pytest.approx(expected_dcg / expected_idcg, abs=1e-6)
    assert mrr_at_k(ranked, pos, k=10) == pytest.approx(0.5, abs=1e-6)
    assert recall_at_k(ranked, pos, k=3) == pytest.approx(0.5, abs=1e-6)
    assert recall_at_k(ranked, pos, k=10) == pytest.approx(1.0, abs=1e-6)

    res = evaluate_rankings(
        query_ids=["q1", "q_no_qrel"],
        ranked_doc_lists=[ranked, ["d1", "d2"]],
        qrels={"q1": ["p1", "p2"]},
    )
    assert res.num_valid_queries == 1
    assert res.num_skipped_no_qrels == 1
    assert res.metrics["mrr@10"] == pytest.approx(0.5, abs=1e-6)


def test_xor_retrieve_token_budget_metrics() -> None:
    q = XORQuery(query_id="x1", lang="ja", question="test", answers=("Mount Fuji",))
    p1 = " ".join(["filler"] * 1995)
    p2 = "The tallest mountain in Japan is Mount Fuji located on Honshu."
    # Within 2000 tokens, only 5 words of p2 fit ("The tallest mountain in Japan") -> no match
    # Within 5000 tokens, full p2 fits -> match!
    res = evaluate_xor_retrieve([q], {"x1": [p1, p2]}, token_budgets=(2000, 5000))
    assert res.metrics["r@2kt"] == 0.0
    assert res.metrics["r@5kt"] == 1.0


def test_harm_and_recovery_rate() -> None:
    base = {"q1": 0.5, "q2": 0.5, "q3": 0.0, "q4": 1.0}
    model = {"q1": 0.4, "q2": 0.5, "q3": 0.5, "q4": 0.95}
    # q1 harmed (-0.1), q4 harmed (-0.05), q3 recovered (+0.5), q2 tied
    assert harm_rate(model, base, delta=0.0) == pytest.approx(0.5)
    assert harm_rate(model, base, delta=0.06) == pytest.approx(0.25)
    assert recovery_rate(model, base, delta=0.0) == pytest.approx(0.25)


def test_paired_bootstrap_reproducibility_and_holm_correction() -> None:
    rng = np.random.default_rng(42)
    base = rng.uniform(0.1, 0.5, size=200)
    better = base + 0.08 + rng.normal(0.0, 0.05, size=200)

    r1 = paired_bootstrap_test(better, base, n_resamples=10_000, seed=42)
    r2 = paired_bootstrap_test(better, base, n_resamples=10_000, seed=42)
    assert r1 == r2
    assert r1.ci_low > 0.0
    assert r1.p_value < 0.01

    # Hand-checked Holm-Bonferroni on p = [0.01, 0.04, 0.03, 0.005]
    # Sorted: 0.005 (*4=0.020), 0.01 (*3=0.030), 0.03 (*2=0.060), 0.04 (*1=0.04 -> max=0.060)
    adj, rej = holm_bonferroni_correction([0.01, 0.04, 0.03, 0.005], alpha=0.05)
    np.testing.assert_allclose(adj, [0.030, 0.060, 0.060, 0.020], atol=1e-9)
    assert rej == [True, False, False, True]


def test_multi_seed_aggregation() -> None:
    summary = aggregate_multi_seed_metrics(
        {
            "vi": [{"mrr@10": 0.40}, {"mrr@10": 0.42}, {"mrr@10": 0.44}],
            "ja": [{"mrr@10": 0.30}, {"mrr@10": 0.32}, {"mrr@10": 0.34}],
        }
    )
    assert summary["per_language"]["vi"]["mrr@10"]["mean"] == pytest.approx(0.42)
    assert summary["macro_average"]["mrr@10"]["mean"] == pytest.approx(0.37)
    assert summary["macro_average"]["mrr@10"]["std"] == pytest.approx(0.02)
