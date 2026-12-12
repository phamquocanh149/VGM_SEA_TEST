"""Unit tests for Stage B Offline Relevance Oracle (Table 2 exact check, centroids, greedy)."""

from __future__ import annotations

import numpy as np
import pytest

from qsea.stage_a.alignment_space import fit_alignment_space
from qsea.stage_b.oracle import (
    build_oracle_targets,
    compute_alignment_only_oracle,
    compute_centroids_and_margin_direction,
    compute_cosine_greedy_oracle,
    compute_linear_margin_oracle,
)
from qsea.utils.io import DataLeakageError
from qsea.utils.math_ops import safe_l2_norm


def test_table2_exact_sign_and_gain_logic() -> None:
    """Exact Table 2 verification from Section 5:
    a* = [0.20, -0.15, 0.10, -0.10]
    U_r^T b = [0.30, 0.40, 0.20, -0.30]
    Assert G = [0.060, -0.060, 0.020, 0.030], m* = [1, 0, 1, 1],
    selected total gain = 0.110 vs unselected = 0.050.
    """
    a_star = np.array([0.20, -0.15, 0.10, -0.10], dtype=np.float64)
    u_dot_b = np.array([0.30, 0.40, 0.20, -0.30], dtype=np.float64)

    gains, mask = compute_linear_margin_oracle(a_star, u_dot_b, max_k=None)

    np.testing.assert_allclose(gains, [0.060, -0.060, 0.020, 0.030], atol=1e-6)
    np.testing.assert_array_equal(mask, np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32))

    selected_total_gain = float(np.sum(gains * mask))
    unselected_total_gain = float(np.sum(gains))
    assert selected_total_gain == pytest.approx(0.110, abs=1e-6)
    assert unselected_total_gain == pytest.approx(0.050, abs=1e-6)

    # Verify max_k cap keeps only top-2 positive gains (0.060 and 0.030)
    _, mask_k2 = compute_linear_margin_oracle(a_star, u_dot_b, max_k=2)
    np.testing.assert_array_equal(mask_k2, np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32))


def test_centroids_are_unnormalized_averages_of_unit_vectors() -> None:
    # Two orthogonal unit vectors -> average has norm 1/sqrt(2) != 1.0
    pos = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    neg = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float32)

    p_i, n_i, b_i = compute_centroids_and_margin_direction(pos, neg)

    np.testing.assert_allclose(p_i, [0.5, 0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(n_i, [0.0, -0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(b_i, [0.5, 1.0, -0.5], atol=1e-6)
    # Explicitly verify NOT re-normalized
    assert np.linalg.norm(p_i) == pytest.approx(np.sqrt(0.5), abs=1e-6)
    assert np.linalg.norm(n_i) == pytest.approx(np.sqrt(0.5), abs=1e-6)


def test_cosine_greedy_oracle_improves_exact_cosine_margin() -> None:
    rng = np.random.default_rng(123)
    dim, rank = 16, 6
    q_mat, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    u_r = q_mat[:, :rank].astype(np.float32)

    e_i = safe_l2_norm(rng.standard_normal(dim)).astype(np.float32)
    v_l = (0.1 * rng.standard_normal(dim)).astype(np.float32)
    b_i = (0.5 * u_r[:, 0] - 0.5 * u_r[:, 1] + 0.3 * u_r[:, 2]).astype(np.float32)
    a_star = np.array([0.4, 0.4, -0.3, 0.2, -0.2, 0.1], dtype=np.float32)

    gains, mask = compute_cosine_greedy_oracle(
        e_i=e_i, v_l=v_l, u_r=u_r, a_star_i=a_star, b_i=b_i, max_k=None
    )

    w0 = e_i + v_l
    w_sel = w0 + (mask * a_star) @ u_r.T
    base_cos = float(np.dot(safe_l2_norm(w0), b_i))
    sel_cos = float(np.dot(safe_l2_norm(w_sel), b_i))
    assert sel_cos >= base_cos
    # Direction 0 strongly helps (+0.4 * +0.5), direction 1 strongly hurts (+0.4 * -0.5)
    assert mask[0] == 1.0
    assert mask[1] == 0.0
    assert gains[0] > 0.0


def test_alignment_only_oracle_matches_active_count() -> None:
    a_star = np.array([[0.1, -0.5, 0.3, -0.2], [0.8, 0.05, -0.1, 0.4]], dtype=np.float32)
    active_counts = np.array([2, 1], dtype=np.int64)
    _, masks = compute_alignment_only_oracle(a_star, active_counts)
    np.testing.assert_array_equal(masks[0], [0.0, 1.0, 1.0, 0.0])
    np.testing.assert_array_equal(masks[1], [1.0, 0.0, 0.0, 0.0])


def test_stage_b_rejects_test_split_and_pos_neg_overlap() -> None:
    rng = np.random.default_rng(9)
    n, dim = 20, 8
    e = safe_l2_norm(rng.standard_normal((n, dim))).astype(np.float32)
    z = safe_l2_norm(rng.standard_normal((n, dim))).astype(np.float32)
    corpus = safe_l2_norm(rng.standard_normal((30, dim))).astype(np.float32)
    doc_ids = [f"d{i}" for i in range(30)]
    doc_to_idx = {d: i for i, d in enumerate(doc_ids)}
    qids = [f"q{i}" for i in range(n)]
    space = fit_alignment_space(e, z, rank=4, lang="vi", backbone="test", query_ids=qids)

    qrels = {q: ["d0"] for q in qids}
    hns_clean = {q: ["d1", "d2"] for q in qids}
    hns_leak = {q: ["d0", "d1"] for q in qids}

    with pytest.raises(DataLeakageError):
        build_oracle_targets("test", qids, e, z, qrels, hns_clean, doc_to_idx, corpus, space)

    with pytest.raises(DataLeakageError):
        build_oracle_targets("train", qids, e, z, qrels, hns_leak, doc_to_idx, corpus, space)
