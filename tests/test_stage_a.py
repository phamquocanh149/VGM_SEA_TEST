"""Unit tests for Stage A Offline Alignment Space and anti-leakage guarantees."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qsea.stage_a.alignment_space import AlignmentSpace, fit_alignment_space
from qsea.utils.io import DataLeakageError
from qsea.utils.math_ops import safe_l2_norm


def _make_pairs(n: int = 80, dim: int = 32, seed: int = 7) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    e = safe_l2_norm(rng.standard_normal((n, dim))).astype(np.float32)
    shift = rng.standard_normal(dim) * 0.25
    u_true, _ = np.linalg.qr(rng.standard_normal((dim, 6)))
    coeffs = rng.standard_normal((n, 6)) * 0.2
    z = safe_l2_norm(e + shift[None, :] + coeffs @ u_true.T + 0.02 * rng.standard_normal((n, dim))).astype(
        np.float32
    )
    qids = [f"train_q_{i}" for i in range(n)]
    return e, z, qids


def test_stage_a_zero_mean_orthonormal_and_energy_ratio(tmp_path: Path) -> None:
    e, z, qids = _make_pairs(n=100, dim=32, seed=42)
    space_r8 = fit_alignment_space(
        e_train=e,
        z_train=z,
        rank=8,
        lang="vi",
        backbone="test-backbone",
        query_ids=qids,
        split_name="train",
        use_mean_shift=True,
    )
    space_r16 = fit_alignment_space(
        e_train=e,
        z_train=z,
        rank=16,
        lang="vi",
        backbone="test-backbone",
        query_ids=qids,
        split_name="train",
        use_mean_shift=True,
    )
    space_full = fit_alignment_space(
        e_train=e,
        z_train=z,
        rank=32,
        lang="vi",
        backbone="test-backbone",
        query_ids=qids,
        split_name="train",
        use_mean_shift=True,
    )

    # Zero-mean centered residual check: ||sum_i epsilon_i||_2 ~ 0
    assert space_r8.residual_sum_norm < 1e-10
    e_u = safe_l2_norm(e.astype(np.float64))
    z_u = safe_l2_norm(z.astype(np.float64))
    eps = (z_u - e_u) - space_r8.v_l.astype(np.float64)[None, :]
    assert np.linalg.norm(eps.sum(axis=0)) < 1e-5

    # Orthonormality: U_r^T U_r = I_r
    gram = space_r8.u_r.T @ space_r8.u_r
    np.testing.assert_allclose(gram, np.eye(8), atol=1e-5)

    # Energy ratio bounds and monotonicity
    assert 0.0 < space_r8.energy_ratio <= space_r16.energy_ratio <= space_full.energy_ratio
    assert np.isclose(space_full.energy_ratio, 1.0, atol=1e-6)

    # Round-trip serialization
    prefix = tmp_path / "stage_a"
    space_r8.save(prefix)
    loaded = AlignmentSpace.load(prefix)
    np.testing.assert_allclose(loaded.v_l, space_r8.v_l, atol=1e-6)
    np.testing.assert_allclose(loaded.u_r, space_r8.u_r, atol=1e-6)
    assert loaded.fit_split == "train"
    assert loaded.energy_ratio == pytest.approx(space_r8.energy_ratio)


def test_stage_a_direct_svd_ablation_sets_zero_mean_shift() -> None:
    e, z, qids = _make_pairs(n=60, dim=16, seed=11)
    space = fit_alignment_space(
        e_train=e,
        z_train=z,
        rank=6,
        lang="ja",
        backbone="test-backbone",
        query_ids=qids,
        split_name="train",
        use_mean_shift=False,
    )
    np.testing.assert_allclose(space.v_l, np.zeros(16, dtype=np.float32), atol=0.0)
    np.testing.assert_allclose(space.u_r.T @ space.u_r, np.eye(6), atol=1e-5)


def test_stage_a_anti_leakage_rejects_non_train_inputs() -> None:
    e, z, qids = _make_pairs(n=40, dim=16, seed=5)

    # 1. Non-train split_name must fail loudly
    with pytest.raises(DataLeakageError):
        fit_alignment_space(
            e_train=e,
            z_train=z,
            rank=4,
            lang="ar",
            backbone="test-backbone",
            query_ids=qids,
            split_name="dev",
        )

    # 2. Overlap with forbidden (dev/test) IDs must fail loudly
    with pytest.raises(DataLeakageError):
        fit_alignment_space(
            e_train=e,
            z_train=z,
            rank=4,
            lang="ar",
            backbone="test-backbone",
            query_ids=qids,
            split_name="train",
            forbidden_query_ids=["dev_q_0", qids[3]],
        )

    # 3. IDs outside allowed_train_ids must fail loudly
    with pytest.raises(DataLeakageError):
        fit_alignment_space(
            e_train=e,
            z_train=z,
            rank=4,
            lang="ar",
            backbone="test-backbone",
            query_ids=qids,
            split_name="train",
            allowed_train_ids=qids[:-1],
        )
