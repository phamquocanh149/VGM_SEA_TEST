"""Unit tests for QSEAModule exact parameter count, unit-norm outputs, gating, and baselines."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qsea.encoding.encoder import format_backbone_texts
from qsea.evaluation.metrics import (
    compute_mask_quality,
    compute_qsea_gate_and_mask_diagnostics,
    compute_residual_share,
    safe_pearson_corr,
    summarize_pooled_gate_arrays,
)
from qsea.losses.objectives import QSEALoss
from qsea.models.baselines import (
    DirectResidualMLP,
    FrozenRetriever,
    GlobalShift,
    LearningToSelectAdapter,
    LowRankMapper,
    ProcrustesAffine,
    RandomSelectorQSEA,
    RawCoordinateQSEA,
)
from qsea.models.qsea import QSEAModule
from qsea.utils.math_ops import safe_l2_norm


def test_qsea_exact_parameter_count_279105() -> None:
    """Exact specification check: QSEAModule(dim=1024, hidden_dim=256, rank=32) == 279,105 params."""
    model = QSEAModule(dim=1024, hidden_dim=256, rank=32, variant="single_gate")
    assert model.count_trainable_parameters() == 279_105

    # Verify v_L and U_r are registered frozen buffers, not trainable parameters
    param_names = {name for name, _ in model.named_parameters()}
    buffer_names = {name for name, _ in model.named_buffers()}
    assert "v_l" in buffer_names and "u_r" in buffer_names
    assert "v_l" not in param_names and "u_r" not in param_names

    # DirectResidualMLP parameter-matching check
    mlp = DirectResidualMLP(dim=1024, match_qsea_params=279_105)
    assert abs(mlp.count_trainable_parameters() - 279_105) < 1_500


def test_qsea_two_gate_exact_parameter_count_279362() -> None:
    """Exact specification check: two_gate QSEAModule(1024, 256, 32) == 279,362 trainable params."""
    model = QSEAModule(dim=1024, hidden_dim=256, rank=32, variant="two_gate")
    assert model.count_trainable_parameters() == 279_362

    param_names = {name for name, _ in model.named_parameters()}
    buffer_names = {name for name, _ in model.named_buffers()}
    assert "v_l" in buffer_names and "u_r" in buffer_names
    assert "v_l" not in param_names and "u_r" not in param_names
    assert "gate_global_head.weight" in param_names
    assert "gate_residual_head.weight" in param_names


def test_qsea_two_gate_mathematical_identities_and_equivalence() -> None:
    torch.manual_seed(17)
    dim, h, r = 64, 32, 8
    v_l = torch.randn(dim) * 0.25
    u_r, _ = torch.linalg.qr(torch.randn(dim, r))
    e = safe_l2_norm(torch.randn(16, dim))

    two_gate = QSEAModule(dim=dim, hidden_dim=h, rank=r, v_l=v_l, u_r=u_r, variant="two_gate")
    two_gate.eval()

    # 1. Output strictly unit-norm + structured fields populated
    out = two_gate.forward(e)
    norms = torch.linalg.vector_norm(out.e_prime, ord=2, dim=-1)
    torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)
    assert out.gamma_g.shape == (16, 1)
    assert out.gamma_r.shape == (16, 1)
    assert out.a.shape == (16, r)
    assert out.m.shape == (16, r)
    assert out.m_logits.shape == (16, r)

    # 2. gamma_g = 0, gamma_r = 0 -> exact frozen baseline e_i
    zeros = torch.zeros(16, 1)
    out_zero = two_gate.forward(e, override_gamma_g=zeros, override_gamma_r=zeros)
    torch.testing.assert_close(out_zero.e_prime, e, atol=1e-6, rtol=1e-6)

    # 3. gamma_g = 1, gamma_r = 0 -> exact GlobalShift norm(e_i + v_L)
    ones = torch.ones(16, 1)
    out_global_only = two_gate.forward(e, override_gamma_g=ones, override_gamma_r=zeros)
    expected_global = safe_l2_norm(e + v_l.unsqueeze(0))
    torch.testing.assert_close(out_global_only.e_prime, expected_global, atol=1e-6, rtol=1e-6)

    # 4. Identical gates gamma_g == gamma_r == gamma -> matches single_gate output (atol=1e-6)
    single_gate = QSEAModule(dim=dim, hidden_dim=h, rank=r, v_l=v_l, u_r=u_r, variant="single_gate")
    single_gate.shared.load_state_dict(two_gate.shared.state_dict())
    single_gate.coef_head.load_state_dict(two_gate.coef_head.state_dict())
    single_gate.mask_head.load_state_dict(two_gate.mask_head.state_dict())
    single_gate.gate_head.load_state_dict(two_gate.gate_global_head.state_dict())
    single_gate.eval()

    two_gate.gate_residual_head.load_state_dict(two_gate.gate_global_head.state_dict())
    out_sg = single_gate.forward(e)
    out_tg = two_gate.forward(e)
    torch.testing.assert_close(out_tg.e_prime, out_sg.e_prime, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_tg.gamma_g, out_sg.gamma, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_tg.gamma_r, out_sg.gamma, atol=1e-6, rtol=1e-6)


def test_qsea_two_gate_gradient_flow_and_independent_thresholding() -> None:
    torch.manual_seed(99)
    dim, h, r = 32, 16, 6
    v_l = torch.randn(dim) * 0.2
    u_r, _ = torch.linalg.qr(torch.randn(dim, r))
    model = QSEAModule(dim=dim, hidden_dim=h, rank=r, v_l=v_l, u_r=u_r, variant="two_gate")
    loss_fn = QSEALoss(lambda_en=0.2, lambda_coef=0.5, lambda_sel=0.5, lambda_reg=0.1)

    bsz = 8
    e = safe_l2_norm(torch.randn(bsz, dim))
    z = safe_l2_norm(torch.randn(bsz, dim))
    pos = safe_l2_norm(torch.randn(bsz, 2, dim))
    neg = safe_l2_norm(torch.randn(bsz, 4, dim))
    a_star = torch.randn(bsz, r)
    m_star = torch.randint(0, 2, (bsz, r)).float()
    b_vec = torch.randn(bsz, dim)

    model.train()
    out = model.forward(e)
    bd = loss_fn.compute_joint(out, e, z, pos, neg, a_star, m_star, b_vec)
    bd.total.backward()

    assert model.gate_global_head is not None and model.gate_residual_head is not None
    for name in ("gate_global_head.weight", "gate_global_head.bias", "gate_residual_head.weight", "gate_residual_head.bias"):
        param = dict(model.named_parameters())[name]
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"

    # Independent inference thresholding
    model.eval()
    model.set_gate_thresholds(gate_g_threshold=1.0, gate_r_threshold=0.0)
    out_g_zero = model.forward(e)
    torch.testing.assert_close(out_g_zero.gamma_g, torch.zeros_like(out_g_zero.gamma_g))
    assert (out_g_zero.gamma_r > 0.0).all()

    model.set_gate_thresholds(gate_g_threshold=0.0, gate_r_threshold=1.0)
    out_r_zero = model.forward(e)
    assert (out_r_zero.gamma_g > 0.0).all()
    torch.testing.assert_close(out_r_zero.gamma_r, torch.zeros_like(out_r_zero.gamma_r))


def test_two_gate_and_mask_diagnostics_nan_safety() -> None:
    # Constant-vector Pearson corr edge case -> 0.0 (no NaN)
    const_g = np.full(10, 0.5, dtype=np.float32)
    varying_r = np.linspace(0.1, 0.9, 10, dtype=np.float32)
    c_val = safe_pearson_corr(const_g, varying_r)
    assert np.isfinite(c_val) and c_val == 0.0

    # Perfect positive correlation
    assert safe_pearson_corr(varying_r, 2.0 * varying_r + 0.1) == pytest.approx(1.0, abs=1e-6)

    # Residual share on zero shifts -> 0.0 (no NaN)
    v_l = np.zeros(8, dtype=np.float32)
    u_r = np.eye(8, 4, dtype=np.float32)
    a = np.zeros((5, 4), dtype=np.float32)
    m = np.zeros((5, 4), dtype=np.float32)
    rho = compute_residual_share(v_l, u_r, a, m, np.zeros(5), np.zeros(5))
    assert np.all(np.isfinite(rho))
    np.testing.assert_allclose(rho, 0.0)

    # Mask quality edge cases: single-class targets (all 1s or all 0s) -> finite, no NaN
    probs = np.array([[0.2, 0.8, 0.6, 0.1], [0.9, 0.4, 0.7, 0.3]], dtype=np.float32)
    all_ones = np.ones_like(probs)
    all_zeros = np.zeros_like(probs)
    for target in (all_ones, all_zeros):
        q = compute_mask_quality(probs, m_star=target)
        assert q["mask_auroc"] is not None and np.isfinite(q["mask_auroc"])
        assert q["mask_f1"] is not None and np.isfinite(q["mask_f1"])

    # Full QSEAModule diagnostic pipeline with constant zero-thresholded gates -> finite
    model = QSEAModule(dim=16, hidden_dim=16, rank=4, variant="two_gate")
    model.eval()
    model.set_gate_thresholds(1.0, 1.0)
    e_np = safe_l2_norm(np.random.default_rng(0).standard_normal((12, 16))).astype(np.float32)
    m_star = np.random.default_rng(1).integers(0, 2, size=(12, 4)).astype(np.float32)
    diag = compute_qsea_gate_and_mask_diagnostics(model, e_np, m_star=m_star)
    for key, val in diag.items():
        assert val is not None and np.isfinite(val), f"Invalid diagnostic {key}={val}"
    assert diag["corr_gamma_g_gamma_r"] == 0.0
    assert diag["frac_gamma_r_below_0.1"] == 1.0

    # Pooled quantile vs. tail-fraction consistency:
    # Run 1 has 72% zeroed (theta=0.5), Runs 2..6 have 0% zeroed -> pooled 12% < 0.1 => p10 MUST be < 0.1
    run_1 = np.array([0.0] * 72 + [0.53] * 28, dtype=np.float32)
    other_runs = [np.full(100, 0.53, dtype=np.float32) for _ in range(5)]
    pooled = summarize_pooled_gate_arrays(
        gamma_g_arrays=[run_1, *other_runs],
        gamma_r_arrays=[run_1, *other_runs],
    )
    assert pooled["frac_gamma_r_below_0.1"] == pytest.approx(0.12, abs=1e-6)
    assert pooled["gamma_r_p10"] is not None and pooled["gamma_r_p10"] < 0.1


def test_qsea_unit_norm_and_gate_zero_recovers_baseline() -> None:
    torch.manual_seed(42)
    dim, h, r = 64, 32, 8
    v_l = torch.randn(dim) * 0.2
    u_r, _ = torch.linalg.qr(torch.randn(dim, r))
    e = safe_l2_norm(torch.randn(16, dim))

    for variant in ("single_gate", "two_gate", "no_gate"):
        model = QSEAModule(dim=dim, hidden_dim=h, rank=r, v_l=v_l, u_r=u_r, variant=variant)
        model.eval()
        out = model.forward(e)
        norms = torch.linalg.vector_norm(out.e_aligned, ord=2, dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)

        if variant != "no_gate":
            # Explicit override_gamma = 0 recovers exact baseline e
            out_zero = model.forward(e, override_gamma=torch.zeros(16, 1))
            torch.testing.assert_close(out_zero.e_aligned, e, atol=1e-6, rtol=1e-6)

            # Inference-only gate_threshold = 1.0 forces gamma = 0 -> exact baseline e
            model.set_gate_threshold(1.0)
            out_thresh = model.transform(e)
            torch.testing.assert_close(out_thresh, e, atol=1e-6, rtol=1e-6)


def test_all_baselines_implement_unified_interface_and_unit_norm() -> None:
    torch.manual_seed(7)
    dim, h, r = 32, 16, 6
    e_np = safe_l2_norm(np.random.default_rng(0).standard_normal((24, dim))).astype(np.float32)
    z_np = safe_l2_norm(np.random.default_rng(1).standard_normal((24, dim))).astype(np.float32)
    e = torch.from_numpy(e_np)
    v_l = np.mean(z_np - e_np, axis=0)
    u_r, _ = np.linalg.qr(np.random.default_rng(2).standard_normal((dim, r)))

    qsea = QSEAModule(dim=dim, hidden_dim=h, rank=r, v_l=v_l, u_r=u_r)
    models = [
        FrozenRetriever(),
        GlobalShift(v_l=v_l, alpha=0.8),
        ProcrustesAffine(dim=dim, mode="procrustes").fit(e_np, z_np),
        ProcrustesAffine(dim=dim, mode="ridge_affine", ridge_alpha=1.0).fit(e_np, z_np),
        DirectResidualMLP(dim=dim, match_qsea_params=qsea.count_trainable_parameters()),
        LowRankMapper(dim=dim, hidden_dim=h, rank=r, v_l=v_l, u_r=u_r),
        RandomSelectorQSEA(qsea_module=qsea, keep_prob=0.5, seed=42),
        LearningToSelectAdapter(dim=dim, hidden_dim=h),
        RawCoordinateQSEA(dim=dim, hidden_dim=h, v_l=v_l),
    ]

    for model in models:
        model.eval()
        out = model.transform(e)
        assert out.shape == e.shape
        norms = torch.linalg.vector_norm(out, ord=2, dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)


def test_backbone_prefix_rules() -> None:
    q_e5 = format_backbone_texts("intfloat/multilingual-e5-large", ["hello"], "query")
    d_e5 = format_backbone_texts("intfloat/multilingual-e5-large", ["world"], "document")
    assert q_e5 == ["query: hello"]
    assert d_e5 == ["passage: world"]

    q_bge = format_backbone_texts("BAAI/bge-m3", ["hello"], "query")
    d_bge = format_backbone_texts("BAAI/bge-m3", ["world"], "document")
    assert q_bge == ["hello"]
    assert d_bge == ["world"]


def test_gate_r_confidence_features_and_asymmetric_gate_bias_init() -> None:
    # Default flags strictly preserve legacy param counts
    sg_default = QSEAModule(dim=1024, hidden_dim=256, rank=32, variant="single_gate")
    tg_default = QSEAModule(dim=1024, hidden_dim=256, rank=32, variant="two_gate")
    assert sg_default.count_trainable_parameters() == 279_105
    assert tg_default.count_trainable_parameters() == 279_362

    # gate_r_confidence_features=True adds exactly +2 params to two_gate (279,364 without skip)
    tg_conf = QSEAModule(
        dim=1024,
        hidden_dim=256,
        rank=32,
        variant="two_gate",
        gate_r_confidence_features=True,
        init_gate_g_bias=1.0,
        init_gate_r_bias=-1.5,
    )
    assert tg_conf.count_trainable_parameters() == 279_364
    assert tg_conf.gate_global_head is not None and tg_conf.gate_residual_head is not None
    assert float(tg_conf.gate_global_head.bias.item()) == pytest.approx(1.0, abs=1e-6)
    assert float(tg_conf.gate_residual_head.bias.item()) == pytest.approx(-1.5, abs=1e-6)

    # Forward pass with confidence features produces valid unit-norm embeddings & residual_vec
    e = safe_l2_norm(torch.randn(8, 1024))
    out = tg_conf.forward(e)
    assert out.residual_vec is not None and out.residual_vec.shape == (8, 1024)
    norms = torch.linalg.vector_norm(out.e_aligned, ord=2, dim=-1)
    torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)


def test_linear_skip_ridge_init_and_checkpoint_roundtrip(tmp_path) -> None:
    rng = np.random.default_rng(77)
    dim, h, r, n = 32, 16, 6, 80
    e_tr = safe_l2_norm(rng.standard_normal((n, dim))).astype(np.float32)
    true_w = rng.standard_normal((dim, r)).astype(np.float32) * 0.3
    a_star = (e_tr @ true_w + 0.01 * rng.standard_normal((n, r))).astype(np.float32)
    v_l = (rng.standard_normal(dim) * 0.1).astype(np.float32)
    u_r, _ = np.linalg.qr(rng.standard_normal((dim, r)))
    u_r = u_r.astype(np.float32)

    qsea = QSEAModule(
        dim=dim,
        hidden_dim=h,
        rank=r,
        v_l=v_l,
        u_r=u_r,
        variant="two_gate",
        gate_r_confidence_features=True,
        use_linear_skip=True,
        init_gate_g_bias=1.0,
        init_gate_r_bias=-1.5,
    )
    lrm = LowRankMapper(
        dim=dim,
        hidden_dim=h,
        rank=r,
        v_l=v_l,
        u_r=u_r,
        variant="two_gate",
        use_linear_skip=True,
        init_gate_g_bias=1.0,
        init_gate_r_bias=-1.5,
    )
    qsea.init_linear_skip_from_ridge(e_tr, a_star, alpha=0.1)
    lrm.init_linear_skip_from_ridge(e_tr, a_star, alpha=0.1)

    # Identical closed-form Ridge weights on both QSEAModule and LowRankMapper
    assert qsea.linear_skip is not None and lrm.linear_skip is not None
    torch.testing.assert_close(qsea.linear_skip.weight, lrm.linear_skip.weight, atol=1e-6, rtol=1e-6)

    # Exact closed-form check against (E^T E + alpha I)^{-1} E^T A^*
    e64 = safe_l2_norm(e_tr.astype(np.float64))
    w_expected = np.linalg.solve(e64.T @ e64 + 0.1 * np.eye(dim), e64.T @ a_star.astype(np.float64))
    np.testing.assert_allclose(qsea.linear_skip.weight.detach().numpy(), w_expected.T, atol=1e-5)

    # Verify Ridge skip predicts a_star closely (high R^2 on train)
    e_t = torch.from_numpy(e_tr)
    pred_skip = qsea.linear_skip(e_t).detach().numpy()
    r2 = 1.0 - np.sum((a_star - pred_skip) ** 2) / np.sum(a_star**2)
    assert r2 > 0.9

    # Checkpoint save & reload reproduces exact outputs for both QSEAModule and LowRankMapper
    qsea.eval()
    lrm.eval()
    e_eval = safe_l2_norm(torch.randn(10, dim))
    y_qsea_orig = qsea.transform(e_eval)
    y_lrm_orig = lrm.transform(e_eval)

    q_path = tmp_path / "qsea_v2.pt"
    l_path = tmp_path / "lrm_v2.pt"
    torch.save(
        {
            "state_dict": qsea.state_dict(),
            "dim": dim,
            "hidden_dim": h,
            "rank": r,
            "variant": "two_gate",
            "gate_r_confidence_features": True,
            "use_linear_skip": True,
        },
        q_path,
    )
    torch.save(
        {
            "state_dict": lrm.state_dict(),
            "dim": dim,
            "hidden_dim": h,
            "rank": r,
            "variant": "two_gate",
            "use_linear_skip": True,
        },
        l_path,
    )

    q_ckpt = torch.load(q_path, map_location="cpu", weights_only=True)
    q_reloaded = QSEAModule(
        dim=q_ckpt["dim"],
        hidden_dim=q_ckpt["hidden_dim"],
        rank=q_ckpt["rank"],
        v_l=v_l,
        u_r=u_r,
        variant=q_ckpt["variant"],
        gate_r_confidence_features=q_ckpt["gate_r_confidence_features"],
        use_linear_skip=q_ckpt["use_linear_skip"],
    )
    q_reloaded.load_state_dict(q_ckpt["state_dict"])
    q_reloaded.eval()
    torch.testing.assert_close(q_reloaded.transform(e_eval), y_qsea_orig, atol=1e-6, rtol=1e-6)

    l_ckpt = torch.load(l_path, map_location="cpu", weights_only=True)
    l_reloaded = LowRankMapper(
        dim=l_ckpt["dim"],
        hidden_dim=l_ckpt["hidden_dim"],
        rank=l_ckpt["rank"],
        v_l=v_l,
        u_r=u_r,
        variant=l_ckpt["variant"],
        use_linear_skip=l_ckpt["use_linear_skip"],
    )
    l_reloaded.load_state_dict(l_ckpt["state_dict"])
    l_reloaded.eval()
    torch.testing.assert_close(l_reloaded.transform(e_eval), y_lrm_orig, atol=1e-6, rtol=1e-6)


def test_mask_temperature_sharpens_and_roundtrips_checkpoint(tmp_path) -> None:
    torch.manual_seed(31)
    dim, h, r = 32, 16, 8
    v_l = torch.randn(dim) * 0.2
    u_r, _ = torch.linalg.qr(torch.randn(dim, r))
    e = safe_l2_norm(torch.randn(12, dim))

    with pytest.raises(ValueError):
        QSEAModule(dim=dim, hidden_dim=h, rank=r, mask_temperature=0.0)
    with pytest.raises(ValueError):
        QSEAModule(dim=dim, hidden_dim=h, rank=r, mask_temperature=-0.5)

    m_t1 = QSEAModule(dim=dim, hidden_dim=h, rank=r, v_l=v_l, u_r=u_r, variant="two_gate", mask_temperature=1.0)
    m_t05 = QSEAModule(dim=dim, hidden_dim=h, rank=r, v_l=v_l, u_r=u_r, variant="two_gate", mask_temperature=0.5)
    m_t05.load_state_dict(m_t1.state_dict())
    m_t1.eval()
    m_t05.eval()

    # Exact legacy param counts unaffected by mask_temperature
    assert m_t05.count_trainable_parameters() == m_t1.count_trainable_parameters()

    out_1 = m_t1.forward(e)
    out_05 = m_t05.forward(e)
    torch.testing.assert_close(out_05.m_logits, out_1.m_logits, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_05.m, torch.sigmoid(out_05.m_logits / 0.5), atol=1e-6, rtol=1e-6)

    # Temperature 0.5 strictly sharpens non-zero mask logits away from 0.5
    nonzero = out_1.m_logits.abs() > 1e-4
    assert nonzero.any()
    assert ((out_05.m[nonzero] - 0.5).abs() > (out_1.m[nonzero] - 0.5).abs()).all()

    # Checkpoint save/reload round-trip reproduces exact outputs
    ckpt_path = tmp_path / "qsea_v3_temp.pt"
    torch.save(
        {
            "state_dict": m_t05.state_dict(),
            "dim": dim,
            "hidden_dim": h,
            "rank": r,
            "variant": "two_gate",
            "mask_temperature": m_t05.mask_temperature,
        },
        ckpt_path,
    )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    reloaded = QSEAModule(
        dim=payload["dim"],
        hidden_dim=payload["hidden_dim"],
        rank=payload["rank"],
        v_l=v_l,
        u_r=u_r,
        variant=payload["variant"],
        mask_temperature=float(payload.get("mask_temperature", 1.0)),
    )
    reloaded.load_state_dict(payload["state_dict"])
    reloaded.eval()
    out_reloaded = reloaded.forward(e)
    torch.testing.assert_close(out_reloaded.m, out_05.m, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_reloaded.e_aligned, out_05.e_aligned, atol=1e-6, rtol=1e-6)
