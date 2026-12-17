"""Unit tests for Q-SEA loss functions (multi-positive InfoNCE exclusion & gradient flow)."""

from __future__ import annotations

import math

import pytest
import torch

from qsea.losses.objectives import (
    QSEALoss,
    margin_drop_penalty_loss,
    multi_positive_infonce_loss,
    regularization_loss,
    residual_focused_regularization_loss,
    selection_bce_loss,
)
from qsea.models.qsea import QSEAModule
from qsea.utils.math_ops import safe_l2_norm


def test_multi_positive_infonce_excludes_other_positives_from_denominator() -> None:
    tau = 0.2
    e = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    # Two positives with distinct scores against e: s1=0.8, s2=0.4
    pos = torch.tensor([[[0.8, 0.6, 0.0], [0.4, 0.0, 0.91651514]]], dtype=torch.float32)
    # Two hard negatives with scores: -0.2 and 0.1
    neg = torch.tensor([[[-0.2, 0.9797959, 0.0], [0.1, 0.0, 0.9949874]]], dtype=torch.float32)

    loss = multi_positive_infonce_loss(e, pos, neg, temperature=tau)

    # Exact manual computation: each positive's denominator contains ONLY itself + negatives
    neg_exp_sum = math.exp(-0.2 / tau) + math.exp(0.1 / tau)
    l1 = -math.log(math.exp(0.8 / tau) / (math.exp(0.8 / tau) + neg_exp_sum))
    l2 = -math.log(math.exp(0.4 / tau) / (math.exp(0.4 / tau) + neg_exp_sum))
    expected = 0.5 * (l1 + l2)
    assert float(loss.item()) == pytest.approx(expected, rel=1e-5, abs=1e-6)

    # Verify with padding mask on a 2-query batch with variable |P_i|
    pos_b = torch.cat([pos, torch.tensor([[[0.8, 0.6, 0.0], [0.0, 0.0, 0.0]]])], dim=0)
    pos_mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    neg_b = torch.cat([neg, neg], dim=0)
    e_b = torch.cat([e, e], dim=0)
    loss_b = multi_positive_infonce_loss(e_b, pos_b, neg_b, pos_mask=pos_mask, temperature=tau)
    assert float(loss_b.item()) == pytest.approx(0.5 * (expected + l1), rel=1e-5, abs=1e-6)


def test_regularization_margin_and_warmup_fallback() -> None:
    e0 = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    e1 = torch.tensor([[0.0, 1.0]], dtype=torch.float32)
    m = torch.tensor([[0.5, 0.5, 1.0, 0.0]], dtype=torch.float32)
    eta = 0.2
    # ||e1 - e0||_2^2 = 2.0, (eta / r) * ||m||_1 = (0.2 / 4) * 2.0 = 0.1
    l_reg = regularization_loss(e1, e0, m=m, eta=eta)
    assert float(l_reg.item()) == pytest.approx(2.1, abs=1e-6)

    # Margin drop penalty: orig margin = 0.5, aligned margin = 0.2 -> drop = 0.3
    b = torch.tensor([[0.5, 0.2]], dtype=torch.float32)
    assert float(margin_drop_penalty_loss(e0, e1, b).item()) == pytest.approx(0.3, abs=1e-6)
    # No penalty when aligned improves margin
    b_improved = torch.tensor([[0.1, 0.8]], dtype=torch.float32)
    assert float(margin_drop_penalty_loss(e0, e1, b_improved).item()) == pytest.approx(0.0, abs=1e-6)

    # Phase 1 warm-up fallback when lambda_coef == lambda_sel == 0
    model = QSEAModule(dim=8, hidden_dim=16, rank=4)
    out = model.forward(safe_l2_norm(torch.randn(4, 8)))
    loss_fn = QSEALoss(lambda_coef=0.0, lambda_sel=0.0)
    bd = loss_fn.compute_warmup(out, a_star=torch.randn(4, 4), m_star=torch.ones(4, 4))
    assert float(bd.total.item()) == pytest.approx(float((bd.coef + bd.sel).item()), abs=1e-6)
    assert float(bd.total.item()) > 0.0


def test_gradient_flow_through_all_qsea_parameters() -> None:
    torch.manual_seed(0)
    dim, h, r = 32, 16, 6
    model = QSEAModule(dim=dim, hidden_dim=h, rank=r, variant="single_gate")
    loss_fn = QSEALoss(lambda_en=0.2, lambda_coef=0.5, lambda_sel=0.5, lambda_reg=0.1, lambda_margin=0.1)

    bsz = 8
    e = safe_l2_norm(torch.randn(bsz, dim))
    z = safe_l2_norm(torch.randn(bsz, dim))
    pos = safe_l2_norm(torch.randn(bsz, 2, dim))
    neg = safe_l2_norm(torch.randn(bsz, 5, dim))
    a_star = torch.randn(bsz, r)
    m_star = torch.randint(0, 2, (bsz, r)).float()
    b_vec = torch.randn(bsz, dim)

    out = model.forward(e)
    bd = loss_fn.compute_joint(out, e, z, pos, neg, a_star, m_star, b_vec)
    bd.total.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"

    # Frozen buffers must not require gradients
    assert not model.v_l.requires_grad
    assert not model.u_r.requires_grad


def test_in_batch_negatives_strictly_mask_colliding_positive_doc_ids() -> None:
    tau = 0.2
    # Two queries in the same batch:
    # Query 0 has positive doc_idx=10 (emb d10)
    # Query 1 has positive doc_idx=10 (COLLIDING with Query 0!) and doc_idx=20 (non-colliding d20)
    e = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    d10 = torch.tensor([0.9, 0.4358899, 0.0], dtype=torch.float32)
    d20 = torch.tensor([0.2, 0.9797959, 0.0], dtype=torch.float32)
    h_neg = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)

    pos_embs = torch.stack(
        [
            torch.stack([d10, torch.zeros(3)]),  # query 0: 1 valid pos (doc 10) + 1 pad
            torch.stack([d10, d20]),  # query 1: 2 valid pos (doc 10, doc 20)
        ],
        dim=0,
    )
    pos_mask = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    pos_doc_indices = torch.tensor([[10, -1], [10, 20]], dtype=torch.long)
    neg_embs = h_neg.view(1, 1, 3).expand(2, 1, 3).clone()

    loss = multi_positive_infonce_loss(
        e,
        pos_embs,
        neg_embs,
        pos_mask=pos_mask,
        temperature=tau,
        use_in_batch_negatives=True,
        pos_doc_indices=pos_doc_indices,
    )

    # Analytical expectation:
    # Query 0: valid pos = d10 (score 0.9). Hard neg = h_neg (0.0).
    #   In-batch candidates from Query 1: d10 (doc 10 -> COLLISION, MUST BE MASKED!), d20 (doc 20 -> score 0.2, INCLUDED).
    s0_pos = 0.9 / tau
    s0_negs = math.exp(0.0 / tau) + math.exp(0.2 / tau)
    l_q0 = -math.log(math.exp(s0_pos) / (math.exp(s0_pos) + s0_negs))

    # Query 1: valid pos = d10 (0.4358899), d20 (0.9797959). Hard neg = h_neg (0.0).
    #   In-batch candidates from Query 0: d10 (doc 10 -> COLLISION with Query 1's P_1, MUST BE MASKED!), pad (-1 -> MASKED).
    s1_neg = math.exp(0.0 / tau)
    s1_p1 = 0.4358899 / tau
    s1_p2 = 0.9797959 / tau
    l_q1 = 0.5 * (
        -math.log(math.exp(s1_p1) / (math.exp(s1_p1) + s1_neg))
        - math.log(math.exp(s1_p2) / (math.exp(s1_p2) + s1_neg))
    )
    expected = 0.5 * (l_q0 + l_q1)
    assert float(loss.item()) == pytest.approx(expected, rel=1e-5, abs=1e-5)


def test_residual_focused_reg_zero_shift_penalty_at_mean_shift() -> None:
    e_orig = safe_l2_norm(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32))
    v_l = torch.tensor([0.2, 0.3, 0.1], dtype=torch.float32)
    e_at_mean = safe_l2_norm(e_orig + v_l.unsqueeze(0))
    zero_res = torch.zeros_like(e_orig)

    # Zero residual + e_aligned == norm(e_orig + v_L) + no mask -> exactly 0.0 penalty!
    l_zero = residual_focused_regularization_loss(
        e_aligned=e_at_mean,
        e_orig=e_orig,
        v_l=v_l,
        residual_vec=zero_res,
        m=None,
        lambda_res=0.5,
        lambda_shift=0.15,
        eta_sparsity=0.03,
    )
    assert float(l_zero.item()) == pytest.approx(0.0, abs=1e-7)

    # With mask m = 0.5 everywhere, penalty equals exactly eta_sparsity * 0.5
    m_half = torch.full((2, 4), 0.5, dtype=torch.float32)
    l_sparse = residual_focused_regularization_loss(
        e_aligned=e_at_mean,
        e_orig=e_orig,
        v_l=v_l,
        residual_vec=zero_res,
        m=m_half,
        lambda_res=0.5,
        lambda_shift=0.15,
        eta_sparsity=0.04,
    )
    assert float(l_sparse.item()) == pytest.approx(0.02, abs=1e-6)


def test_gain_weighted_and_soft_selection_bce_losses() -> None:
    # Coord 0 has large gain (|G|=1.0), Coord 1 has near-zero gain (|G|=1e-4)
    gains = torch.tensor([[1.0, 1e-4]], dtype=torch.float32)
    m_star = torch.tensor([[1.0, 1.0]], dtype=torch.float32)

    # Case A: wrong on high-gain coord 0, right on near-zero coord 1
    logits_wrong_high = torch.tensor([[-3.0, 3.0]], dtype=torch.float32)
    # Case B: right on high-gain coord 0, wrong on near-zero coord 1
    logits_wrong_low = torch.tensor([[3.0, -3.0]], dtype=torch.float32)

    # Unweighted BCE is identical for A and B, whereas gain_weighted_bce strongly penalizes A >> B
    bce_a = selection_bce_loss(logits_wrong_high, m_star, gains=gains, mode="bce")
    bce_b = selection_bce_loss(logits_wrong_low, m_star, gains=gains, mode="bce")
    assert float(bce_a.item()) == pytest.approx(float(bce_b.item()), abs=1e-6)

    gw_a = selection_bce_loss(logits_wrong_high, m_star, gains=gains, mode="gain_weighted_bce")
    gw_b = selection_bce_loss(logits_wrong_low, m_star, gains=gains, mode="gain_weighted_bce")
    assert float(gw_a.item()) > 10.0 * float(gw_b.item())

    # Soft BCE produces finite loss with sigmoid(G / temp) targets
    soft_loss = selection_bce_loss(
        logits_wrong_low, m_star, gains=torch.tensor([[0.05, -0.05]]), mode="soft_bce", soft_sel_temp=0.01
    )
    assert torch.isfinite(soft_loss) and float(soft_loss.item()) > 0.0


def test_infonce_reduction_none_matches_mean() -> None:
    torch.manual_seed(12)
    bsz, dim = 6, 16
    e = safe_l2_norm(torch.randn(bsz, dim))
    pos = safe_l2_norm(torch.randn(bsz, 2, dim))
    neg = safe_l2_norm(torch.randn(bsz, 5, dim))
    pos_mask = torch.tensor(
        [[1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 0.0]]
    )
    pos_doc_indices = torch.tensor(
        [[0, 1], [2, -1], [3, 4], [5, -1], [6, 7], [8, -1]], dtype=torch.long
    )

    for use_ib in (False, True):
        per_q = multi_positive_infonce_loss(
            e,
            pos,
            neg,
            pos_mask=pos_mask,
            temperature=0.05,
            use_in_batch_negatives=use_ib,
            pos_doc_indices=pos_doc_indices,
            reduction="none",
        )
        mean_l = multi_positive_infonce_loss(
            e,
            pos,
            neg,
            pos_mask=pos_mask,
            temperature=0.05,
            use_in_batch_negatives=use_ib,
            pos_doc_indices=pos_doc_indices,
            reduction="mean",
        )
        assert per_q.shape == (bsz,)
        assert torch.isfinite(per_q).all()
        assert float(per_q.mean().item()) == pytest.approx(float(mean_l.item()), rel=1e-6, abs=1e-6)


def test_asymmetric_ranking_regret_behavior_and_zero_anchor_grad_on_gamma_g() -> None:
    from qsea.models.qsea import QSEAOutput

    # Construct 1 query with known positive [1,0,0] and negative [0,1,0]
    e_orig = torch.tensor([[0.6, 0.8, 0.0]], dtype=torch.float32)
    v_l = torch.tensor([0.4, -0.4, 0.0], dtype=torch.float32)
    pos = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=torch.float32)
    neg = torch.tensor([[[0.0, 1.0, 0.0]]], dtype=torch.float32)
    z_en = pos[:, 0, :]
    a_star = torch.zeros(1, 2)
    m_star = torch.ones(1, 2)
    b_vec = pos[:, 0, :] - neg[:, 0, :]

    gamma_g = torch.tensor([[1.0]], dtype=torch.float32)
    e_safe = safe_l2_norm(e_orig + gamma_g * v_l.unsqueeze(0))

    loss_fn = QSEALoss(
        temperature=0.2,
        lambda_en=0.0,
        lambda_coef=0.0,
        lambda_sel=0.0,
        lambda_reg=0.0,
        lambda_regret=2.0,
        regret_margin=0.02,
    )

    # Case 1: e_aligned is BETTER than e_safe (points directly at positive [1,0,0]) -> l_rank_full + margin <= l_rank_safe -> regret == 0
    out_better = QSEAOutput(
        e_aligned=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        a=a_star,
        m_logits=torch.zeros(1, 2),
        m=torch.full((1, 2), 0.5),
        gamma=gamma_g,
        gamma_global=gamma_g,
        gamma_residual=gamma_g,
        residual_vec=torch.zeros(1, 3),
        anchor_vec=e_safe.detach(),
    )
    bd_better = loss_fn.compute_joint(out_better, e_orig, z_en, pos, neg, a_star, m_star, b_vec, v_l=v_l)
    assert "l_regret" in bd_better
    assert float(bd_better["l_regret"].item()) == pytest.approx(0.0, abs=1e-7)

    # Case 2: residual DEGRADES ranking (points toward negative [0,1,0]) -> regret > 0
    out_worse = QSEAOutput(
        e_aligned=torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32),
        a=a_star,
        m_logits=torch.zeros(1, 2),
        m=torch.full((1, 2), 0.5),
        gamma=gamma_g,
        gamma_global=gamma_g,
        gamma_residual=gamma_g,
        residual_vec=torch.zeros(1, 3),
        anchor_vec=e_safe.detach(),
    )
    bd_worse = loss_fn.compute_joint(out_worse, e_orig, z_en, pos, neg, a_star, m_star, b_vec, v_l=v_l)
    assert float(bd_worse["l_regret"].item()) > 0.0
    assert float(bd_worse.total.item()) == pytest.approx(
        float((bd_worse.rank + 2.0 * bd_worse["l_regret"]).item()), abs=1e-6
    )

    # Case 3: Zero gradient on gamma_g via the anchor branch
    # Build a two-gate QSEAModule and check (a) anchor_vec is strictly detached,
    # and (b) when e_aligned is independent of gamma_g (e.g. detached) while gamma_global requires_grad,
    # backpropagating l_regret produces ZERO gradient on gate_global_head.
    torch.manual_seed(5)
    model = QSEAModule(dim=8, hidden_dim=16, rank=4, v_l=torch.randn(8) * 0.2, variant="two_gate")
    e_batch = safe_l2_norm(torch.randn(4, 8))
    out_m = model.forward(e_batch)
    assert out_m.anchor_vec is not None and (not out_m.anchor_vec.requires_grad)

    # Even if anchor_vec is omitted so QSEALoss builds e_safe from output.gamma_global, gamma_global is detached
    e_bad = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, requires_grad=True)
    gamma_g_live = torch.tensor([[0.8]], dtype=torch.float32, requires_grad=True)
    out_anchor_only = QSEAOutput(
        e_aligned=e_bad,
        a=a_star,
        m_logits=torch.zeros(1, 2),
        m=torch.full((1, 2), 0.5),
        gamma=gamma_g_live,
        gamma_global=gamma_g_live,
        gamma_residual=gamma_g_live,
        residual_vec=torch.zeros(1, 3),
        anchor_vec=None,
    )
    bd_anchor = loss_fn.compute_joint(
        out_anchor_only, e_orig, z_en, pos, neg, a_star, m_star, b_vec, v_l=v_l
    )
    bd_anchor["l_regret"].backward()
    assert gamma_g_live.grad is None
    assert e_bad.grad is not None and e_bad.grad.abs().sum().item() > 0.0


def test_target_density_sparsity_zero_at_target_and_symmetric() -> None:
    e_orig = safe_l2_norm(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32))
    v_l = torch.tensor([0.2, 0.1, 0.0], dtype=torch.float32)
    e_at_mean = safe_l2_norm(e_orig + v_l.unsqueeze(0))
    zero_res = torch.zeros_like(e_orig)
    target = 0.58
    delta = 0.20

    m_exact = torch.full((2, 10), target, dtype=torch.float32)
    m_above = torch.full((2, 10), target + delta, dtype=torch.float32)
    m_below = torch.full((2, 10), target - delta, dtype=torch.float32)

    # Residual-focused regularization with target_density
    l_exact = residual_focused_regularization_loss(
        e_at_mean,
        e_orig,
        v_l,
        zero_res,
        m=m_exact,
        lambda_res=0.5,
        lambda_shift=0.15,
        eta_sparsity=4.0,
        sparsity_mode="target_density",
        target_mask_density=target,
    )
    l_above = residual_focused_regularization_loss(
        e_at_mean,
        e_orig,
        v_l,
        zero_res,
        m=m_above,
        lambda_res=0.5,
        lambda_shift=0.15,
        eta_sparsity=4.0,
        sparsity_mode="target_density",
        target_mask_density=target,
    )
    l_below = residual_focused_regularization_loss(
        e_at_mean,
        e_orig,
        v_l,
        zero_res,
        m=m_below,
        lambda_res=0.5,
        lambda_shift=0.15,
        eta_sparsity=4.0,
        sparsity_mode="target_density",
        target_mask_density=target,
    )
    assert float(l_exact.item()) == pytest.approx(0.0, abs=1e-7)
    assert float(l_above.item()) == pytest.approx(4.0 * delta**2, abs=1e-6)
    assert float(l_below.item()) == pytest.approx(float(l_above.item()), abs=1e-6)

    # Origin regularization with target_density when e_aligned == e_orig
    l_orig_exact = regularization_loss(
        e_orig, e_orig, m=m_exact, eta=4.0, sparsity_mode="target_density", target_mask_density=target
    )
    l_orig_above = regularization_loss(
        e_orig, e_orig, m=m_above, eta=4.0, sparsity_mode="target_density", target_mask_density=target
    )
    l_orig_below = regularization_loss(
        e_orig, e_orig, m=m_below, eta=4.0, sparsity_mode="target_density", target_mask_density=target
    )
    assert float(l_orig_exact.item()) == pytest.approx(0.0, abs=1e-7)
    assert float(l_orig_above.item()) == pytest.approx(4.0 * delta**2, abs=1e-6)
    assert float(l_orig_below.item()) == pytest.approx(float(l_orig_above.item()), abs=1e-6)
