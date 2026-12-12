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
