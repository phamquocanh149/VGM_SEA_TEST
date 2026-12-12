"""Exact loss implementations for Q-SEA and baseline training."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from qsea.models.qsea import QSEAOutput
from qsea.utils.math_ops import batch_dot


@dataclass
class LossBreakdown:
    """Per-step loss breakdown for logging and verification."""

    total: torch.Tensor
    rank: torch.Tensor
    en: torch.Tensor
    coef: torch.Tensor
    sel: torch.Tensor
    reg: torch.Tensor
    margin: torch.Tensor


def multi_positive_infonce_loss(
    e_aligned: torch.Tensor,
    pos_embs: torch.Tensor,
    neg_embs: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
    neg_mask: torch.Tensor | None = None,
    temperature: float = 0.05,
) -> torch.Tensor:
    """Multi-positive InfoNCE ranking loss excluding all other positives from each denominator.

    For each query i and each positive d+ in P_i:
        -log [ exp(e_i'^T x_{d+} / tau) / (exp(e_i'^T x_{d+} / tau) + sum_{d- in H_i} exp(e_i'^T x_{d-} / tau)) ]
    Equivalently:
        softplus(logsumexp_{d- in H_i}(e_i'^T x_{d-} / tau) - e_i'^T x_{d+} / tau).

    Shapes:
        e_aligned: (B, D)
        pos_embs:  (B, P, D)
        neg_embs:  (B, H, D)
        pos_mask:  (B, P) bool/float mask (1 for valid positives, 0 for padding)
        neg_mask:  (B, H) bool/float mask (1 for valid negatives, 0 for padding)
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    # Dot products scaled by temperature
    pos_logits = torch.einsum("bd,bpd->bp", e_aligned, pos_embs) / temperature  # (B, P)
    neg_logits = torch.einsum("bd,bhd->bh", e_aligned, neg_embs) / temperature  # (B, H)

    if neg_mask is not None:
        neg_valid = neg_mask.bool()
        if not torch.all(neg_valid.any(dim=1)):
            raise ValueError("Every query in batch must have at least one valid hard negative.")
        neg_logits = neg_logits.masked_fill(~neg_valid, float("-inf"))

    # log(sum_{d- in H_i} exp(s_{d-})) -> shape (B, 1)
    neg_lse = torch.logsumexp(neg_logits, dim=1, keepdim=True)

    # For each d+ independently (excluding P_i \ {d+}):
    # log(exp(s+) + sum exp(s-)) - s+ = softplus(neg_lse - s+)
    per_pos_loss = F.softplus(neg_lse - pos_logits)  # (B, P)

    if pos_mask is not None:
        pos_weight = pos_mask.to(per_pos_loss.dtype)
        pos_counts = pos_weight.sum(dim=1)
        if not torch.all(pos_counts > 0):
            raise ValueError("Every query in batch must have at least one valid positive.")
        per_query_loss = (per_pos_loss * pos_weight).sum(dim=1) / pos_counts
    else:
        per_query_loss = per_pos_loss.mean(dim=1)

    return per_query_loss.mean()


def soft_english_reference_loss(e_aligned: torch.Tensor, z_en: torch.Tensor) -> torch.Tensor:
    """Soft English Reference Loss: L_EN,i = 1 - e_i'^T z_i."""
    return (1.0 - batch_dot(e_aligned, z_en)).mean()


def coefficient_mse_loss(a_pred: torch.Tensor, a_star: torch.Tensor) -> torch.Tensor:
    """Coefficient MSE Loss: L_coef,i = (1/r) ||a_i - a_i^*||_2^2."""
    return F.mse_loss(a_pred, a_star, reduction="mean")


def selection_bce_loss(m_logits: torch.Tensor, m_star: torch.Tensor) -> torch.Tensor:
    """Selection BCE Loss: BCEWithLogits(m_logits_i, m_i^*) averaged over r and batch."""
    return F.binary_cross_entropy_with_logits(m_logits, m_star, reduction="mean")


def regularization_loss(
    e_aligned: torch.Tensor,
    e_orig: torch.Tensor,
    m: torch.Tensor | None = None,
    eta: float = 0.1,
) -> torch.Tensor:
    """Regularization Loss: ||e_i' - e_i||_2^2 + (eta / r) ||m_i||_1."""
    shift_sq = torch.sum((e_aligned - e_orig) ** 2, dim=-1)  # (B,)
    if m is not None:
        sparsity = eta * torch.mean(torch.abs(m), dim=-1)  # (eta / r) * ||m_i||_1
        return (shift_sq + sparsity).mean()
    return shift_sq.mean()


def margin_drop_penalty_loss(
    e_orig: torch.Tensor,
    e_aligned: torch.Tensor,
    b_vec: torch.Tensor,
) -> torch.Tensor:
    """Optional Margin-Drop Penalty: max(0, (e_i^T b_i) - (e_i'^T b_i))."""
    orig_margin = batch_dot(e_orig, b_vec)
    aligned_margin = batch_dot(e_aligned, b_vec)
    return F.relu(orig_margin - aligned_margin).mean()


def coordinate_importance_loss(
    coord_logits: torch.Tensor,
    e_orig: torch.Tensor,
    b_vec: torch.Tensor,
) -> torch.Tensor:
    """Supervision for LearningToSelectAdapter via coordinate margin importance e_{ij}(p_{ij}-n_{ij})."""
    target_mask = (e_orig * b_vec > 0.0).to(coord_logits.dtype)
    return F.binary_cross_entropy_with_logits(coord_logits, target_mask, reduction="mean")


class QSEALoss(nn.Module):
    """Composite objective supporting Phase 1 warm-up and Phase 2 joint training."""

    def __init__(
        self,
        temperature: float = 0.05,
        lambda_en: float = 0.2,
        lambda_coef: float = 0.5,
        lambda_sel: float = 0.5,
        lambda_reg: float = 0.05,
        eta_sparsity: float = 0.1,
        lambda_margin: float = 0.0,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.lambda_en = float(lambda_en)
        self.lambda_coef = float(lambda_coef)
        self.lambda_sel = float(lambda_sel)
        self.lambda_reg = float(lambda_reg)
        self.eta_sparsity = float(eta_sparsity)
        self.lambda_margin = float(lambda_margin)

    def compute_warmup(
        self,
        output: QSEAOutput,
        a_star: torch.Tensor,
        m_star: torch.Tensor,
    ) -> LossBreakdown:
        """Phase 1 warm-up: lambda_2 * L_coef + lambda_3 * L_sel.

        Falls back to unit weights (1.0 * L_coef + 1.0 * L_sel) if lambda_2 == lambda_3 == 0.
        """
        l_coef = coefficient_mse_loss(output.a, a_star)
        l_sel = selection_bce_loss(output.m_logits, m_star)
        w_coef = self.lambda_coef
        w_sel = self.lambda_sel
        if w_coef == 0.0 and w_sel == 0.0:
            w_coef = 1.0
            w_sel = 1.0
        total = w_coef * l_coef + w_sel * l_sel
        zero = torch.zeros_like(total)
        return LossBreakdown(
            total=total,
            rank=zero,
            en=zero,
            coef=l_coef,
            sel=l_sel,
            reg=zero,
            margin=zero,
        )

    def compute_joint(
        self,
        output: QSEAOutput,
        e_orig: torch.Tensor,
        z_en: torch.Tensor,
        pos_embs: torch.Tensor,
        neg_embs: torch.Tensor,
        a_star: torch.Tensor,
        m_star: torch.Tensor,
        b_vec: torch.Tensor,
        pos_mask: torch.Tensor | None = None,
        neg_mask: torch.Tensor | None = None,
    ) -> LossBreakdown:
        """Phase 2 joint loss: L_rank + l1*L_EN + l2*L_coef + l3*L_sel + l4*L_reg + l5*L_margin."""
        l_rank = multi_positive_infonce_loss(
            output.e_aligned,
            pos_embs=pos_embs,
            neg_embs=neg_embs,
            pos_mask=pos_mask,
            neg_mask=neg_mask,
            temperature=self.temperature,
        )
        l_en = soft_english_reference_loss(output.e_aligned, z_en)
        l_coef = coefficient_mse_loss(output.a, a_star)
        l_sel = selection_bce_loss(output.m_logits, m_star)
        l_reg = regularization_loss(
            output.e_aligned,
            e_orig=e_orig,
            m=output.m,
            eta=self.eta_sparsity,
        )
        l_margin = margin_drop_penalty_loss(e_orig, output.e_aligned, b_vec)

        total = (
            l_rank
            + self.lambda_en * l_en
            + self.lambda_coef * l_coef
            + self.lambda_sel * l_sel
            + self.lambda_reg * l_reg
            + self.lambda_margin * l_margin
        )
        return LossBreakdown(
            total=total,
            rank=l_rank,
            en=l_en,
            coef=l_coef,
            sel=l_sel,
            reg=l_reg,
            margin=l_margin,
        )
