"""Exact loss implementations for Q-SEA and baseline training."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from qsea.models.qsea import QSEAOutput
from qsea.utils.math_ops import EPS, batch_dot, safe_l2_norm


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
    regret: torch.Tensor | None = None

    @property
    def l_regret(self) -> torch.Tensor:
        return self.regret if self.regret is not None else torch.zeros_like(self.total)

    def to_dict(self) -> dict[str, torch.Tensor]:
        return {
            "total": self.total,
            "l_rank": self.rank,
            "l_en": self.en,
            "l_coef": self.coef,
            "l_sel": self.sel,
            "l_reg": self.reg,
            "l_margin": self.margin,
            "l_regret": self.l_regret,
        }

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.to_dict()[key]

    def __contains__(self, key: str) -> bool:
        return key in self.to_dict()


def multi_positive_infonce_loss(
    e_aligned: torch.Tensor,
    pos_embs: torch.Tensor,
    neg_embs: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
    neg_mask: torch.Tensor | None = None,
    temperature: float = 0.05,
    use_in_batch_negatives: bool = False,
    pos_doc_indices: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Multi-positive InfoNCE ranking loss excluding all other positives from each denominator.

    For each query i and each positive d+ in P_i:
        -log [ exp(e_i'^T x_{d+} / tau) / (exp(e_i'^T x_{d+} / tau) + sum_{d- in N_i} exp(e_i'^T x_{d-} / tau)) ]
    Equivalently:
        softplus(logsumexp_{d- in N_i}(e_i'^T x_{d-} / tau) - e_i'^T x_{d+} / tau).

    When `use_in_batch_negatives=True`, N_i augments hard negatives H_i with valid positive
    passages from other queries j != i in the batch, strictly masking out any doc whose
    `doc_idx` already belongs to P_i (zero false-negative collision inside the batch).

    Shapes:
        e_aligned:       (B, D)
        pos_embs:        (B, P, D)
        neg_embs:        (B, H, D)
        pos_mask:        (B, P) bool/float mask (1 for valid positives, 0 for padding)
        neg_mask:        (B, H) bool/float mask (1 for valid negatives, 0 for padding)
        pos_doc_indices: (B, P) long tensor of corpus doc indices (-1 for padding)
        reduction:       "mean" (scalar) or "none" (1-D tensor of shape (B,))
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if reduction not in ("mean", "none"):
        raise ValueError(f"Unsupported reduction '{reduction}'. Expected 'mean' or 'none'.")

    bsz, n_pos, dim = pos_embs.shape

    # Dot products scaled by temperature
    pos_logits = torch.einsum("bd,bpd->bp", e_aligned, pos_embs) / temperature  # (B, P)
    neg_logits = torch.einsum("bd,bhd->bh", e_aligned, neg_embs) / temperature  # (B, H)

    if neg_mask is not None:
        neg_valid = neg_mask.bool()
        if not torch.all(neg_valid.any(dim=1)):
            raise ValueError("Every query in batch must have at least one valid hard negative.")
        neg_logits = neg_logits.masked_fill(~neg_valid, float("-inf"))

    if use_in_batch_negatives and bsz > 1:
        device = e_aligned.device
        all_pos = pos_embs.reshape(bsz * n_pos, dim)  # (B*P, D)
        ib_logits = (e_aligned @ all_pos.t()) / temperature  # (B, B*P)

        if pos_mask is not None:
            flat_valid = pos_mask.bool().reshape(1, bsz * n_pos).expand(bsz, bsz * n_pos)
        else:
            flat_valid = torch.ones((bsz, bsz * n_pos), dtype=torch.bool, device=device)

        if pos_doc_indices is not None:
            flat_doc_ids = pos_doc_indices.reshape(1, bsz * n_pos)  # (1, B*P)
            flat_valid = flat_valid & (flat_doc_ids >= 0)

        # Exclude own query's positives (j == i)
        q_arange = torch.arange(bsz, device=device)
        owner_q = q_arange.repeat_interleave(n_pos)  # (B*P,)
        not_self = owner_q.unsqueeze(0) != q_arange.unsqueeze(1)  # (B, B*P)
        ib_valid = flat_valid & not_self

        # Strictly exclude any in-batch doc whose doc_idx already appears in P_i
        if pos_doc_indices is not None:
            own_doc_ids = pos_doc_indices.unsqueeze(-1)  # (B, P, 1)
            flat_doc_ids = pos_doc_indices.reshape(1, 1, bsz * n_pos)  # (1, 1, B*P)
            collision = ((own_doc_ids >= 0) & (own_doc_ids == flat_doc_ids)).any(dim=1)  # (B, B*P)
            ib_valid = ib_valid & (~collision)

        ib_logits = ib_logits.masked_fill(~ib_valid, float("-inf"))
        neg_logits = torch.cat([neg_logits, ib_logits], dim=1)

    # log(sum_{d- in N_i} exp(s_{d-})) -> shape (B, 1)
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

    if reduction == "none":
        return per_query_loss
    return per_query_loss.mean()


def soft_english_reference_loss(e_aligned: torch.Tensor, z_en: torch.Tensor) -> torch.Tensor:
    """Soft English Reference Loss: L_EN,i = 1 - e_i'^T z_i."""
    return (1.0 - batch_dot(e_aligned, z_en)).mean()


def coefficient_mse_loss(a_pred: torch.Tensor, a_star: torch.Tensor) -> torch.Tensor:
    """Coefficient MSE Loss: L_coef,i = (1/r) ||a_i - a_i^*||_2^2."""
    return F.mse_loss(a_pred, a_star, reduction="mean")


def selection_bce_loss(
    m_logits: torch.Tensor,
    m_star: torch.Tensor,
    gains: torch.Tensor | None = None,
    mode: str = "bce",
    soft_sel_temp: float = 0.01,
) -> torch.Tensor:
    """Selection BCE Loss supporting standard BCE, gain-weighted BCE, and soft-target BCE."""
    if mode == "bce" or gains is None:
        return F.binary_cross_entropy_with_logits(m_logits, m_star, reduction="mean")

    if mode == "gain_weighted_bce":
        abs_g = torch.abs(gains.detach())
        weights = (abs_g / (abs_g.mean() + 1e-8)).clamp(min=0.05, max=5.0)
        per_elem = F.binary_cross_entropy_with_logits(m_logits, m_star, reduction="none")
        return (weights * per_elem).sum() / (weights.sum() + 1e-8)

    if mode == "soft_bce":
        temp = max(float(soft_sel_temp), 1e-8)
        soft_targets = torch.sigmoid(gains.detach() / temp)
        return F.binary_cross_entropy_with_logits(m_logits, soft_targets, reduction="mean")

    raise ValueError(f"Unsupported sel_loss_mode '{mode}'. Expected bce, gain_weighted_bce, or soft_bce.")


def regularization_loss(
    e_aligned: torch.Tensor,
    e_orig: torch.Tensor,
    m: torch.Tensor | None = None,
    eta: float = 0.1,
    sparsity_mode: str = "l1",
    target_mask_density: float = 0.58,
) -> torch.Tensor:
    """Origin Regularization Loss: ||e_i' - e_i||_2^2 + eta * sparsity(m_i).

    sparsity_mode:
      - "l1": (eta / r) ||m_i||_1  (default)
      - "target_density": eta * (mean(m_i) - target_mask_density)^2
    """
    if sparsity_mode not in ("l1", "target_density"):
        raise ValueError(f"Unsupported sparsity_mode '{sparsity_mode}'. Expected 'l1' or 'target_density'.")
    shift_sq = torch.sum((e_aligned - e_orig) ** 2, dim=-1)  # (B,)
    if m is not None:
        if sparsity_mode == "target_density":
            sparsity = float(eta) * ((m.mean(dim=-1) - float(target_mask_density)) ** 2)
        else:
            sparsity = float(eta) * torch.mean(torch.abs(m), dim=-1)  # (eta / r) * ||m_i||_1
        return (shift_sq + sparsity).mean()
    return shift_sq.mean()


def residual_focused_regularization_loss(
    e_aligned: torch.Tensor,
    e_orig: torch.Tensor,
    v_l: torch.Tensor,
    residual_vec: torch.Tensor,
    m: torch.Tensor | None = None,
    lambda_res: float = 0.5,
    lambda_shift: float = 0.15,
    eta_sparsity: float = 0.03,
    sparsity_mode: str = "l1",
    target_mask_density: float = 0.58,
) -> torch.Tensor:
    """Residual-focused regularization avoiding over-penalizing the safe mean shift v_L.

    Computes:
        lambda_res * mean(||gamma_r * U_r(m * a)||_2^2)
      + lambda_shift * mean(||e_aligned - norm(e_orig + v_L)||_2^2)
      + eta_sparsity * l_sparsity   (omitted when m is None)

    Where l_sparsity is:
      - "l1": mean(|m|)
      - "target_density": mean((mean_r(m_i) - target_mask_density)^2)
    """
    if sparsity_mode not in ("l1", "target_density"):
        raise ValueError(f"Unsupported sparsity_mode '{sparsity_mode}'. Expected 'l1' or 'target_density'.")
    l_res = torch.sum(residual_vec**2, dim=-1).mean()
    mean_shifted = safe_l2_norm(safe_l2_norm(e_orig, eps=EPS) + v_l.unsqueeze(0), eps=EPS)
    l_shift = torch.sum((e_aligned - mean_shifted) ** 2, dim=-1).mean()
    total = float(lambda_res) * l_res + float(lambda_shift) * l_shift
    if m is not None:
        if sparsity_mode == "target_density":
            l_sparsity = ((m.mean(dim=-1) - float(target_mask_density)) ** 2).mean()
        else:
            l_sparsity = torch.mean(torch.abs(m))
        total = total + float(eta_sparsity) * l_sparsity
    return total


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
        use_in_batch_negatives: bool = False,
        reg_mode: str = "origin",
        lambda_res: float = 0.5,
        lambda_shift: float = 0.15,
        sel_loss_mode: str = "bce",
        soft_sel_temp: float = 0.01,
        sparsity_mode: str = "l1",
        target_mask_density: float = 0.58,
        lambda_regret: float = 0.0,
        regret_margin: float = 0.0,
    ) -> None:
        super().__init__()
        if reg_mode not in ("origin", "residual_focused"):
            raise ValueError(f"Unsupported reg_mode '{reg_mode}'.")
        if sel_loss_mode not in ("bce", "gain_weighted_bce", "soft_bce"):
            raise ValueError(f"Unsupported sel_loss_mode '{sel_loss_mode}'.")
        if sparsity_mode not in ("l1", "target_density"):
            raise ValueError(f"Unsupported sparsity_mode '{sparsity_mode}'.")
        self.temperature = float(temperature)
        self.lambda_en = float(lambda_en)
        self.lambda_coef = float(lambda_coef)
        self.lambda_sel = float(lambda_sel)
        self.lambda_reg = float(lambda_reg)
        self.eta_sparsity = float(eta_sparsity)
        self.lambda_margin = float(lambda_margin)
        self.use_in_batch_negatives = bool(use_in_batch_negatives)
        self.reg_mode = reg_mode
        self.lambda_res = float(lambda_res)
        self.lambda_shift = float(lambda_shift)
        self.sel_loss_mode = sel_loss_mode
        self.soft_sel_temp = float(soft_sel_temp)
        self.sparsity_mode = sparsity_mode
        self.target_mask_density = float(target_mask_density)
        self.lambda_regret = float(lambda_regret)
        self.regret_margin = float(regret_margin)

    def compute_warmup(
        self,
        output: QSEAOutput,
        a_star: torch.Tensor,
        m_star: torch.Tensor,
        gains: torch.Tensor | None = None,
    ) -> LossBreakdown:
        """Phase 1 warm-up: lambda_2 * L_coef + lambda_3 * L_sel.

        Falls back to unit weights (1.0 * L_coef + 1.0 * L_sel) if lambda_2 == lambda_3 == 0.
        """
        l_coef = coefficient_mse_loss(output.a, a_star)
        l_sel = selection_bce_loss(
            output.m_logits,
            m_star,
            gains=gains,
            mode=self.sel_loss_mode,
            soft_sel_temp=self.soft_sel_temp,
        )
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
            regret=zero,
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
        pos_doc_indices: torch.Tensor | None = None,
        gains: torch.Tensor | None = None,
        v_l: torch.Tensor | None = None,
    ) -> LossBreakdown:
        """Phase 2 joint loss: L_rank + l1*L_EN + l2*L_coef + l3*L_sel + reg_term + l5*L_margin + l_regret."""
        if self.lambda_regret > 0.0:
            l_rank_vec = multi_positive_infonce_loss(
                output.e_aligned,
                pos_embs=pos_embs,
                neg_embs=neg_embs,
                pos_mask=pos_mask,
                neg_mask=neg_mask,
                temperature=self.temperature,
                use_in_batch_negatives=self.use_in_batch_negatives,
                pos_doc_indices=pos_doc_indices,
                reduction="none",
            )
            l_rank = l_rank_vec.mean()
            if output.anchor_vec is not None:
                e_safe = output.anchor_vec.detach()
            elif v_l is not None:
                e_safe = safe_l2_norm(
                    safe_l2_norm(e_orig.detach(), eps=EPS)
                    + output.gamma_global.detach() * v_l.detach().unsqueeze(0),
                    eps=EPS,
                )
            else:
                raise ValueError(
                    "lambda_regret > 0 requires output.anchor_vec or v_l to construct the safe anchor."
                )
            with torch.no_grad():
                l_rank_safe = multi_positive_infonce_loss(
                    e_safe,
                    pos_embs=pos_embs,
                    neg_embs=neg_embs,
                    pos_mask=pos_mask,
                    neg_mask=neg_mask,
                    temperature=self.temperature,
                    use_in_batch_negatives=self.use_in_batch_negatives,
                    pos_doc_indices=pos_doc_indices,
                    reduction="none",
                )
            l_regret = F.relu(l_rank_vec - l_rank_safe + self.regret_margin).mean()
        else:
            l_rank = multi_positive_infonce_loss(
                output.e_aligned,
                pos_embs=pos_embs,
                neg_embs=neg_embs,
                pos_mask=pos_mask,
                neg_mask=neg_mask,
                temperature=self.temperature,
                use_in_batch_negatives=self.use_in_batch_negatives,
                pos_doc_indices=pos_doc_indices,
                reduction="mean",
            )
            l_regret = torch.zeros_like(l_rank)

        l_en = soft_english_reference_loss(output.e_aligned, z_en)
        l_coef = coefficient_mse_loss(output.a, a_star)
        l_sel = selection_bce_loss(
            output.m_logits,
            m_star,
            gains=gains,
            mode=self.sel_loss_mode,
            soft_sel_temp=self.soft_sel_temp,
        )
        if self.reg_mode == "residual_focused":
            if v_l is None or output.residual_vec is None:
                raise ValueError(
                    "reg_mode='residual_focused' requires v_l and output.residual_vec."
                )
            l_reg = residual_focused_regularization_loss(
                e_aligned=output.e_aligned,
                e_orig=e_orig,
                v_l=v_l,
                residual_vec=output.residual_vec,
                m=output.m,
                lambda_res=self.lambda_res,
                lambda_shift=self.lambda_shift,
                eta_sparsity=self.eta_sparsity,
                sparsity_mode=self.sparsity_mode,
                target_mask_density=self.target_mask_density,
            )
            reg_term = l_reg
        else:
            l_reg = regularization_loss(
                output.e_aligned,
                e_orig=e_orig,
                m=output.m,
                eta=self.eta_sparsity,
                sparsity_mode=self.sparsity_mode,
                target_mask_density=self.target_mask_density,
            )
            reg_term = self.lambda_reg * l_reg

        l_margin = margin_drop_penalty_loss(e_orig, output.e_aligned, b_vec)

        total = (
            l_rank
            + self.lambda_en * l_en
            + self.lambda_coef * l_coef
            + self.lambda_sel * l_sel
            + reg_term
            + self.lambda_margin * l_margin
            + self.lambda_regret * l_regret
        )
        return LossBreakdown(
            total=total,
            rank=l_rank,
            en=l_en,
            coef=l_coef,
            sel=l_sel,
            reg=l_reg,
            margin=l_margin,
            regret=l_regret,
        )
