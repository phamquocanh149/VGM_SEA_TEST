"""All required Q-SEA baselines and ablations under the unified BaseQueryAligner interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qsea.models.base import BaseQueryAligner
from qsea.models.qsea import GateVariant, QSEAModule
from qsea.utils.math_ops import EPS, safe_l2_norm


def compute_matched_hidden_dim(dim: int, target_params: int) -> int:
    """Compute hidden dimension h so DirectResidualMLP(D -> h -> D) matches target_params.

    DirectResidualMLP trainable params = (D * h + h) + (h * D + D) = (2D + 1) * h + D.
    """
    denom = 2 * dim + 1
    return max(1, int(round((target_params - dim) / denom)))


class FrozenRetriever(BaseQueryAligner):
    """Baseline 1: Identity transformation e_i' = norm(e_i)."""

    def transform(self, e: torch.Tensor) -> torch.Tensor:
        return safe_l2_norm(e, eps=EPS)


class GlobalShift(BaseQueryAligner):
    """Baseline 2: Global mean shift e_i' = norm(e_i + alpha * v_L)."""

    def __init__(self, v_l: np.ndarray | torch.Tensor, alpha: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("v_l", torch.as_tensor(v_l, dtype=torch.float32).clone())
        self.alpha = float(alpha)

    def set_alpha(self, alpha: float) -> None:
        self.alpha = float(alpha)

    def transform(self, e: torch.Tensor) -> torch.Tensor:
        e_unit = safe_l2_norm(e, eps=EPS)
        return safe_l2_norm(e_unit + self.alpha * self.v_l.unsqueeze(0), eps=EPS)


class ProcrustesAffine(BaseQueryAligner):
    """Baseline 3: Orthogonal Procrustes or Ridge-regularized Affine mapper fit on train pairs.

    - mode='procrustes': W^* = argmin_{W^T W = I} ||E_src W - E_en||_F, b = 0.
    - mode='ridge_affine': min_{W, b} ||E_src W + b - E_en||_F^2 + ridge * ||W||_F^2.
    """

    def __init__(
        self,
        dim: int,
        mode: Literal["procrustes", "ridge_affine"] = "procrustes",
        ridge_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        if mode not in ("procrustes", "ridge_affine"):
            raise ValueError(f"Unsupported mode '{mode}'.")
        self.dim = int(dim)
        self.mode = mode
        self.ridge_alpha = float(ridge_alpha)
        self.register_buffer("weight", torch.eye(self.dim, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(self.dim, dtype=torch.float32))

    def fit(self, e_train: np.ndarray, z_train: np.ndarray) -> "ProcrustesAffine":
        """Fit closed-form mapping strictly on train parallel query embeddings."""
        x = safe_l2_norm(np.asarray(e_train, dtype=np.float64), eps=EPS)
        y = safe_l2_norm(np.asarray(z_train, dtype=np.float64), eps=EPS)
        if x.shape != y.shape or x.shape[1] != self.dim:
            raise ValueError(f"Expected (N, {self.dim}) arrays, got {x.shape} and {y.shape}")

        if self.mode == "procrustes":
            cross = x.T @ y  # (D, D)
            u_mat, _, vt = np.linalg.svd(cross, full_matrices=True)
            w_star = u_mat @ vt
            b_star = np.zeros(self.dim, dtype=np.float64)
        else:
            # Ridge-regularized affine: center X and Y so bias is unpenalized
            x_mean = x.mean(axis=0, keepdims=True)
            y_mean = y.mean(axis=0, keepdims=True)
            xc = x - x_mean
            yc = y - y_mean
            lhs = xc.T @ xc + self.ridge_alpha * np.eye(self.dim, dtype=np.float64)
            rhs = xc.T @ yc
            w_star = np.linalg.solve(lhs, rhs)
            b_star = (y_mean - x_mean @ w_star).squeeze(0)

        self.weight.copy_(torch.from_numpy(w_star.astype(np.float32)))
        self.bias.copy_(torch.from_numpy(b_star.astype(np.float32)))
        return self

    def transform(self, e: torch.Tensor) -> torch.Tensor:
        e_unit = safe_l2_norm(e, eps=EPS)
        mapped = e_unit @ self.weight + self.bias.unsqueeze(0)
        return safe_l2_norm(mapped, eps=EPS)


class DirectResidualMLP(BaseQueryAligner):
    """Baseline 4: Direct D-dimensional residual MLP matching Q-SEA trainable parameter count."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        match_qsea_params: int | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        if hidden_dim is None:
            if match_qsea_params is None:
                raise ValueError("Specify either hidden_dim or match_qsea_params.")
            hidden_dim = compute_matched_hidden_dim(self.dim, match_qsea_params)
        self.hidden_dim = int(hidden_dim)
        self.fc1 = nn.Linear(self.dim, self.hidden_dim, bias=True)
        self.fc2 = nn.Linear(self.hidden_dim, self.dim, bias=True)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        e_unit = safe_l2_norm(e, eps=EPS)
        delta_hat = self.fc2(F.gelu(self.fc1(e_unit)))
        return safe_l2_norm(e_unit + delta_hat, eps=EPS)

    def transform(self, e: torch.Tensor) -> torch.Tensor:
        return self.forward(e)


@dataclass
class LowRankOutput:
    """Forward output for LowRankMapper (no selector mask)."""

    e_aligned: torch.Tensor
    a: torch.Tensor
    gamma: torch.Tensor
    residual_vec: torch.Tensor | None = None


class LowRankMapper(BaseQueryAligner):
    """Baseline 5: Identical to Q-SEA (v_L, U_r, shared MLP, a_i, optional gate) with m_i = 1."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int = 256,
        rank: int = 32,
        v_l: np.ndarray | torch.Tensor | None = None,
        u_r: np.ndarray | torch.Tensor | None = None,
        variant: GateVariant = "single_gate",
        dropout: float = 0.0,
        init_gate_g_bias: float | None = None,
        init_gate_r_bias: float | None = None,
        use_linear_skip: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.variant: GateVariant = variant
        self.dropout_rate = float(dropout)
        self.init_gate_g_bias = None if init_gate_g_bias is None else float(init_gate_g_bias)
        self.init_gate_r_bias = None if init_gate_r_bias is None else float(init_gate_r_bias)
        self.use_linear_skip = bool(use_linear_skip)

        v_l_t = (
            torch.zeros(self.dim, dtype=torch.float32)
            if v_l is None
            else torch.as_tensor(v_l, dtype=torch.float32).clone()
        )
        u_r_t = (
            torch.eye(self.dim, dtype=torch.float32)[:, : self.rank].clone()
            if u_r is None
            else torch.as_tensor(u_r, dtype=torch.float32).clone()
        )
        self.register_buffer("v_l", v_l_t)
        self.register_buffer("u_r", u_r_t)

        self.shared = nn.Linear(self.dim, self.hidden_dim, bias=True)
        self.dropout = nn.Dropout(p=self.dropout_rate) if self.dropout_rate > 0.0 else nn.Identity()
        self.linear_skip: nn.Linear | None = (
            nn.Linear(self.dim, self.rank, bias=False) if self.use_linear_skip else None
        )
        self.coef_head = nn.Linear(self.hidden_dim, self.rank, bias=True)
        if variant == "single_gate":
            self.gate_head: nn.Linear | None = nn.Linear(self.hidden_dim, 1, bias=True)
            self.gate_global_head: nn.Linear | None = None
            self.gate_residual_head: nn.Linear | None = None
            if self.init_gate_g_bias is not None:
                nn.init.constant_(self.gate_head.bias, self.init_gate_g_bias)
        elif variant == "two_gate":
            self.gate_head = None
            self.gate_global_head = nn.Linear(self.hidden_dim, 1, bias=True)
            self.gate_residual_head = nn.Linear(self.hidden_dim, 1, bias=True)
            if self.init_gate_g_bias is not None:
                nn.init.constant_(self.gate_global_head.bias, self.init_gate_g_bias)
            if self.init_gate_r_bias is not None:
                nn.init.constant_(self.gate_residual_head.bias, self.init_gate_r_bias)
        else:
            self.gate_head = None
            self.gate_global_head = None
            self.gate_residual_head = None

    def init_linear_skip_from_ridge(
        self,
        e_train: np.ndarray,
        a_star_train: np.ndarray,
        alpha: float = 10.0,
        coef_head_scale: float = 0.1,
    ) -> None:
        """Fit closed-form Ridge (E^T E + alpha I)^{-1} E^T A^* on train and load into linear_skip."""
        if self.linear_skip is None:
            raise RuntimeError("init_linear_skip_from_ridge called when use_linear_skip=False.")
        e_u = safe_l2_norm(np.asarray(e_train, dtype=np.float64), eps=EPS)
        a_t = np.asarray(a_star_train, dtype=np.float64)
        lhs = e_u.T @ e_u + float(alpha) * np.eye(self.dim, dtype=np.float64)
        rhs = e_u.T @ a_t
        w_ridge = np.linalg.solve(lhs, rhs)  # (D, r)
        with torch.no_grad():
            w_tensor = torch.from_numpy(w_ridge.T.astype(np.float32)).to(
                device=self.linear_skip.weight.device,
                dtype=self.linear_skip.weight.dtype,
            )
            self.linear_skip.weight.copy_(w_tensor)
            self.coef_head.weight.mul_(float(coef_head_scale))
            if self.coef_head.bias is not None:
                self.coef_head.bias.mul_(float(coef_head_scale))

    def set_gate_heads_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze gate head parameters during Phase 1 warm-up."""
        for head in (self.gate_head, self.gate_global_head, self.gate_residual_head):
            if head is not None:
                for p in head.parameters():
                    p.requires_grad = bool(trainable)

    def forward(self, e: torch.Tensor) -> LowRankOutput:
        e_unit = safe_l2_norm(e, eps=EPS)
        h = self.dropout(F.gelu(self.shared(e_unit)))
        a = self.coef_head(h)
        if self.linear_skip is not None:
            a = a + self.linear_skip(e_unit)
        residual_shift = a @ self.u_r.t()
        v_l_row = self.v_l.unsqueeze(0)

        if self.variant == "single_gate":
            assert self.gate_head is not None
            gamma = torch.sigmoid(self.gate_head(h))
            residual_vec = gamma * residual_shift
            delta = gamma * v_l_row + residual_vec
        elif self.variant == "two_gate":
            assert self.gate_global_head is not None and self.gate_residual_head is not None
            gg = torch.sigmoid(self.gate_global_head(h))
            gr = torch.sigmoid(self.gate_residual_head(h))
            gamma = 0.5 * (gg + gr)
            residual_vec = gr * residual_shift
            delta = gg * v_l_row + residual_vec
        else:
            gamma = torch.ones((e_unit.shape[0], 1), dtype=e_unit.dtype, device=e_unit.device)
            residual_vec = residual_shift
            delta = v_l_row + residual_vec

        e_aligned = safe_l2_norm(e_unit + delta, eps=EPS)
        return LowRankOutput(e_aligned=e_aligned, a=a, gamma=gamma, residual_vec=residual_vec)

    def transform(self, e: torch.Tensor) -> torch.Tensor:
        return self.forward(e).e_aligned


class RandomSelectorQSEA(BaseQueryAligner):
    """Baseline 6: Q-SEA with random binary/continuous mask matching average sparsity of m_i."""

    def __init__(
        self,
        qsea_module: QSEAModule,
        keep_prob: float = 0.5,
        continuous: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.qsea_module = qsea_module
        self.keep_prob = float(np.clip(keep_prob, 0.0, 1.0))
        self.continuous = bool(continuous)
        self.seed = int(seed)

    def transform(self, e: torch.Tensor) -> torch.Tensor:
        gen = torch.Generator(device=e.device)
        gen.manual_seed(self.seed)
        shape = (e.shape[0], self.qsea_module.rank)
        if self.continuous:
            # Uniform scaled to match expected value keep_prob
            raw = torch.rand(shape, generator=gen, device=e.device, dtype=e.dtype)
            rand_mask = torch.clamp(raw * (2.0 * self.keep_prob), 0.0, 1.0)
        else:
            probs = torch.full(shape, self.keep_prob, device=e.device, dtype=e.dtype)
            rand_mask = torch.bernoulli(probs, generator=gen)
        return self.qsea_module.forward(e, override_mask=rand_mask).e_aligned


@dataclass
class LearningToSelectOutput:
    """Forward output for LearningToSelectAdapter."""

    e_aligned: torch.Tensor
    coord_logits: torch.Tensor
    coord_weights: torch.Tensor


class LearningToSelectAdapter(BaseQueryAligner):
    """Baseline 7: Query-conditioned coordinate weighting s(e_i) * e_i without English shifting.

    Supervised by coordinate-wise margin importance e_{ij}(p_{ij} - n_{ij}) + ranking loss.
    """

    def __init__(self, dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.fc1 = nn.Linear(self.dim, self.hidden_dim, bias=True)
        self.fc2 = nn.Linear(self.hidden_dim, self.dim, bias=True)

    def forward(self, e: torch.Tensor) -> LearningToSelectOutput:
        e_unit = safe_l2_norm(e, eps=EPS)
        h = F.gelu(self.fc1(e_unit))
        coord_logits = self.fc2(h)
        # Positive coordinate importance weights centered around ~1.0 at initialization
        coord_weights = 2.0 * torch.sigmoid(coord_logits)
        e_aligned = safe_l2_norm(coord_weights * e_unit, eps=EPS)
        return LearningToSelectOutput(
            e_aligned=e_aligned,
            coord_logits=coord_logits,
            coord_weights=coord_weights,
        )

    def transform(self, e: torch.Tensor) -> torch.Tensor:
        return self.forward(e).e_aligned


class RawCoordinateQSEA(QSEAModule):
    """Ablation 9: Replace U_r with identity I_D (operating directly on raw coordinates)."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int = 256,
        v_l: np.ndarray | torch.Tensor | None = None,
        variant: GateVariant = "single_gate",
        gate_threshold: float = 0.0,
        dropout: float = 0.0,
        init_gate_g_bias: float | None = None,
        init_gate_r_bias: float | None = None,
        gate_r_confidence_features: bool = False,
        use_linear_skip: bool = False,
        mask_temperature: float = 1.0,
    ) -> None:
        super().__init__(
            dim=dim,
            hidden_dim=hidden_dim,
            rank=dim,
            v_l=v_l,
            u_r=torch.eye(dim, dtype=torch.float32),
            variant=variant,
            gate_threshold=gate_threshold,
            dropout=dropout,
            init_gate_g_bias=init_gate_g_bias,
            init_gate_r_bias=init_gate_r_bias,
            gate_r_confidence_features=gate_r_confidence_features,
            use_linear_skip=use_linear_skip,
            mask_temperature=mask_temperature,
        )


class TranslateToENEval:
    """Baseline 8 (Upper/Reference Benchmark): Wrapper around pre-translated EN queries z_i.

    Records optional translation latency statistics (ms/query) alongside retrieval evaluation.
    """

    def __init__(
        self,
        en_embeddings_by_qid: dict[str, np.ndarray],
        translation_latencies_ms: list[float] | None = None,
    ) -> None:
        self.en_embeddings_by_qid = {
            str(k): safe_l2_norm(np.asarray(v, dtype=np.float32), eps=EPS)
            for k, v in en_embeddings_by_qid.items()
        }
        self.translation_latencies_ms = (
            list(translation_latencies_ms) if translation_latencies_ms is not None else []
        )

    def get_embeddings(self, query_ids: list[str]) -> np.ndarray:
        """Return pre-translated English query embeddings ordered by `query_ids`."""
        return np.stack([self.en_embeddings_by_qid[str(qid)] for qid in query_ids], axis=0)

    def latency_summary(self) -> dict[str, float | None]:
        if not self.translation_latencies_ms:
            return {"translation_p50_ms": None, "translation_p95_ms": None}
        arr = np.asarray(self.translation_latencies_ms, dtype=np.float64)
        return {
            "translation_p50_ms": float(np.percentile(arr, 50)),
            "translation_p95_ms": float(np.percentile(arr, 95)),
        }
