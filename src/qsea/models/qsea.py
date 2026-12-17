"""Stage C: Query-Conditioned Selective English Alignment (Q-SEA) Module T_Theta(e_i, L)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qsea.models.base import BaseQueryAligner
from qsea.utils.math_ops import EPS, safe_l2_norm

GateVariant = Literal["single_gate", "two_gate", "no_gate"]


@dataclass
class QSEAOutput:
    """Structured forward output of QSEAModule for loss computation and diagnostics."""

    e_aligned: torch.Tensor  # (B, D) unit-normalized aligned query embedding e_i'
    a: torch.Tensor  # (B, r) predicted residual coefficients a_i
    m_logits: torch.Tensor  # (B, r) pre-sigmoid selection logits
    m: torch.Tensor  # (B, r) selection probabilities in (0, 1)^r
    gamma: torch.Tensor  # (B, 1) effective gate (single_gate, mean of two gates, or ones)
    gamma_global: torch.Tensor  # (B, 1) global shift gate gamma_g (equals gamma for single/no gate)
    gamma_residual: torch.Tensor  # (B, 1) residual gate gamma_r (equals gamma for single/no gate)
    residual_vec: torch.Tensor | None = None  # (B, D) gated residual shift gamma_r * U_r (m * a)
    anchor_vec: torch.Tensor | None = None  # (B, D) detached safe anchor norm(e_i + gamma_g.detach() * v_L)

    @property
    def e_prime(self) -> torch.Tensor:
        """Alias for e_aligned matching mathematical notation e_i'."""
        return self.e_aligned

    @property
    def gamma_g(self) -> torch.Tensor:
        """Alias for global shift gate gamma_{g,i}."""
        return self.gamma_global

    @property
    def gamma_r(self) -> torch.Tensor:
        """Alias for residual shift gate gamma_{r,i}."""
        return self.gamma_residual


class QSEAModule(BaseQueryAligner):
    """Query-Conditioned Selective English Alignment module T_Theta(e_i, L).

    Architectures:
      Shared MLP: h_i = GELU(W_h e_i + b_h) in R^h
      a_i = W_a h_i + b_a (+ W_skip e_i if use_linear_skip) in R^r
      m_i = sigmoid(W_m h_i + b_m) in (0, 1)^r

      - single_gate (279,105 trainable params for D=1024, h=256, r=32 with defaults):
          gamma_i = sigmoid(w_g^T h_i + b_g)
          e_i' = norm(e_i + gamma_i [v_L + U_r (m_i * a_i)])

      - two_gate (279,362 trainable params for D=1024, h=256, r=32 with defaults;
                  279,364 with gate_r_confidence_features=True):
          gamma_{g,i} = sigmoid(w_g^T h_i + b_g)
          gamma_{r,i} = sigmoid(w_r^T z_r + b_r)
          e_i' = norm(e_i + gamma_{g,i} v_L + gamma_{r,i} U_r (m_i * a_i))

      - no_gate:
          e_i' = norm(e_i + v_L + U_r (m_i * a_i))
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int = 256,
        rank: int = 32,
        v_l: np.ndarray | torch.Tensor | None = None,
        u_r: np.ndarray | torch.Tensor | None = None,
        variant: GateVariant = "single_gate",
        gate_threshold: float = 0.0,
        gate_g_threshold: float | None = None,
        gate_r_threshold: float | None = None,
        dropout: float = 0.0,
        init_gate_g_bias: float | None = None,
        init_gate_r_bias: float | None = None,
        gate_r_confidence_features: bool = False,
        use_linear_skip: bool = False,
        mask_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if variant not in ("single_gate", "two_gate", "no_gate"):
            raise ValueError(f"Unsupported variant '{variant}'.")
        if float(mask_temperature) <= 0.0:
            raise ValueError(f"mask_temperature must be > 0.0, got {mask_temperature}")

        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.variant: GateVariant = variant
        self.dropout_rate = float(dropout)
        self.init_gate_g_bias = None if init_gate_g_bias is None else float(init_gate_g_bias)
        self.init_gate_r_bias = None if init_gate_r_bias is None else float(init_gate_r_bias)
        self.gate_r_confidence_features = bool(gate_r_confidence_features)
        self.use_linear_skip = bool(use_linear_skip)
        self.mask_temperature = float(mask_temperature)
        self.gate_threshold = float(gate_threshold)
        self.gate_g_threshold = (
            float(gate_threshold) if gate_g_threshold is None else float(gate_g_threshold)
        )
        self.gate_r_threshold = (
            float(gate_threshold) if gate_r_threshold is None else float(gate_r_threshold)
        )

        # Register frozen Stage A alignment space parameters as buffers (not trainable)
        v_l_tensor = (
            torch.zeros(self.dim, dtype=torch.float32)
            if v_l is None
            else torch.as_tensor(v_l, dtype=torch.float32).clone()
        )
        if v_l_tensor.shape != (self.dim,):
            raise ValueError(f"v_l must have shape ({self.dim},), got {tuple(v_l_tensor.shape)}")
        self.register_buffer("v_l", v_l_tensor)

        if u_r is None:
            eye = torch.eye(self.dim, dtype=torch.float32)
            u_r_tensor = eye[:, : self.rank].clone()
        else:
            u_r_tensor = torch.as_tensor(u_r, dtype=torch.float32).clone()
        if u_r_tensor.shape != (self.dim, self.rank):
            raise ValueError(
                f"u_r must have shape ({self.dim}, {self.rank}), got {tuple(u_r_tensor.shape)}"
            )
        self.register_buffer("u_r", u_r_tensor)

        # Shared MLP D -> h (+ optional dropout, 0 trainable parameters)
        self.shared = nn.Linear(self.dim, self.hidden_dim, bias=True)
        self.dropout = nn.Dropout(p=self.dropout_rate) if self.dropout_rate > 0.0 else nn.Identity()

        # Optional linear/Ridge skip connection for a_i
        self.linear_skip: nn.Linear | None = (
            nn.Linear(self.dim, self.rank, bias=False) if self.use_linear_skip else None
        )

        # Coefficient and selection mask heads
        self.coef_head = nn.Linear(self.hidden_dim, self.rank, bias=True)
        self.mask_head = nn.Linear(self.hidden_dim, self.rank, bias=True)

        # Gate head(s)
        if self.variant == "single_gate":
            self.gate_head: nn.Linear | None = nn.Linear(self.hidden_dim, 1, bias=True)
            self.gate_global_head: nn.Linear | None = None
            self.gate_residual_head: nn.Linear | None = None
            if self.init_gate_g_bias is not None:
                nn.init.constant_(self.gate_head.bias, self.init_gate_g_bias)
        elif self.variant == "two_gate":
            self.gate_head = None
            self.gate_global_head = nn.Linear(self.hidden_dim, 1, bias=True)
            gate_r_in_dim = self.hidden_dim + (2 if self.gate_r_confidence_features else 0)
            self.gate_residual_head = nn.Linear(gate_r_in_dim, 1, bias=True)
            if self.init_gate_g_bias is not None:
                nn.init.constant_(self.gate_global_head.bias, self.init_gate_g_bias)
            if self.init_gate_r_bias is not None:
                nn.init.constant_(self.gate_residual_head.bias, self.init_gate_r_bias)
        else:  # no_gate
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
        if e_u.ndim != 2 or e_u.shape[1] != self.dim:
            raise ValueError(f"Expected e_train of shape (N, {self.dim}), got {e_u.shape}")
        if a_t.ndim != 2 or a_t.shape != (e_u.shape[0], self.rank):
            raise ValueError(f"Expected a_star_train of shape ({e_u.shape[0]}, {self.rank}), got {a_t.shape}")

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
        """Freeze or unfreeze gate head parameters (used during Phase 1 warm-up)."""
        for head in (self.gate_head, self.gate_global_head, self.gate_residual_head):
            if head is not None:
                for p in head.parameters():
                    p.requires_grad = bool(trainable)

    def set_gate_threshold(self, threshold: float) -> None:
        """Set inference-only gate threshold (sets both theta_g and theta_r for two_gate)."""
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"gate_threshold must be in [0, 1], got {threshold}")
        val = float(threshold)
        self.gate_threshold = val
        self.gate_g_threshold = val
        self.gate_r_threshold = val

    def set_gate_thresholds(
        self,
        gate_g_threshold: float = 0.0,
        gate_r_threshold: float = 0.0,
    ) -> None:
        """Set independent inference-only thresholds theta_g and theta_r for two_gate mode."""
        if not (0.0 <= gate_g_threshold <= 1.0):
            raise ValueError(f"gate_g_threshold must be in [0, 1], got {gate_g_threshold}")
        if not (0.0 <= gate_r_threshold <= 1.0):
            raise ValueError(f"gate_r_threshold must be in [0, 1], got {gate_r_threshold}")
        self.gate_g_threshold = float(gate_g_threshold)
        self.gate_r_threshold = float(gate_r_threshold)
        self.gate_threshold = 0.5 * (self.gate_g_threshold + self.gate_r_threshold)

    def _apply_threshold(self, gate: torch.Tensor, threshold: float) -> torch.Tensor:
        if (not self.training) and threshold > 0.0:
            return torch.where(gate < threshold, torch.zeros_like(gate), gate)
        return gate

    @staticmethod
    def _normalized_mask_entropy(m: torch.Tensor) -> torch.Tensor:
        """Compute detached normalized binary entropy in [0, 1] for mask confidence features."""
        m_det = m.detach().clamp(min=1e-7, max=1.0 - 1e-7)
        ent = -(m_det * torch.log(m_det) + (1.0 - m_det) * torch.log(1.0 - m_det))
        return ent.mean(dim=-1, keepdim=True) / math.log(2.0)

    def forward(
        self,
        e: torch.Tensor,
        override_mask: torch.Tensor | None = None,
        override_gamma: torch.Tensor | None = None,
        override_gamma_g: torch.Tensor | None = None,
        override_gamma_r: torch.Tensor | None = None,
    ) -> QSEAOutput:
        """Run Q-SEA forward pass returning aligned embeddings and intermediate heads."""
        e_unit = safe_l2_norm(e, eps=EPS)
        h = self.dropout(F.gelu(self.shared(e_unit)))

        a = self.coef_head(h)  # (B, r)
        if self.linear_skip is not None:
            a = a + self.linear_skip(e_unit)
        m_logits = self.mask_head(h)  # (B, r)
        m = torch.sigmoid(m_logits / self.mask_temperature) if override_mask is None else override_mask

        # Residual reconstruction: U_r (m_i * a_i) -> (B, r) @ (r, D) = (B, D)
        gated_coef = m * a
        residual_shift = gated_coef @ self.u_r.t()
        v_l_row = self.v_l.unsqueeze(0)

        if self.variant == "single_gate":
            assert self.gate_head is not None
            gamma_raw = (
                torch.sigmoid(self.gate_head(h))
                if override_gamma is None
                else override_gamma
            )
            gamma = self._apply_threshold(gamma_raw, self.gate_threshold)
            gamma_global = gamma
            gamma_residual = gamma
            residual_vec = gamma * residual_shift
            delta = gamma * v_l_row + residual_vec
        elif self.variant == "two_gate":
            assert self.gate_global_head is not None and self.gate_residual_head is not None
            if override_gamma_g is not None:
                raw_g = override_gamma_g
            elif override_gamma is not None:
                raw_g = override_gamma
            else:
                raw_g = torch.sigmoid(self.gate_global_head(h))

            if override_gamma_r is not None:
                raw_r = override_gamma_r
            elif override_gamma is not None:
                raw_r = override_gamma
            else:
                if self.gate_r_confidence_features:
                    a_norm = torch.linalg.vector_norm(a.detach(), ord=2, dim=-1, keepdim=True)
                    mask_ent = self._normalized_mask_entropy(m)
                    gate_r_in = torch.cat([h, a_norm, mask_ent], dim=-1)
                else:
                    gate_r_in = h
                raw_r = torch.sigmoid(self.gate_residual_head(gate_r_in))

            gamma_global = self._apply_threshold(raw_g, self.gate_g_threshold)
            gamma_residual = self._apply_threshold(raw_r, self.gate_r_threshold)
            gamma = 0.5 * (gamma_global + gamma_residual)
            residual_vec = gamma_residual * residual_shift
            delta = gamma_global * v_l_row + residual_vec
        else:  # no_gate
            ones = torch.ones((e_unit.shape[0], 1), dtype=e_unit.dtype, device=e_unit.device)
            gamma = ones if override_gamma is None else override_gamma
            gamma_global = gamma
            gamma_residual = gamma
            residual_vec = residual_shift
            delta = v_l_row + residual_vec

        e_aligned = safe_l2_norm(e_unit + delta, eps=EPS)
        anchor_vec = safe_l2_norm(e_unit.detach() + gamma_global.detach() * v_l_row, eps=EPS)
        return QSEAOutput(
            e_aligned=e_aligned,
            a=a,
            m_logits=m_logits,
            m=m,
            gamma=gamma,
            gamma_global=gamma_global,
            gamma_residual=gamma_residual,
            residual_vec=residual_vec,
            anchor_vec=anchor_vec,
        )

    def transform(self, e: torch.Tensor) -> torch.Tensor:
        """Pure inference transformation requiring only source query embeddings e."""
        return self.forward(e).e_aligned
