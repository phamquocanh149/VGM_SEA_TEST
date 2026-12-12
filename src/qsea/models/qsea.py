"""Stage C: Query-Conditioned Selective English Alignment (Q-SEA) Module T_Theta(e_i, L)."""

from __future__ import annotations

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
      a_i = W_a h_i + b_a in R^r, m_i = sigmoid(W_m h_i + b_m) in (0, 1)^r

      - single_gate (279,105 trainable params for D=1024, h=256, r=32):
          gamma_i = sigmoid(w_g^T h_i + b_g)
          e_i' = norm(e_i + gamma_i [v_L + U_r (m_i * a_i)])

      - two_gate (279,362 trainable params for D=1024, h=256, r=32):
          gamma_{g,i} = sigmoid(w_g^T h_i + b_g)
          gamma_{r,i} = sigmoid(w_r^T h_i + b_r)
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
    ) -> None:
        super().__init__()
        if variant not in ("single_gate", "two_gate", "no_gate"):
            raise ValueError(f"Unsupported variant '{variant}'.")

        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.variant: GateVariant = variant
        self.dropout_rate = float(dropout)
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

        # Coefficient and selection mask heads
        self.coef_head = nn.Linear(self.hidden_dim, self.rank, bias=True)
        self.mask_head = nn.Linear(self.hidden_dim, self.rank, bias=True)

        # Gate head(s)
        if self.variant == "single_gate":
            self.gate_head: nn.Linear | None = nn.Linear(self.hidden_dim, 1, bias=True)
            self.gate_global_head: nn.Linear | None = None
            self.gate_residual_head: nn.Linear | None = None
        elif self.variant == "two_gate":
            self.gate_head = None
            self.gate_global_head = nn.Linear(self.hidden_dim, 1, bias=True)
            self.gate_residual_head = nn.Linear(self.hidden_dim, 1, bias=True)
        else:  # no_gate
            self.gate_head = None
            self.gate_global_head = None
            self.gate_residual_head = None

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
        m_logits = self.mask_head(h)  # (B, r)
        m = torch.sigmoid(m_logits) if override_mask is None else override_mask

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
            delta = gamma * (v_l_row + residual_shift)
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
                raw_r = torch.sigmoid(self.gate_residual_head(h))

            gamma_global = self._apply_threshold(raw_g, self.gate_g_threshold)
            gamma_residual = self._apply_threshold(raw_r, self.gate_r_threshold)
            gamma = 0.5 * (gamma_global + gamma_residual)
            delta = gamma_global * v_l_row + gamma_residual * residual_shift
        else:  # no_gate
            ones = torch.ones((e_unit.shape[0], 1), dtype=e_unit.dtype, device=e_unit.device)
            gamma = ones if override_gamma is None else override_gamma
            gamma_global = gamma
            gamma_residual = gamma
            delta = v_l_row + residual_shift

        e_aligned = safe_l2_norm(e_unit + delta, eps=EPS)
        return QSEAOutput(
            e_aligned=e_aligned,
            a=a,
            m_logits=m_logits,
            m=m,
            gamma=gamma,
            gamma_global=gamma_global,
            gamma_residual=gamma_residual,
        )

    def transform(self, e: torch.Tensor) -> torch.Tensor:
        """Pure inference transformation requiring only source query embeddings e."""
        return self.forward(e).e_aligned
