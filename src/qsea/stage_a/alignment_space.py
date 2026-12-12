"""Stage A: Offline Alignment Space fitted strictly on the train split per (backbone, lang)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from qsea.utils.io import DataLeakageError, compute_id_list_hash, load_json, save_json
from qsea.utils.math_ops import EPS, safe_l2_norm


@dataclass
class AlignmentSpace:
    """Offline alignment space parameters (v_L, U_r) fitted exclusively on train queries."""

    lang: str
    backbone: str
    fit_split: str
    use_mean_shift: bool
    rank: int
    dim: int
    num_train: int
    v_l: np.ndarray  # (D,) float32
    u_r: np.ndarray  # (D, r) float32 with U_r^T U_r = I_r
    singular_values: np.ndarray  # (min(N, D),) float64
    energy_ratio: float
    residual_sum_norm: float
    fit_query_ids_hash: str
    fit_query_ids: list[str]

    def project_residuals(self, e_src: np.ndarray, z_en: np.ndarray) -> np.ndarray:
        """Compute reference projection coefficients a_i^* = U_r^T ((z_i - e_i) - v_L)."""
        e_norm = safe_l2_norm(np.asarray(e_src, dtype=np.float64), eps=EPS)
        z_norm = safe_l2_norm(np.asarray(z_en, dtype=np.float64), eps=EPS)
        delta = z_norm - e_norm
        eps_res = delta - self.v_l.astype(np.float64)[None, :]
        return (eps_res @ self.u_r.astype(np.float64)).astype(np.float32)

    def save(self, path_prefix: str | Path) -> Path:
        """Serialize Stage A alignment space artifact to .npz and _meta.json."""
        if self.fit_split != "train":
            raise DataLeakageError(
                f"Refusing to serialize Stage A artifact fitted on non-train split '{self.fit_split}'."
            )
        prefix = Path(path_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        npz_path = Path(f"{prefix}.npz")
        np.savez_compressed(
            npz_path,
            v_l=self.v_l.astype(np.float32),
            u_r=self.u_r.astype(np.float32),
            singular_values=self.singular_values.astype(np.float64),
        )
        save_json(
            {
                "lang": self.lang,
                "backbone": self.backbone,
                "fit_split": self.fit_split,
                "use_mean_shift": self.use_mean_shift,
                "rank": self.rank,
                "dim": self.dim,
                "num_train": self.num_train,
                "energy_ratio": self.energy_ratio,
                "residual_sum_norm": self.residual_sum_norm,
                "fit_query_ids_hash": self.fit_query_ids_hash,
                "fit_query_ids": self.fit_query_ids,
            },
            f"{prefix}_meta.json",
        )
        return npz_path

    @classmethod
    def load(cls, path_prefix: str | Path) -> "AlignmentSpace":
        """Load and validate Stage A alignment space artifact from disk."""
        meta = load_json(f"{path_prefix}_meta.json")
        if meta.get("fit_split") != "train":
            raise DataLeakageError(
                f"Loaded Stage A artifact has invalid fit_split='{meta.get('fit_split')}'. "
                "Stage A must only be fitted on 'train'."
            )
        arrays = np.load(f"{path_prefix}.npz")
        return cls(
            lang=str(meta["lang"]),
            backbone=str(meta["backbone"]),
            fit_split=str(meta["fit_split"]),
            use_mean_shift=bool(meta["use_mean_shift"]),
            rank=int(meta["rank"]),
            dim=int(meta["dim"]),
            num_train=int(meta["num_train"]),
            v_l=np.asarray(arrays["v_l"], dtype=np.float32),
            u_r=np.asarray(arrays["u_r"], dtype=np.float32),
            singular_values=np.asarray(arrays["singular_values"], dtype=np.float64),
            energy_ratio=float(meta["energy_ratio"]),
            residual_sum_norm=float(meta["residual_sum_norm"]),
            fit_query_ids_hash=str(meta["fit_query_ids_hash"]),
            fit_query_ids=list(meta.get("fit_query_ids", [])),
        )


def fit_alignment_space(
    e_train: np.ndarray,
    z_train: np.ndarray,
    rank: int,
    lang: str,
    backbone: str,
    query_ids: Sequence[str],
    split_name: str = "train",
    allowed_train_ids: Sequence[str] | None = None,
    forbidden_query_ids: Sequence[str] | None = None,
    use_mean_shift: bool = True,
) -> AlignmentSpace:
    """Fit Stage A offline alignment space strictly on `train` parallel pairs.

    Mathematical steps:
    1. Pairwise shift: Delta_i = z_i - e_i (after safe L2 normalization).
    2. Mean shift: v_L = (1/N) sum_i Delta_i (or 0 if use_mean_shift=False).
    3. Centered residual: epsilon_i = Delta_i - v_L (verifying ||sum_i epsilon_i||_2 ~ 0).
    4. Row-wise stack E in R^{N x D}; compute SVD E = A Sigma V^T.
    5. Take top-r right singular vectors U_r = V[:, :r] in R^{D x r} with U_r^T U_r = I_r.
    6. Compute residual energy ratio sum_{t=1}^r sigma_t^2 / sum_t sigma_t^2.
    """
    if split_name != "train":
        raise DataLeakageError(
            f"Stage A alignment space MUST be fitted only on 'train' split, got '{split_name}'."
        )

    e_arr = np.asarray(e_train, dtype=np.float64)
    z_arr = np.asarray(z_train, dtype=np.float64)
    if e_arr.ndim != 2 or z_arr.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got e={e_arr.shape}, z={z_arr.shape}")
    if e_arr.shape != z_arr.shape:
        raise ValueError(f"Shape mismatch: e_train={e_arr.shape} vs z_train={z_arr.shape}")

    n_samples, dim = e_arr.shape
    if n_samples == 0:
        raise ValueError("Cannot fit Stage A alignment space on empty train set.")
    if len(query_ids) != n_samples:
        raise ValueError(f"len(query_ids)={len(query_ids)} != N={n_samples}")

    qid_list = [str(q) for q in query_ids]
    qid_set = set(qid_list)
    if len(qid_set) != len(qid_list):
        raise DataLeakageError("Duplicate query IDs passed to Stage A fit_alignment_space.")

    if forbidden_query_ids is not None:
        overlap = qid_set.intersection(str(q) for q in forbidden_query_ids)
        if overlap:
            raise DataLeakageError(
                f"Stage A received {len(overlap)} non-train (dev/test) query IDs: {sorted(overlap)[:5]}"
            )

    if allowed_train_ids is not None:
        allowed_set = {str(q) for q in allowed_train_ids}
        unknown = qid_set.difference(allowed_set)
        if unknown:
            raise DataLeakageError(
                f"Stage A received {len(unknown)} query IDs outside allowed train split: {sorted(unknown)[:5]}"
            )

    max_rank = min(n_samples, dim)
    if rank <= 0 or rank > max_rank:
        raise ValueError(f"rank must satisfy 1 <= rank <= min(N, D)={max_rank}, got {rank}")

    # Safe L2 normalization
    e_unit = safe_l2_norm(e_arr, eps=EPS)
    z_unit = safe_l2_norm(z_arr, eps=EPS)

    # 1. Pairwise shift
    delta = z_unit - e_unit

    # 2. Mean shift (or zero vector for direct-SVD ablation)
    if use_mean_shift:
        v_l = np.mean(delta, axis=0)
    else:
        v_l = np.zeros(dim, dtype=np.float64)

    # 3. Centered residual
    residuals = delta - v_l[None, :]
    residual_sum_norm = float(np.linalg.norm(residuals.sum(axis=0), ord=2))
    if use_mean_shift and residual_sum_norm > 1e-6 * max(1.0, float(np.linalg.norm(residuals))):
        raise RuntimeError(
            f"Centered residuals failed zero-mean check: ||sum epsilon_i||_2 = {residual_sum_norm:.3e}"
        )

    # 4-5. SVD: E = A Sigma V^T
    _, singular_values, vt = np.linalg.svd(residuals, full_matrices=False)

    # 6. Top-r right singular vectors U_r = V[:, :r] in R^{D x r}
    u_r = vt[:rank, :].T.copy()

    # 7. Residual energy ratio
    sq_sv = singular_values**2
    total_energy = float(np.sum(sq_sv))
    if total_energy <= EPS:
        energy_ratio = 0.0
    else:
        energy_ratio = float(np.sum(sq_sv[:rank]) / total_energy)

    return AlignmentSpace(
        lang=lang,
        backbone=backbone,
        fit_split="train",
        use_mean_shift=use_mean_shift,
        rank=rank,
        dim=dim,
        num_train=n_samples,
        v_l=v_l.astype(np.float32),
        u_r=u_r.astype(np.float32),
        singular_values=singular_values.astype(np.float64),
        energy_ratio=energy_ratio,
        residual_sum_norm=residual_sum_norm,
        fit_query_ids_hash=compute_id_list_hash(qid_list),
        fit_query_ids=qid_list,
    )
