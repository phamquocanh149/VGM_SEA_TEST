"""Pre-training Stage A/B Feasibility Check and Residual Predictability Diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from qsea.encoding.index import FaissIndex
from qsea.evaluation.metrics import evaluate_rankings
from qsea.stage_a.alignment_space import AlignmentSpace
from qsea.stage_b.oracle import build_oracle_targets
from qsea.utils.math_ops import EPS, safe_l2_norm
from qsea.utils.seed import set_seed


@dataclass
class FeasibilityReport:
    """Structured pre-training feasibility report on held-out dev."""

    lang: str
    backbone: str
    rank: int
    energy_ratio: float
    residual_sum_norm: float
    oracle_metrics: dict[str, dict[str, float]]
    predictability: dict[str, float]
    active_direction_stats: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "lang": self.lang,
            "backbone": self.backbone,
            "rank": self.rank,
            "energy_ratio": self.energy_ratio,
            "residual_sum_norm": self.residual_sum_norm,
            "oracle_metrics": self.oracle_metrics,
            "predictability": self.predictability,
            "active_direction_stats": self.active_direction_stats,
        }


def _evaluate_ridge_predictability(
    e_train: np.ndarray,
    eps_train: np.ndarray,
    e_dev: np.ndarray,
    eps_dev: np.ndarray,
    u_r: np.ndarray,
    ridge_alpha: float = 1.0,
) -> dict[str, float]:
    """Fit a closed-form ridge regressor e_i -> epsilon_i on train and evaluate on dev."""
    x_tr = safe_l2_norm(np.asarray(e_train, dtype=np.float64), eps=EPS)
    y_tr = np.asarray(eps_train, dtype=np.float64)
    x_dv = safe_l2_norm(np.asarray(e_dev, dtype=np.float64), eps=EPS)
    y_dv = np.asarray(eps_dev, dtype=np.float64)

    dim = x_tr.shape[1]
    x_mean = x_tr.mean(axis=0, keepdims=True)
    y_mean = y_tr.mean(axis=0, keepdims=True)
    xc = x_tr - x_mean
    yc = y_tr - y_mean

    w = np.linalg.solve(xc.T @ xc + ridge_alpha * np.eye(dim, dtype=np.float64), xc.T @ yc)
    b = y_mean - x_mean @ w
    y_hat = x_dv @ w + b

    ss_res = float(np.sum((y_dv - y_hat) ** 2))
    ss_tot = float(np.sum(y_dv**2))
    r2 = 1.0 - (ss_res / max(ss_tot, EPS))

    u_mat = np.asarray(u_r, dtype=np.float64)
    a_star = y_dv @ u_mat
    a_hat = y_hat @ u_mat
    sign_acc = float(np.mean(np.sign(a_hat) == np.sign(a_star)))
    return {"ridge_r2": r2, "ridge_sign_accuracy": sign_acc}


def _evaluate_mlp_predictability(
    e_train: np.ndarray,
    eps_train: np.ndarray,
    e_dev: np.ndarray,
    eps_dev: np.ndarray,
    u_r: np.ndarray,
    hidden_dim: int = 128,
    epochs: int = 25,
    lr: float = 3e-3,
    seed: int = 42,
) -> dict[str, float]:
    """Fit a lightweight diagnostic MLP e_i -> epsilon_i on train and evaluate on dev."""
    set_seed(seed)
    x_tr = torch.from_numpy(safe_l2_norm(np.asarray(e_train, dtype=np.float32), eps=EPS))
    y_tr = torch.from_numpy(np.asarray(eps_train, dtype=np.float32))
    x_dv = torch.from_numpy(safe_l2_norm(np.asarray(e_dev, dtype=np.float32), eps=EPS))
    y_dv_np = np.asarray(eps_dev, dtype=np.float64)

    dim = x_tr.shape[1]
    mlp = nn.Sequential(
        nn.Linear(dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, dim),
    )
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=1e-2)
    batch_size = min(128, len(x_tr))

    mlp.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x_tr))
        for start in range(0, len(x_tr), batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred = mlp(x_tr[idx])
            loss = torch.mean((pred - y_tr[idx]) ** 2)
            loss.backward()
            opt.step()

    mlp.eval()
    with torch.inference_mode():
        y_hat = mlp(x_dv).numpy().astype(np.float64)

    ss_res = float(np.sum((y_dv_np - y_hat) ** 2))
    ss_tot = float(np.sum(y_dv_np**2))
    r2 = 1.0 - (ss_res / max(ss_tot, EPS))

    u_mat = np.asarray(u_r, dtype=np.float64)
    a_star = y_dv_np @ u_mat
    a_hat = y_hat @ u_mat
    sign_acc = float(np.mean(np.sign(a_hat) == np.sign(a_star)))
    return {"mlp_r2": r2, "mlp_sign_accuracy": sign_acc}


def run_feasibility_check(
    alignment_space: AlignmentSpace,
    e_train: np.ndarray,
    z_train: np.ndarray,
    dev_query_ids: Sequence[str],
    e_dev: np.ndarray,
    z_dev: np.ndarray,
    qrels: Mapping[str, Sequence[str]],
    dev_hard_negatives: Mapping[str, Sequence[str]],
    doc_id_to_idx: Mapping[str, int],
    corpus_embeddings: np.ndarray,
    index: FaissIndex,
    max_k: int | None = None,
    top_k: int = 100,
    seed: int = 42,
) -> FeasibilityReport:
    """Compute held-out dev oracle retrieval upper bounds and residual predictability diagnostics."""
    e_tr_u = safe_l2_norm(np.asarray(e_train, dtype=np.float32), eps=EPS)
    z_tr_u = safe_l2_norm(np.asarray(z_train, dtype=np.float32), eps=EPS)
    e_dv_u = safe_l2_norm(np.asarray(e_dev, dtype=np.float32), eps=EPS)
    z_dv_u = safe_l2_norm(np.asarray(z_dev, dtype=np.float32), eps=EPS)

    mean_cos_train = float(np.mean(np.sum(e_tr_u * z_tr_u, axis=-1)))
    mean_cos_dev = float(np.mean(np.sum(e_dv_u * z_dv_u, axis=-1)))

    v_l = alignment_space.v_l.astype(np.float32)[None, :]
    u_r = alignment_space.u_r.astype(np.float32)

    # Build all three dev diagnostic oracles
    linear_oracle = build_oracle_targets(
        split="dev",
        query_ids=dev_query_ids,
        e_src=e_dv_u,
        z_en=z_dv_u,
        qrels=qrels,
        hard_negatives=dev_hard_negatives,
        doc_id_to_idx=doc_id_to_idx,
        corpus_embeddings=corpus_embeddings,
        alignment_space=alignment_space,
        oracle_type="linear",
        max_k=max_k,
    )
    cosine_oracle = build_oracle_targets(
        split="dev",
        query_ids=dev_query_ids,
        e_src=e_dv_u,
        z_en=z_dv_u,
        qrels=qrels,
        hard_negatives=dev_hard_negatives,
        doc_id_to_idx=doc_id_to_idx,
        corpus_embeddings=corpus_embeddings,
        alignment_space=alignment_space,
        oracle_type="cosine_greedy",
        max_k=max_k,
    )
    align_oracle = build_oracle_targets(
        split="dev",
        query_ids=dev_query_ids,
        e_src=e_dv_u,
        z_en=z_dv_u,
        qrels=qrels,
        hard_negatives=dev_hard_negatives,
        doc_id_to_idx=doc_id_to_idx,
        corpus_embeddings=corpus_embeddings,
        alignment_space=alignment_space,
        oracle_type="alignment_only",
        max_k=max_k,
    )

    a_star = linear_oracle.a_star  # (N_dev, r)
    candidates: dict[str, np.ndarray] = {
        "1_frozen_source": e_dv_u,
        "2_mean_shift": safe_l2_norm(e_dv_u + v_l, eps=EPS),
        "3_english_reference": z_dv_u,
        "4_low_rank_oracle": safe_l2_norm(e_dv_u + v_l + a_star @ u_r.T, eps=EPS),
        "5_selective_linear_oracle": safe_l2_norm(
            e_dv_u + v_l + (linear_oracle.masks * a_star) @ u_r.T, eps=EPS
        ),
        "6_selective_cosine_greedy_oracle": safe_l2_norm(
            e_dv_u + v_l + (cosine_oracle.masks * a_star) @ u_r.T, eps=EPS
        ),
        "7_alignment_only_oracle": safe_l2_norm(
            e_dv_u + v_l + (align_oracle.masks * a_star) @ u_r.T, eps=EPS
        ),
    }

    oracle_metrics: dict[str, dict[str, float]] = {}
    for name, q_vecs in candidates.items():
        _, doc_lists = index.search_ids(q_vecs, top_k=top_k)
        res = evaluate_rankings(dev_query_ids, doc_lists, qrels, ndcg_k=10, mrr_k=10, recall_k=100)
        oracle_metrics[name] = res.metrics

    # Residual predictability on dev (train -> dev)
    eps_train = (z_tr_u - e_tr_u) - v_l
    eps_dev = (z_dv_u - e_dv_u) - v_l
    pred_ridge = _evaluate_ridge_predictability(e_tr_u, eps_train, e_dv_u, eps_dev, u_r)
    pred_mlp = _evaluate_mlp_predictability(e_tr_u, eps_train, e_dv_u, eps_dev, u_r, seed=seed)
    predictability = {**pred_ridge, **pred_mlp}

    active_stats = {
        "linear_mean_active_dirs": float(np.mean(linear_oracle.masks.sum(axis=1))),
        "cosine_greedy_mean_active_dirs": float(np.mean(cosine_oracle.masks.sum(axis=1))),
        "alignment_only_mean_active_dirs": float(np.mean(align_oracle.masks.sum(axis=1))),
        "linear_fraction_helpful_dirs": float(np.mean(linear_oracle.masks)),
        "mean_parallel_cosine_train": mean_cos_train,
        "mean_parallel_cosine_dev": mean_cos_dev,
    }

    return FeasibilityReport(
        lang=alignment_space.lang,
        backbone=alignment_space.backbone,
        rank=alignment_space.rank,
        energy_ratio=alignment_space.energy_ratio,
        residual_sum_norm=alignment_space.residual_sum_norm,
        oracle_metrics=oracle_metrics,
        predictability=predictability,
        active_direction_stats=active_stats,
    )


def format_feasibility_markdown(report: FeasibilityReport) -> str:
    """Format a FeasibilityReport into a publication-ready Markdown summary."""
    lines = [
        f"## Stage A/B Feasibility Report — `{report.lang}` (`{report.backbone}`, rank $r={report.rank}$)",
        "",
        f"- **Stage A Residual Energy Ratio**: `{report.energy_ratio:.4f}`",
        f"- **Centered Residual Sum Norm**: `{report.residual_sum_norm:.3e}`",
        f"- **Mean Parallel Cosine $\\cos(e_i, z_i)$**: train=`{report.active_direction_stats.get('mean_parallel_cosine_train', 0.0):.4f}`, dev=`{report.active_direction_stats.get('mean_parallel_cosine_dev', 0.0):.4f}`",
        f"- **Linear Oracle Active Directions**: `{report.active_direction_stats['linear_mean_active_dirs']:.2f} / {report.rank}` (`{100.0 * report.active_direction_stats['linear_fraction_helpful_dirs']:.1f}%` helpful; Cosine-Greedy: `{report.active_direction_stats['cosine_greedy_mean_active_dirs']:.2f} / {report.rank}`)",
        f"- **Predictability (Ridge)**: $R^2$ = `{report.predictability['ridge_r2']:.4f}`, Sign Acc = `{report.predictability['ridge_sign_accuracy']:.4f}`",
        f"- **Predictability (MLP)**: $R^2$ = `{report.predictability['mlp_r2']:.4f}`, Sign Acc = `{report.predictability['mlp_sign_accuracy']:.4f}`",
        "",
        "| Diagnostic System | nDCG@10 | MRR@10 | Recall@100 |",
        "|---|---:|---:|---:|",
    ]
    pretty = {
        "1_frozen_source": "1. Frozen Source Query ($e_i$)",
        "2_mean_shift": "2. Mean Shift ($\\text{norm}(e_i + v_L)$)",
        "3_english_reference": "3. English Reference Query ($z_i$)",
        "4_low_rank_oracle": "4. Low-Rank Oracle ($e_i + v_L + U_r a_i^*$)",
        "5_selective_linear_oracle": "5. Selective Linear Oracle",
        "6_selective_cosine_greedy_oracle": "6. Selective Cosine-Greedy Oracle",
        "7_alignment_only_oracle": "7. Alignment-Only Oracle (Matched Sparsity)",
    }
    for key, metrics in report.oracle_metrics.items():
        label = pretty.get(key, key)
        lines.append(
            f"| {label} | {metrics['ndcg@10']:.4f} | {metrics['mrr@10']:.4f} | {metrics['recall@100']:.4f} |"
        )
    return "\n".join(lines) + "\n"
