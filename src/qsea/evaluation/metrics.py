"""Standard IR, XOR-Retrieve, safety (HarmRate/RecoveryRate), gate, mask, and latency metrics."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import torch
from scipy.stats import rankdata

from qsea.data.schemas import XORQuery
from qsea.data.xor_retrieve import answer_in_token_budget
from qsea.models.base import BaseQueryAligner
from qsea.models.qsea import QSEAModule
from qsea.utils.math_ops import EPS, batch_dot


def ndcg_at_k(ranked_docs: Sequence[str], positives: set[str], k: int = 10) -> float:
    """Compute binary-relevance nDCG@k for a single query."""
    if not positives or k <= 0:
        return 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_docs[:k], start=1):
        if doc_id in positives:
            dcg += 1.0 / math.log2(rank + 1.0)
    ideal_hits = min(len(positives), k)
    idcg = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def mrr_at_k(ranked_docs: Sequence[str], positives: set[str], k: int = 10) -> float:
    """Compute MRR@k for a single query."""
    if not positives or k <= 0:
        return 0.0
    for rank, doc_id in enumerate(ranked_docs[:k], start=1):
        if doc_id in positives:
            return 1.0 / float(rank)
    return 0.0


def recall_at_k(ranked_docs: Sequence[str], positives: set[str], k: int = 100) -> float:
    """Compute Recall@k for a single query."""
    if not positives or k <= 0:
        return 0.0
    hits = sum(1 for doc_id in ranked_docs[:k] if doc_id in positives)
    return float(hits) / float(len(positives))


@dataclass
class EvaluationResult:
    """Retrieval evaluation summary and per-query score maps for statistical testing."""

    metrics: dict[str, float]
    per_query: dict[str, dict[str, float]]
    num_valid_queries: int
    num_skipped_no_qrels: int
    diagnostics: dict[str, float | None] = field(default_factory=dict)


def evaluate_rankings(
    query_ids: Sequence[str],
    ranked_doc_lists: Sequence[Sequence[str]],
    qrels: Mapping[str, Sequence[str]],
    ndcg_k: int = 10,
    mrr_k: int = 10,
    recall_k: int = 100,
) -> EvaluationResult:
    """Evaluate ranked document lists against qrels, skipping queries without valid qrels."""
    if len(query_ids) != len(ranked_doc_lists):
        raise ValueError("query_ids and ranked_doc_lists must have the same length.")

    ndcg_key = f"ndcg@{ndcg_k}"
    mrr_key = f"mrr@{mrr_k}"
    recall_key = f"recall@{recall_k}"

    per_query: dict[str, dict[str, float]] = {ndcg_key: {}, mrr_key: {}, recall_key: {}}
    skipped = 0

    for qid, ranked_docs in zip(query_ids, ranked_doc_lists):
        pos_list = qrels.get(str(qid), ())
        pos_set = set(pos_list)
        if not pos_set:
            skipped += 1
            continue
        per_query[ndcg_key][str(qid)] = ndcg_at_k(ranked_docs, pos_set, k=ndcg_k)
        per_query[mrr_key][str(qid)] = mrr_at_k(ranked_docs, pos_set, k=mrr_k)
        per_query[recall_key][str(qid)] = recall_at_k(ranked_docs, pos_set, k=recall_k)

    valid = len(per_query[ndcg_key])
    metrics = {
        key: (float(np.mean(list(scores.values()))) if valid > 0 else 0.0)
        for key, scores in per_query.items()
    }
    return EvaluationResult(
        metrics=metrics,
        per_query=per_query,
        num_valid_queries=valid,
        num_skipped_no_qrels=skipped,
    )


def evaluate_xor_retrieve(
    queries: Sequence[XORQuery],
    ranked_passages_by_qid: Mapping[str, Sequence[str]],
    token_budgets: Sequence[int] = (2000, 5000),
) -> EvaluationResult:
    """Evaluate XOR-Retrieve native token-budget recall metrics (R@2kt, R@5kt)."""
    per_query: dict[str, dict[str, float]] = {}
    for budget in token_budgets:
        key = f"r@{budget // 1000}kt" if budget % 1000 == 0 else f"r@{budget}t"
        per_query[key] = {}

    skipped = 0
    for q in queries:
        if not q.answers:
            skipped += 1
            continue
        passages = ranked_passages_by_qid.get(q.query_id, ())
        for budget in token_budgets:
            key = f"r@{budget // 1000}kt" if budget % 1000 == 0 else f"r@{budget}t"
            hit = 1.0 if answer_in_token_budget(passages, q.answers, token_budget=budget) else 0.0
            per_query[key][q.query_id] = hit

    valid = len(queries) - skipped
    metrics = {
        key: (float(np.mean(list(scores.values()))) if valid > 0 else 0.0)
        for key, scores in per_query.items()
    }
    return EvaluationResult(
        metrics=metrics,
        per_query=per_query,
        num_valid_queries=valid,
        num_skipped_no_qrels=skipped,
    )


def harm_rate(
    model_scores: Mapping[str, float] | Sequence[float] | np.ndarray,
    base_scores: Mapping[str, float] | Sequence[float] | np.ndarray,
    delta: float = 0.0,
) -> float:
    """HarmRate = (1/N) sum_i 1[S_i^model < S_i^base - delta]."""
    m_arr, b_arr = _align_score_pairs(model_scores, base_scores)
    if len(m_arr) == 0:
        return 0.0
    return float(np.mean(m_arr < (b_arr - delta)))


def recovery_rate(
    model_scores: Mapping[str, float] | Sequence[float] | np.ndarray,
    base_scores: Mapping[str, float] | Sequence[float] | np.ndarray,
    delta: float = 0.0,
) -> float:
    """RecoveryRate = (1/N) sum_i 1[S_i^model > S_i^base + delta]."""
    m_arr, b_arr = _align_score_pairs(model_scores, base_scores)
    if len(m_arr) == 0:
        return 0.0
    return float(np.mean(m_arr > (b_arr + delta)))


def _align_score_pairs(
    model_scores: Mapping[str, float] | Sequence[float] | np.ndarray,
    base_scores: Mapping[str, float] | Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(model_scores, Mapping) and isinstance(base_scores, Mapping):
        common = sorted(set(model_scores.keys()).intersection(base_scores.keys()))
        m_arr = np.array([model_scores[k] for k in common], dtype=np.float64)
        b_arr = np.array([base_scores[k] for k in common], dtype=np.float64)
        return m_arr, b_arr
    m_arr = np.asarray(model_scores, dtype=np.float64)
    b_arr = np.asarray(base_scores, dtype=np.float64)
    if m_arr.shape != b_arr.shape:
        raise ValueError(f"Score arrays must match in shape: {m_arr.shape} vs {b_arr.shape}")
    return m_arr, b_arr


def summarize_distribution(values: np.ndarray, prefix: str) -> dict[str, float]:
    """Compute mean, std, p10, p50, p90 for a 1D array of scalar diagnostics."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_p10": 0.0,
            f"{prefix}_p50": 0.0,
            f"{prefix}_p90": 0.0,
        }
    return {
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_std": float(np.std(arr)),
        f"{prefix}_p10": float(np.percentile(arr, 10)),
        f"{prefix}_p50": float(np.percentile(arr, 50)),
        f"{prefix}_p90": float(np.percentile(arr, 90)),
    }


def safe_pearson_corr(x: np.ndarray, y: np.ndarray, eps: float = EPS) -> float:
    """Compute Pearson correlation safely, returning 0.0 on constant or degenerate vectors."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size != ya.size or xa.size < 2:
        return 0.0
    xc = xa - np.mean(xa)
    yc = ya - np.mean(ya)
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if denom <= eps or not np.isfinite(denom):
        return 0.0
    corr = float(np.dot(xc, yc) / denom)
    if not np.isfinite(corr):
        return 0.0
    return float(np.clip(corr, -1.0, 1.0))


def compute_residual_share(
    v_l: np.ndarray,
    u_r: np.ndarray,
    a: np.ndarray,
    m: np.ndarray,
    gamma_g: np.ndarray,
    gamma_r: np.ndarray,
    eps: float = EPS,
) -> np.ndarray:
    """Compute per-query residual share:
        rho_i = ||gamma_{r,i} U_r (m_i * a_i)||_2
                / (||gamma_{g,i} v_L||_2 + ||gamma_{r,i} U_r (m_i * a_i)||_2 + 1e-12).
    """
    v_l_arr = np.asarray(v_l, dtype=np.float64).reshape(1, -1)
    u_r_arr = np.asarray(u_r, dtype=np.float64)
    a_arr = np.asarray(a, dtype=np.float64)
    m_arr = np.asarray(m, dtype=np.float64)
    gg = np.asarray(gamma_g, dtype=np.float64).reshape(-1, 1)
    gr = np.asarray(gamma_r, dtype=np.float64).reshape(-1, 1)

    global_term = gg * v_l_arr  # (N, D)
    residual_term = gr * ((m_arr * a_arr) @ u_r_arr.T)  # (N, D)

    norm_g = np.linalg.norm(global_term, ord=2, axis=-1)
    norm_r = np.linalg.norm(residual_term, ord=2, axis=-1)
    return norm_r / (norm_g + norm_r + eps)


def compute_mask_quality(
    m_probs: np.ndarray,
    m_star: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, float | None]:
    """Compute mask sparsity & (when m_star is provided) AUROC and F1 diagnostics."""
    probs = np.asarray(m_probs, dtype=np.float64)
    if probs.ndim == 1:
        probs = probs[None, :]

    mean_active_dirs = float(np.mean(np.sum(probs > threshold, axis=-1))) if probs.size > 0 else 0.0
    mask_median = float(np.median(probs)) if probs.size > 0 else 0.0

    if m_star is None:
        return {
            "mask_auroc": None,
            "mask_f1": None,
            "mean_active_dirs": mean_active_dirs,
            "mask_median": mask_median,
        }

    targets = (np.asarray(m_star, dtype=np.float64).reshape(-1) > 0.5).astype(np.int64)
    scores = probs.reshape(-1)
    if targets.size != scores.size or targets.size == 0:
        return {
            "mask_auroc": 0.5,
            "mask_f1": 0.0,
            "mean_active_dirs": mean_active_dirs,
            "mask_median": mask_median,
        }

    # Exact rank-based AUROC (handles ties via average ranks, safe on single-class edge cases)
    n_pos = int(np.sum(targets == 1))
    n_neg = int(targets.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        auroc = 0.5
    else:
        ranks = rankdata(scores, method="average")
        sum_pos_ranks = float(np.sum(ranks[targets == 1]))
        auroc = float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    preds = (scores >= threshold).astype(np.int64)
    tp = int(np.sum((preds == 1) & (targets == 1)))
    fp = int(np.sum((preds == 1) & (targets == 0)))
    fn = int(np.sum((preds == 0) & (targets == 1)))
    denom = 2 * tp + fp + fn
    f1 = 1.0 if denom == 0 else float((2.0 * tp) / denom)

    return {
        "mask_auroc": auroc,
        "mask_f1": f1,
        "mean_active_dirs": mean_active_dirs,
        "mask_median": mask_median,
    }


@torch.inference_mode()
def extract_post_threshold_gate_arrays(
    model: QSEAModule,
    e_orig: np.ndarray,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract post-threshold (gamma_g, gamma_r, residual_share rho, mask m) in eval mode."""
    model.eval()
    target_device = torch.device(device)
    e_tensor = torch.from_numpy(np.asarray(e_orig, dtype=np.float32)).to(target_device)
    out = model.forward(e_tensor)

    a_np = out.a.detach().cpu().numpy()
    m_np = out.m.detach().cpu().numpy()
    gg_np = out.gamma_g.detach().cpu().numpy().reshape(-1)
    gr_np = out.gamma_r.detach().cpu().numpy().reshape(-1)
    v_l_np = model.v_l.detach().cpu().numpy()
    u_r_np = model.u_r.detach().cpu().numpy()
    rho_np = compute_residual_share(v_l_np, u_r_np, a_np, m_np, gg_np, gr_np, eps=EPS)
    return gg_np, gr_np, rho_np, m_np


def summarize_pooled_gate_arrays(
    gamma_g_arrays: Sequence[np.ndarray],
    gamma_r_arrays: Sequence[np.ndarray],
    rho_arrays: Sequence[np.ndarray] | None = None,
    mask_arrays: Sequence[np.ndarray] | None = None,
    m_star_arrays: Sequence[np.ndarray] | None = None,
    mask_threshold: float = 0.5,
) -> dict[str, float | None]:
    """Compute quantiles, correlation, residual share, and tail fraction on exact pooled arrays.

    Ensures quantile summaries (p10/p50/p90) and frac_gamma_r_below_0.1 are always computed
    on the exact same post-threshold gate array (never averaged across per-run quantiles).
    """
    gg = (
        np.concatenate([np.asarray(x, dtype=np.float64).reshape(-1) for x in gamma_g_arrays])
        if gamma_g_arrays
        else np.array([], dtype=np.float64)
    )
    gr = (
        np.concatenate([np.asarray(x, dtype=np.float64).reshape(-1) for x in gamma_r_arrays])
        if gamma_r_arrays
        else np.array([], dtype=np.float64)
    )

    diag: dict[str, float | None] = {}
    diag.update(summarize_distribution(gg, prefix="gamma_g"))
    diag.update(summarize_distribution(gr, prefix="gamma_r"))
    diag["corr_gamma_g_gamma_r"] = safe_pearson_corr(gg, gr, eps=EPS)
    diag["frac_gamma_r_below_0.1"] = float(np.mean(gr < 0.1)) if gr.size > 0 else 0.0
    diag["mean_gate"] = float(np.mean(0.5 * (gg + gr))) if gg.size > 0 else 0.0

    if rho_arrays:
        rho = np.concatenate([np.asarray(x, dtype=np.float64).reshape(-1) for x in rho_arrays])
        diag["mean_residual_share"] = float(np.mean(rho)) if rho.size > 0 else 0.0
    else:
        diag["mean_residual_share"] = None

    if mask_arrays:
        m_all = np.concatenate([np.asarray(x, dtype=np.float64) for x in mask_arrays], axis=0)
        m_star_all = (
            np.concatenate([np.asarray(x, dtype=np.float64) for x in m_star_arrays], axis=0)
            if m_star_arrays
            else None
        )
        mask_stats = compute_mask_quality(m_all, m_star=m_star_all, threshold=mask_threshold)
        diag.update(mask_stats)
        diag["active_direction_count"] = mask_stats["mean_active_dirs"]

    return diag


@torch.inference_mode()
def compute_qsea_gate_and_mask_diagnostics(
    model: QSEAModule,
    e_orig: np.ndarray,
    m_star: np.ndarray | None = None,
    mask_threshold: float = 0.5,
    device: str | torch.device = "cpu",
) -> dict[str, float | None]:
    """Compute comprehensive gate distribution, decoupling, residual collapse, and mask metrics."""
    gg_np, gr_np, rho_np, m_np = extract_post_threshold_gate_arrays(
        model=model, e_orig=e_orig, device=device
    )
    return summarize_pooled_gate_arrays(
        gamma_g_arrays=[gg_np],
        gamma_r_arrays=[gr_np],
        rho_arrays=[rho_np],
        mask_arrays=[m_np],
        m_star_arrays=[m_star] if m_star is not None else None,
        mask_threshold=mask_threshold,
    )


@torch.inference_mode()
def measure_inference_latency(
    model: BaseQueryAligner,
    e_sample: np.ndarray,
    num_queries: int = 100,
    warmup: int = 10,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Measure per-query inference latency p50 and p95 in milliseconds."""
    model.eval()
    target_device = torch.device(device)
    arr = np.asarray(e_sample, dtype=np.float32)
    n = min(len(arr), num_queries)
    if n == 0:
        return {"latency_p50_ms": 0.0, "latency_p95_ms": 0.0}

    sample_tensor = torch.from_numpy(arr[:n]).to(target_device)
    for idx in range(min(warmup, n)):
        _ = model.transform(sample_tensor[idx : idx + 1])

    latencies_ms: list[float] = []
    for idx in range(n):
        q = sample_tensor[idx : idx + 1]
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        t0 = time.perf_counter()
        _ = model.transform(q)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "latency_p50_ms": float(np.percentile(lat_arr, 50)),
        "latency_p95_ms": float(np.percentile(lat_arr, 95)),
    }


@torch.inference_mode()
def compute_alignment_diagnostics(
    model: BaseQueryAligner | None,
    e_orig: np.ndarray,
    e_aligned: np.ndarray,
    model_primary_scores: Mapping[str, float],
    base_primary_scores: Mapping[str, float],
    en_primary_score: float | None = None,
    z_en: np.ndarray | None = None,
    m_star: np.ndarray | None = None,
    harm_delta: float = 0.0,
    mask_threshold: float = 0.5,
    device: str | torch.device = "cpu",
) -> dict[str, float | None]:
    """Compute safety, geometric, sparsity, gate, latency, and memory footprint diagnostics."""
    e0 = np.asarray(e_orig, dtype=np.float32)
    e1 = np.asarray(e_aligned, dtype=np.float32)
    shift_norms = np.linalg.norm(e1 - e0, axis=-1)

    model_mean = float(np.mean(list(model_primary_scores.values()))) if model_primary_scores else 0.0
    diagnostics: dict[str, float | None] = {
        "harm_rate": harm_rate(model_primary_scores, base_primary_scores, delta=harm_delta),
        "recovery_rate": recovery_rate(model_primary_scores, base_primary_scores, delta=harm_delta),
        "en_l_score_gap": (float(en_primary_score - model_mean) if en_primary_score is not None else None),
        "mean_parallel_cosine": (
            float(np.mean(batch_dot(e1, np.asarray(z_en, dtype=np.float32))))
            if z_en is not None
            else None
        ),
        "mean_shift_norm": float(np.mean(shift_norms)),
        "active_direction_count": None,
        "mean_gate": None,
        "trainable_params": None,
        "memory_footprint_kb": None,
        "latency_p50_ms": None,
        "latency_p95_ms": None,
    }

    if model is not None:
        model.eval()
        diagnostics["trainable_params"] = float(model.count_trainable_parameters())
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        buf_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
        diagnostics["memory_footprint_kb"] = float((param_bytes + buf_bytes) / 1024.0)

        lat = measure_inference_latency(model, e0, num_queries=min(100, len(e0)), device=device)
        diagnostics.update(lat)

        if isinstance(model, QSEAModule):
            qsea_diag = compute_qsea_gate_and_mask_diagnostics(
                model=model,
                e_orig=e0,
                m_star=m_star,
                mask_threshold=mask_threshold,
                device=device,
            )
            diagnostics.update(qsea_diag)

    return diagnostics
