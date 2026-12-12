"""Stage B: Offline Relevance Oracle for train supervision and dev feasibility diagnostics."""

from __future__ import annotations

from typing import Literal, Mapping, Sequence

import numpy as np

from qsea.data.schemas import OracleTargets
from qsea.stage_a.alignment_space import AlignmentSpace
from qsea.utils.io import DataLeakageError
from qsea.utils.math_ops import EPS, safe_l2_norm

OracleType = Literal["linear", "cosine_greedy", "alignment_only"]


def compute_centroids_and_margin_direction(
    pos_embeddings: np.ndarray,
    neg_embeddings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unnormalized positive/negative centroids and margin direction b_i = p_i - n_i.

    Inputs must be unit vectors (we safely normalize each document vector first,
    then average WITHOUT re-normalizing the resulting centroids p_i and n_i).
    """
    pos = np.asarray(pos_embeddings, dtype=np.float64)
    neg = np.asarray(neg_embeddings, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[0] == 0:
        raise ValueError("Positive set P_i must be non-empty with shape (|P_i|, D).")
    if neg.ndim != 2 or neg.shape[0] == 0:
        raise ValueError("Hard negative set H_i must be non-empty with shape (|H_i|, D).")

    pos_unit = safe_l2_norm(pos, eps=EPS)
    neg_unit = safe_l2_norm(neg, eps=EPS)

    # IMPORTANT: Average of unit vectors; DO NOT re-normalize p_i or n_i.
    p_i = np.mean(pos_unit, axis=0)
    n_i = np.mean(neg_unit, axis=0)
    b_i = p_i - n_i
    return p_i.astype(np.float32), n_i.astype(np.float32), b_i.astype(np.float32)


def compute_linear_margin_oracle(
    a_star: np.ndarray,
    u_dot_b: np.ndarray,
    max_k: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute linear margin gains G_{it} = a_{it}^* (u_t^T b_i) and binary mask m_{it}^*.

    Supports either 1D inputs (r,) for a single query or 2D inputs (N, r) for a batch.
    If `max_k` is provided, keeps at most the top-`max_k` strictly positive gains per query.
    """
    a_arr = np.asarray(a_star, dtype=np.float64)
    ub_arr = np.asarray(u_dot_b, dtype=np.float64)
    if a_arr.shape != ub_arr.shape:
        raise ValueError(f"Shape mismatch: a_star={a_arr.shape} vs u_dot_b={ub_arr.shape}")

    is_1d = a_arr.ndim == 1
    if is_1d:
        a_arr = a_arr[None, :]
        ub_arr = ub_arr[None, :]

    gains = a_arr * ub_arr
    masks = (gains > 0.0).astype(np.float32)

    if max_k is not None:
        if max_k < 0:
            raise ValueError(f"max_k must be >= 0, got {max_k}")
        n_queries, rank = gains.shape
        capped = np.zeros_like(masks)
        if max_k > 0:
            for i in range(n_queries):
                pos_idx = np.where(gains[i] > 0.0)[0]
                if len(pos_idx) <= max_k:
                    capped[i, pos_idx] = 1.0
                else:
                    order = np.argsort(-gains[i, pos_idx])[:max_k]
                    capped[i, pos_idx[order]] = 1.0
        masks = capped

    if is_1d:
        return gains[0].astype(np.float32), masks[0].astype(np.float32)
    return gains.astype(np.float32), masks.astype(np.float32)


def compute_cosine_greedy_oracle(
    e_i: np.ndarray,
    v_l: np.ndarray,
    u_r: np.ndarray,
    a_star_i: np.ndarray,
    b_i: np.ndarray,
    max_k: int | None = None,
    eps: float = EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Cosine-aware greedy oracle for a single query i.

    Exact cosine gain:
        G^cos(w, c) = ((w + c)^T b_i) / max(||w + c||_2, eps) - (w^T b_i) / max(||w||_2, eps).
    Starts from w = e_i + v_L, iteratively adds t^* = argmax_{t in S} G^cos(w, a_{it}^* u_t)
    until max G^cos <= 0 or max_k selected directions are reached.
    """
    rank = int(u_r.shape[1])
    w = np.asarray(e_i, dtype=np.float64) + np.asarray(v_l, dtype=np.float64)
    u_mat = np.asarray(u_r, dtype=np.float64)
    a_vec = np.asarray(a_star_i, dtype=np.float64)
    b_vec = np.asarray(b_i, dtype=np.float64)

    # Components c_t = a_{it}^* u_t -> shape (r, D)
    components = a_vec[:, None] * u_mat.T

    # Record initial single-step cosine gains as baseline diagnostic values
    def _score(vec: np.ndarray) -> float:
        denom = max(float(np.linalg.norm(vec, ord=2)), eps)
        return float(np.dot(vec, b_vec) / denom)

    base_score = _score(w)
    init_gains = np.array([_score(w + components[t]) - base_score for t in range(rank)], dtype=np.float64)
    recorded_gains = init_gains.copy()
    mask = np.zeros(rank, dtype=np.float32)

    unselected = list(range(rank))
    limit = rank if max_k is None else min(rank, max(0, int(max_k)))

    selected_count = 0
    while unselected and selected_count < limit:
        curr_score = _score(w)
        best_t = -1
        best_gain = -np.inf
        for t in unselected:
            cand_w = w + components[t]
            gain = _score(cand_w) - curr_score
            if gain > best_gain:
                best_gain = gain
                best_t = t
        if best_gain <= 0.0 or best_t < 0:
            break
        w = w + components[best_t]
        mask[best_t] = 1.0
        recorded_gains[best_t] = best_gain
        unselected.remove(best_t)
        selected_count += 1

    return recorded_gains.astype(np.float32), mask


def compute_alignment_only_oracle(
    a_star: np.ndarray,
    active_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Alignment-only oracle: rank directions by (a_{it}^*)^2 descending and keep top-k_i.

    `active_counts[i]` matches the active direction count of the relevance oracle for query i.
    """
    a_arr = np.asarray(a_star, dtype=np.float64)
    sq_scores = a_arr**2
    n_queries, rank = sq_scores.shape
    masks = np.zeros((n_queries, rank), dtype=np.float32)

    for i in range(n_queries):
        k = int(active_counts[i])
        if k <= 0:
            continue
        k = min(k, rank)
        top_idx = np.argsort(-sq_scores[i])[:k]
        masks[i, top_idx] = 1.0

    return sq_scores.astype(np.float32), masks


def build_oracle_targets(
    split: str,
    query_ids: Sequence[str],
    e_src: np.ndarray,
    z_en: np.ndarray,
    qrels: Mapping[str, Sequence[str]],
    hard_negatives: Mapping[str, Sequence[str]],
    doc_id_to_idx: Mapping[str, int],
    corpus_embeddings: np.ndarray,
    alignment_space: AlignmentSpace,
    oracle_type: OracleType = "linear",
    max_k: int | None = None,
) -> OracleTargets:
    """Build Stage B offline oracle targets for `train` supervision or `dev` feasibility diagnostics."""
    if split == "test":
        raise DataLeakageError(
            "Stage B oracle targets MUST NOT be computed on the 'test' split (only train or dev diagnostics)."
        )

    n_queries = len(query_ids)
    dim = alignment_space.dim
    rank = alignment_space.rank

    e_unit = safe_l2_norm(np.asarray(e_src, dtype=np.float64), eps=EPS)
    z_unit = safe_l2_norm(np.asarray(z_en, dtype=np.float64), eps=EPS)
    a_star = alignment_space.project_residuals(e_unit, z_unit)  # (N, r)

    p_centroids = np.zeros((n_queries, dim), dtype=np.float32)
    n_centroids = np.zeros((n_queries, dim), dtype=np.float32)
    b_vectors = np.zeros((n_queries, dim), dtype=np.float32)

    for i, qid in enumerate(query_ids):
        pos_ids = list(qrels.get(qid, ()))
        neg_ids = list(hard_negatives.get(qid, ()))
        if not pos_ids:
            raise ValueError(f"Query '{qid}' has empty positive set P_i.")
        if not neg_ids:
            raise ValueError(f"Query '{qid}' has empty hard negative set H_i.")
        overlap = set(pos_ids).intersection(neg_ids)
        if overlap:
            raise DataLeakageError(
                f"Positive/hard-negative overlap for query '{qid}': {sorted(overlap)[:5]}"
            )

        pos_idx = [doc_id_to_idx[d] for d in pos_ids]
        neg_idx = [doc_id_to_idx[d] for d in neg_ids]
        p_i, n_i, b_i = compute_centroids_and_margin_direction(
            corpus_embeddings[pos_idx],
            corpus_embeddings[neg_idx],
        )
        p_centroids[i] = p_i
        n_centroids[i] = n_i
        b_vectors[i] = b_i

    u_r = alignment_space.u_r.astype(np.float64)
    u_dot_b = b_vectors.astype(np.float64) @ u_r  # (N, r)

    if oracle_type == "linear":
        gains, masks = compute_linear_margin_oracle(a_star, u_dot_b, max_k=max_k)
    elif oracle_type == "cosine_greedy":
        gains = np.zeros((n_queries, rank), dtype=np.float32)
        masks = np.zeros((n_queries, rank), dtype=np.float32)
        for i in range(n_queries):
            g_i, m_i = compute_cosine_greedy_oracle(
                e_i=e_unit[i],
                v_l=alignment_space.v_l,
                u_r=alignment_space.u_r,
                a_star_i=a_star[i],
                b_i=b_vectors[i],
                max_k=max_k,
            )
            gains[i] = g_i
            masks[i] = m_i
    elif oracle_type == "alignment_only":
        # Match the per-query active direction count of the linear relevance oracle
        _, rel_masks = compute_linear_margin_oracle(a_star, u_dot_b, max_k=max_k)
        active_counts = rel_masks.sum(axis=1).astype(np.int64)
        gains, masks = compute_alignment_only_oracle(a_star, active_counts)
    else:
        raise ValueError(f"Unsupported oracle_type '{oracle_type}'.")

    return OracleTargets(
        split=split,
        oracle_type=oracle_type,
        query_ids=[str(q) for q in query_ids],
        p_centroids=p_centroids,
        n_centroids=n_centroids,
        b_vectors=b_vectors,
        a_star=a_star.astype(np.float32),
        gains=gains.astype(np.float32),
        masks=masks.astype(np.float32),
        max_k=max_k,
    )
