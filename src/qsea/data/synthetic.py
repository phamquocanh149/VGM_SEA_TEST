"""Synthetic CLIR benchmark generator for fast, mathematically realistic smoke tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsea.data.schemas import SplitBundle
from qsea.utils.math_ops import safe_l2_norm


@dataclass
class SyntheticCLIRDataset:
    """Complete synthetic cross-lingual retrieval benchmark with ground-truth geometry."""

    lang: str
    dim: int
    split_bundle: SplitBundle
    corpus_ids: list[str]
    corpus_embeddings: np.ndarray  # (N_corpus, D) unit vectors float32
    src_query_embeddings: dict[str, np.ndarray]  # split -> (N_split, D)
    en_query_embeddings: dict[str, np.ndarray]  # split -> (N_split, D)
    true_mean_shift: np.ndarray  # (D,)
    true_basis: np.ndarray  # (D, true_rank)


def generate_synthetic_clir_dataset(
    lang: str = "syn_vi",
    dim: int = 64,
    n_train: int = 500,
    n_dev: int = 100,
    n_test: int = 100,
    n_corpus: int = 1000,
    true_rank: int = 12,
    helpful_fraction: float = 0.6,
    positives_per_query: int = 2,
    seed: int = 42,
) -> SyntheticCLIRDataset:
    """Generate a realistic synthetic CLIR benchmark with non-saturated retrieval headroom.

    Geometry:
    - Orthonormal decomposition: [u_mean, U_help (n_help), U_harm (n_harm), U_sem (rest)].
    - English passages share topic clusters in U_sem so many corpus passages are competitive
      lexical/topical distractors; distinguishing positives from hard negatives depends strongly
      on the mean English manifold direction u_mean and the fine-grained helpful/harmful subspaces.
    - Source queries e_i are shifted away from English passages by (-v_L - U_help * a_help), where
      a_help is predictable from e_i's semantic features.
    - Parallel English queries z_i recover (+v_L + U_help * a_help) but also inject query-dependent
      harmful translation drift (+U_harm * a_harm) that hurts retrieval relative to selective
      alignment, creating clear separation across Frozen < MeanShift < LowRank < Selective/Q-SEA.
    """
    if true_rank >= dim:
        raise ValueError(f"true_rank ({true_rank}) must be < dim ({dim})")
    rng = np.random.default_rng(seed)

    n_total = n_train + n_dev + n_test
    n_help = max(1, min(true_rank - 1, int(round(true_rank * helpful_fraction))))
    n_harm = true_rank - n_help
    d_sem = dim - 1 - true_rank

    q_mat, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    u_mean = q_mat[:, 0]
    u_help = q_mat[:, 1 : 1 + n_help]
    u_harm = q_mat[:, 1 + n_help : 1 + true_rank]
    u_sem = q_mat[:, 1 + true_rank :]
    true_basis = np.concatenate([u_help, u_harm], axis=1)
    true_mean_shift = 0.55 * u_mean

    # Shared low-to-medium topic granularity creates many topical confusers per query
    n_topics = max(12, min(25, n_corpus // 35))
    topic_centers_sem = safe_l2_norm(rng.standard_normal((n_topics, d_sem)))

    # Predictable mappings from semantic query/topic features to helpful & harmful shift regimes
    w_help_map = rng.standard_normal((d_sem, n_help)) * (1.8 / np.sqrt(d_sem))
    w_harm_map = rng.standard_normal((d_sem, n_harm)) * (1.8 / np.sqrt(d_sem))

    # Build English corpus: passages lie in positive u_mean half-space with rich U_help/U_harm variation
    corpus_ids = [f"doc_{idx:06d}" for idx in range(n_corpus)]
    corpus_raw = np.zeros((n_corpus, dim), dtype=np.float64)
    doc_topics = rng.integers(0, n_topics, size=n_corpus)

    for idx in range(n_corpus):
        t = int(doc_topics[idx])
        sem_vec = 0.65 * topic_centers_sem[t] + 0.25 * rng.standard_normal(d_sem)
        help_vec = 0.45 * rng.standard_normal(n_help)
        harm_vec = 0.45 * rng.standard_normal(n_harm)
        mean_coeff = 0.45 + 0.12 * rng.standard_normal()
        corpus_raw[idx] = (
            mean_coeff * u_mean
            + u_help @ help_vec
            + u_harm @ harm_vec
            + u_sem @ sem_vec
        )
    corpus_embeddings = safe_l2_norm(corpus_raw).astype(np.float32)

    topic_to_docs: dict[int, list[int]] = {t: [] for t in range(n_topics)}
    for idx, t in enumerate(doc_topics):
        topic_to_docs[int(t)].append(idx)

    query_ids = [f"{lang}_q_{idx:06d}" for idx in range(n_total)]
    e_all = np.zeros((n_total, dim), dtype=np.float32)
    z_all = np.zeros((n_total, dim), dtype=np.float32)
    qrels: dict[str, list[str]] = {}
    queries_src: dict[str, str] = {}
    queries_en: dict[str, str] = {}

    for i in range(n_total):
        t = int(rng.integers(0, n_topics))
        while len(topic_to_docs[t]) < positives_per_query:
            t = int(rng.integers(0, n_topics))

        # Construct a query semantic vector within topic t and pick its most aligned docs
        # in the CLEAN (helpful + semantic + mean) space as ground-truth positives,
        # while keeping corpus distractors competitive!
        sem_q = 0.65 * topic_centers_sem[t] + 0.22 * rng.standard_normal(d_sem)
        sem_q = sem_q / max(float(np.linalg.norm(sem_q)), 1e-12)

        # Helpful coordinates are strongly predictable from sem_q
        ideal_help = np.tanh(sem_q @ w_help_map) * 0.95 + 0.15 * rng.standard_normal(n_help)
        # Harmful coordinates: true docs have +ideal_harm, but EN translation drifts in OPPOSITE direction
        ideal_harm = np.tanh(sem_q @ w_harm_map) * 0.90 + 0.15 * rng.standard_normal(n_harm)

        ideal_en_target = safe_l2_norm(
            0.50 * u_mean + u_sem @ (0.75 * sem_q) + u_help @ ideal_help + u_harm @ (0.55 * ideal_harm)
        )

        # Select ground-truth positives from topic t that best match the clean target
        cand_docs = np.array(topic_to_docs[t], dtype=np.int64)
        cand_sims = corpus_embeddings[cand_docs] @ ideal_en_target
        top_local = np.argsort(-cand_sims)[:positives_per_query]
        chosen_pos = cand_docs[top_local]

        # 15% of queries are already well-aligned (small shift regime to exercise gating)
        well_aligned = rng.random() < 0.15
        shift_scale = 0.10 if well_aligned else 1.0

        # Source query e_i lacks v_L and misses helpful coordinates (shifted away in u_help)
        helpful_shift = shift_scale * (0.95 * ideal_help)
        # Parallel EN query z_i recovers v_L + helpful_shift, BUT injects harmful drift along u_harm
        harmful_drift = shift_scale * (-1.10 * ideal_harm + 0.15 * rng.standard_normal(n_harm))

        src_raw = (
            (0.50 - 0.55 * shift_scale) * u_mean
            + u_sem @ (0.75 * sem_q + 0.08 * rng.standard_normal(d_sem))
            + u_help @ (ideal_help - helpful_shift)
            + u_harm @ (0.55 * ideal_harm)
            + 0.08 * rng.standard_normal(dim)
        )
        en_raw = (
            src_raw
            + shift_scale * true_mean_shift
            + u_help @ helpful_shift
            + u_harm @ harmful_drift
            + 0.03 * rng.standard_normal(dim)
        )

        e_all[i] = safe_l2_norm(src_raw).astype(np.float32)
        z_all[i] = safe_l2_norm(en_raw).astype(np.float32)

        qid = query_ids[i]
        qrels[qid] = [corpus_ids[int(d)] for d in chosen_pos]
        queries_src[qid] = f"[{lang}] synthetic query {i} topic {t}"
        queries_en[qid] = f"[en] synthetic query {i} topic {t}"

    perm = rng.permutation(n_total)
    train_idx = perm[:n_train]
    dev_idx = perm[n_train : n_train + n_dev]
    test_idx = perm[n_train + n_dev :]

    train_ids = [query_ids[int(i)] for i in train_idx]
    dev_ids = [query_ids[int(i)] for i in dev_idx]
    test_ids = [query_ids[int(i)] for i in test_idx]

    bundle = SplitBundle(
        lang=lang,
        backbone="synthetic-encoder",
        train_ids=train_ids,
        dev_ids=dev_ids,
        test_ids=test_ids,
        qrels=qrels,
        queries_src=queries_src,
        queries_en=queries_en,
        metadata={
            "synthetic": True,
            "dim": dim,
            "true_rank": true_rank,
            "helpful_fraction": helpful_fraction,
            "seed": seed,
        },
    )

    return SyntheticCLIRDataset(
        lang=lang,
        dim=dim,
        split_bundle=bundle,
        corpus_ids=corpus_ids,
        corpus_embeddings=corpus_embeddings,
        src_query_embeddings={
            "train": e_all[train_idx],
            "dev": e_all[dev_idx],
            "test": e_all[test_idx],
        },
        en_query_embeddings={
            "train": z_all[train_idx],
            "dev": z_all[dev_idx],
            "test": z_all[test_idx],
        },
        true_mean_shift=true_mean_shift.astype(np.float32),
        true_basis=true_basis.astype(np.float32),
    )
