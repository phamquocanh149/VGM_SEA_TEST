"""Frozen-retriever hard negative mining with positive exclusion and min_rank offset."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from qsea.data.schemas import HardNegativeSet
from qsea.encoding.index import FaissIndex
from qsea.utils.io import DataLeakageError


def mine_hard_negatives(
    query_ids: Sequence[str],
    query_embeddings: np.ndarray,
    index: FaissIndex,
    qrels: Mapping[str, Sequence[str]],
    num_negatives: int = 16,
    mine_top_k: int = 100,
    min_rank: int = 5,
    split: str = "train",
    batch_size: int = 256,
) -> HardNegativeSet:
    """Mine hard negatives using the frozen retriever index.

    Rules enforced:
    1. Strictly filter out all known positives in `qrels[qid]` so P_i ∩ H_i = ∅.
    2. Skip the top `min_rank` retrieved documents (0-indexed rank < min_rank) to mitigate
       unlabeled false negatives; if fewer than `num_negatives` remain after `min_rank`,
       backfill from remaining non-positive retrieved candidates (ranks < min_rank,
       ordered farthest-from-top first) so H_i is guaranteed non-empty.
    """
    if len(query_ids) != query_embeddings.shape[0]:
        raise ValueError(
            f"len(query_ids)={len(query_ids)} != query_embeddings.shape[0]={query_embeddings.shape[0]}"
        )
    if num_negatives <= 0:
        raise ValueError("num_negatives must be positive.")
    if min_rank < 0:
        raise ValueError("min_rank must be non-negative.")

    search_k = min(index.ntotal, max(mine_top_k, min_rank + num_negatives + 16))
    _, doc_id_lists = index.search_ids(query_embeddings, top_k=search_k, batch_size=batch_size)

    query_to_negatives: dict[str, list[str]] = {}
    for qid, ranked_docs in zip(query_ids, doc_id_lists):
        pos_set = set(qrels.get(qid, ()))
        # Primary candidates: strictly at rank >= min_rank and not in positives
        primary: list[str] = []
        fallback: list[str] = []
        for rank, doc_id in enumerate(ranked_docs):
            if doc_id in pos_set:
                continue
            if rank >= min_rank:
                primary.append(doc_id)
                if len(primary) >= num_negatives:
                    break
            else:
                fallback.append(doc_id)

        if len(primary) < num_negatives:
            # Backfill from lower-ranked skipped candidates (closest to min_rank first)
            needed = num_negatives - len(primary)
            primary.extend(reversed(fallback[-needed:]))

        if not primary:
            raise DataLeakageError(
                f"Failed to mine any non-positive hard negatives for query '{qid}'."
            )
        query_to_negatives[str(qid)] = primary[:num_negatives]

    hn_set = HardNegativeSet(
        split=split,
        query_to_negatives=query_to_negatives,
        min_rank=min_rank,
        top_k=search_k,
    )
    hn_set.validate_disjoint_from_qrels(qrels)
    return hn_set
