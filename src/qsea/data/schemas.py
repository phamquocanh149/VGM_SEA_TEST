"""Typed dataclasses and anti-leakage validators for Q-SEA data pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from qsea.utils.io import DataLeakageError


@dataclass(frozen=True)
class QueryPair:
    """A parallel query pair indexed by original query ID."""

    query_id: str
    lang: str
    query_src: str
    query_en: str | None = None
    positive_doc_ids: tuple[str, ...] = ()


@dataclass
class SplitBundle:
    """Leak-free split container for a single (backbone, lang) pair."""

    lang: str
    backbone: str
    train_ids: list[str]
    dev_ids: list[str]
    test_ids: list[str]
    qrels: dict[str, list[str]]
    queries_src: dict[str, str] = field(default_factory=dict)
    queries_en: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_split_disjointness(self.train_ids, self.dev_ids, self.test_ids)

    def get_split_ids(self, split: str) -> list[str]:
        if split == "train":
            return self.train_ids
        if split == "dev":
            return self.dev_ids
        if split == "test":
            return self.test_ids
        raise ValueError(f"Unknown split '{split}'. Expected one of train, dev, test.")


@dataclass
class HardNegativeSet:
    """Mined hard negative document IDs per query, guaranteed disjoint from positives."""

    split: str
    query_to_negatives: dict[str, list[str]]
    min_rank: int
    top_k: int

    def validate_disjoint_from_qrels(self, qrels: Mapping[str, Sequence[str]]) -> None:
        """Raise DataLeakageError if any hard negative overlaps with known positives."""
        for qid, negs in self.query_to_negatives.items():
            pos_set = set(qrels.get(qid, ()))
            overlap = pos_set.intersection(negs)
            if overlap:
                raise DataLeakageError(
                    f"Hard negative overlap with positives for query {qid}: {sorted(overlap)[:5]}"
                )


@dataclass
class OracleTargets:
    """Offline Stage B relevance oracle outputs for a split."""

    split: str
    oracle_type: str
    query_ids: list[str]
    p_centroids: np.ndarray  # (N, D), unnormalized mean of positive unit vectors
    n_centroids: np.ndarray  # (N, D), unnormalized mean of hard negative unit vectors
    b_vectors: np.ndarray  # (N, D), p_i - n_i
    a_star: np.ndarray  # (N, r), U_r^T epsilon_i
    gains: np.ndarray  # (N, r), G_{it}
    masks: np.ndarray  # (N, r), binary m_{it}^* in {0, 1}
    max_k: int | None = None

    def save(self, path_prefix: str) -> None:
        """Save oracle arrays to compressed .npz and metadata JSON."""
        from pathlib import Path
        from qsea.utils.io import save_json

        prefix = Path(path_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            f"{prefix}.npz",
            p_centroids=self.p_centroids.astype(np.float32),
            n_centroids=self.n_centroids.astype(np.float32),
            b_vectors=self.b_vectors.astype(np.float32),
            a_star=self.a_star.astype(np.float32),
            gains=self.gains.astype(np.float32),
            masks=self.masks.astype(np.float32),
        )
        save_json(
            {
                "split": self.split,
                "oracle_type": self.oracle_type,
                "query_ids": self.query_ids,
                "max_k": self.max_k,
                "num_queries": len(self.query_ids),
                "rank": int(self.a_star.shape[1]),
            },
            f"{prefix}_meta.json",
        )

    @classmethod
    def load(cls, path_prefix: str) -> "OracleTargets":
        """Load oracle targets from disk."""
        from qsea.utils.io import load_json

        meta = load_json(f"{path_prefix}_meta.json")
        arrays = np.load(f"{path_prefix}.npz")
        return cls(
            split=str(meta["split"]),
            oracle_type=str(meta["oracle_type"]),
            query_ids=list(meta["query_ids"]),
            p_centroids=np.asarray(arrays["p_centroids"], dtype=np.float32),
            n_centroids=np.asarray(arrays["n_centroids"], dtype=np.float32),
            b_vectors=np.asarray(arrays["b_vectors"], dtype=np.float32),
            a_star=np.asarray(arrays["a_star"], dtype=np.float32),
            gains=np.asarray(arrays["gains"], dtype=np.float32),
            masks=np.asarray(arrays["masks"], dtype=np.float32),
            max_k=meta.get("max_k"),
        )


@dataclass(frozen=True)
class XORQuery:
    """Out-of-domain XOR-Retrieve query with ground-truth English answers."""

    query_id: str
    lang: str
    question: str
    answers: tuple[str, ...]


def validate_split_disjointness(
    train_ids: Sequence[str],
    dev_ids: Sequence[str],
    test_ids: Sequence[str],
) -> None:
    """Strictly verify that train, dev, and test query ID sets are mutually disjoint."""
    train_set = set(train_ids)
    dev_set = set(dev_ids)
    test_set = set(test_ids)

    if len(train_set) != len(train_ids):
        raise DataLeakageError("Duplicate query IDs detected within train split.")
    if len(dev_set) != len(dev_ids):
        raise DataLeakageError("Duplicate query IDs detected within dev split.")
    if len(test_set) != len(test_ids):
        raise DataLeakageError("Duplicate query IDs detected within test split.")

    td = train_set.intersection(dev_set)
    tt = train_set.intersection(test_set)
    dt = dev_set.intersection(test_set)
    if td or tt or dt:
        raise DataLeakageError(
            f"Split leakage detected! train∩dev={len(td)}, train∩test={len(tt)}, dev∩test={len(dt)}"
        )
