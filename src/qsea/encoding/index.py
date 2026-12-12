"""FAISS IndexFlatIP / ANN wrapper with chunked FP16 ingestion and batch Top-K search."""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np

try:
    import faiss  # type: ignore[import-untyped]

    _HAS_FAISS = True
except ImportError:
    faiss = None
    _HAS_FAISS = False


class FaissIndex:
    """Memory-efficient inner-product retrieval index backed by FAISS."""

    def __init__(
        self,
        dim: int,
        doc_ids: Sequence[str] | None = None,
        index_type: str = "flat_ip",
        nlist: int = 1024,
        nprobe: int = 32,
        hnsw_m: int = 32,
    ) -> None:
        self.dim = int(dim)
        self.index_type = index_type
        self.doc_ids: list[str] = list(doc_ids) if doc_ids is not None else []
        self._np_matrix: np.ndarray | None = None

        if _HAS_FAISS:
            self.backend = "faiss"
            if index_type == "flat_ip":
                self._index = faiss.IndexFlatIP(self.dim)
            elif index_type == "ivf_flat":
                quantizer = faiss.IndexFlatIP(self.dim)
                self._index = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_INNER_PRODUCT)
                self._index.nprobe = nprobe
            elif index_type == "hnsw":
                self._index = faiss.IndexHNSWFlat(self.dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
            else:
                raise ValueError(f"Unsupported index_type '{index_type}'.")
        else:
            warnings.warn(
                "faiss is not installed; falling back to exact NumPy inner-product search.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.backend = "numpy"
            self._index = None

    @property
    def ntotal(self) -> int:
        if self.backend == "faiss":
            return int(self._index.ntotal)
        return 0 if self._np_matrix is None else int(self._np_matrix.shape[0])

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        doc_ids: Sequence[str] | None = None,
        chunk_size: int = 100_000,
    ) -> None:
        """Add (possibly FP16 memmap) corpus embeddings in memory-bounded FP32 chunks."""
        if embeddings.ndim != 2 or embeddings.shape[1] != self.dim:
            raise ValueError(f"Expected embeddings of shape (N, {self.dim}), got {embeddings.shape}")

        if doc_ids is not None:
            if len(doc_ids) != embeddings.shape[0]:
                raise ValueError("doc_ids length must match embeddings rows.")
            self.doc_ids.extend(str(d) for d in doc_ids)

        if self.backend == "faiss":
            if self.index_type == "ivf_flat" and not self._index.is_trained:
                n_train = min(embeddings.shape[0], max(10_000, chunk_size))
                train_sample = np.ascontiguousarray(embeddings[:n_train], dtype=np.float32)
                self._index.train(train_sample)

            for start in range(0, embeddings.shape[0], chunk_size):
                end = min(embeddings.shape[0], start + chunk_size)
                chunk = np.ascontiguousarray(embeddings[start:end], dtype=np.float32)
                self._index.add(chunk)
        else:
            arr = np.asarray(embeddings, dtype=np.float32)
            if self._np_matrix is None:
                self._np_matrix = arr.copy()
            else:
                self._np_matrix = np.concatenate([self._np_matrix, arr], axis=0)

    def search(
        self,
        queries: np.ndarray,
        top_k: int = 100,
        batch_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batch Top-K inner-product search returning (scores, indices)."""
        if queries.ndim != 2 or queries.shape[1] != self.dim:
            raise ValueError(f"Expected queries of shape (B, {self.dim}), got {queries.shape}")
        if self.ntotal == 0:
            raise RuntimeError("Cannot search an empty index.")

        k = min(int(top_k), self.ntotal)
        all_scores: list[np.ndarray] = []
        all_indices: list[np.ndarray] = []

        for start in range(0, queries.shape[0], batch_size):
            end = min(queries.shape[0], start + batch_size)
            q_batch = np.ascontiguousarray(queries[start:end], dtype=np.float32)
            if self.backend == "faiss":
                scores, indices = self._index.search(q_batch, k)
            else:
                assert self._np_matrix is not None
                sim = q_batch @ self._np_matrix.T
                if k < self.ntotal:
                    part_idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
                    part_scores = np.take_along_axis(sim, part_idx, axis=1)
                    order = np.argsort(-part_scores, axis=1)
                    indices = np.take_along_axis(part_idx, order, axis=1)
                    scores = np.take_along_axis(part_scores, order, axis=1)
                else:
                    order = np.argsort(-sim, axis=1)
                    indices = order
                    scores = np.take_along_axis(sim, order, axis=1)
            all_scores.append(scores.astype(np.float32, copy=False))
            all_indices.append(indices.astype(np.int64, copy=False))

        return np.concatenate(all_scores, axis=0), np.concatenate(all_indices, axis=0)

    def search_ids(
        self,
        queries: np.ndarray,
        top_k: int = 100,
        batch_size: int = 256,
    ) -> tuple[np.ndarray, list[list[str]]]:
        """Batch Top-K search returning (scores, ranked doc ID lists)."""
        if len(self.doc_ids) != self.ntotal:
            raise RuntimeError(
                f"doc_ids length ({len(self.doc_ids)}) does not match index ntotal ({self.ntotal})."
            )
        scores, indices = self.search(queries, top_k=top_k, batch_size=batch_size)
        id_lists = [
            [self.doc_ids[int(idx)] for idx in row if 0 <= int(idx) < len(self.doc_ids)]
            for row in indices
        ]
        return scores, id_lists

    @classmethod
    def from_embeddings(
        cls,
        embeddings: np.ndarray,
        doc_ids: Sequence[str],
        index_type: str = "flat_ip",
        chunk_size: int = 100_000,
    ) -> "FaissIndex":
        """Convenience constructor building an index directly from embeddings and doc IDs."""
        index = cls(dim=int(embeddings.shape[1]), index_type=index_type)
        index.add_embeddings(embeddings, doc_ids=doc_ids, chunk_size=chunk_size)
        return index
