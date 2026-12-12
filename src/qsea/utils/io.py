"""I/O helpers: YAML configs, JSON manifests, and FP16/memmap embedding stores."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import yaml


class DataLeakageError(ValueError):
    """Raised whenever train/dev/test isolation or anti-leakage invariants are violated."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in config file {path}, got {type(data)}")
    return data


def save_json(obj: Any, path: str | Path) -> Path:
    """Serialize an object to formatted JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=False)
    return out


def load_json(path: str | Path) -> Any:
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_id_list_hash(ids: Iterable[str]) -> str:
    """Compute a deterministic SHA-256 hash over an ordered sequence of string IDs."""
    hasher = hashlib.sha256()
    for item in ids:
        hasher.update(str(item).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def compute_array_hash(arr: np.ndarray) -> str:
    """Compute a deterministic SHA-256 hash over array shape, dtype, and bytes."""
    contiguous = np.ascontiguousarray(arr)
    hasher = hashlib.sha256()
    hasher.update(str(contiguous.shape).encode("utf-8"))
    hasher.update(str(contiguous.dtype).encode("utf-8"))
    hasher.update(contiguous.tobytes())
    return hasher.hexdigest()


def get_library_versions() -> dict[str, str]:
    """Collect runtime versions of core scientific and ML dependencies."""
    versions: dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in ("torch", "transformers", "faiss-cpu", "numpy", "scipy", "pyyaml", "datasets"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def build_manifest(
    backbone: str,
    dataset_name: str,
    split_ids: dict[str, Sequence[str]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a versioned reproducibility manifest."""
    split_hashes = {split: compute_id_list_hash(ids) for split, ids in split_ids.items()}
    split_counts = {split: len(ids) for split, ids in split_ids.items()}
    combined = hashlib.sha256(
        json.dumps(split_hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "backbone": backbone,
        "dataset_name": dataset_name,
        "dataset_hash": combined,
        "split_counts": split_counts,
        "split_id_hashes": split_hashes,
        "library_versions": get_library_versions(),
    }
    if extra:
        manifest["extra"] = extra
    return manifest


class EmbeddingStore:
    """FP16/FP32 NumPy memmap-backed embedding cache with ID mapping and manifest."""

    def __init__(
        self,
        embeddings: np.ndarray,
        ids: list[str],
        id_to_idx: dict[str, int] | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got shape {embeddings.shape}")
        if embeddings.shape[0] != len(ids):
            raise ValueError(
                f"Row count {embeddings.shape[0]} does not match len(ids)={len(ids)}"
            )
        self.embeddings = embeddings
        self.ids = ids
        self.id_to_idx = id_to_idx if id_to_idx is not None else {
            item: idx for idx, item in enumerate(ids)
        }
        self.manifest = manifest or {}

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.embeddings.shape[0]), int(self.embeddings.shape[1]))

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    def close(self) -> None:
        """Close underlying memmap handle if backed by numpy.memmap (Windows-safe cleanup)."""
        mmap_obj = getattr(self.embeddings, "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.close()

    def get_by_ids(self, ids: Sequence[str], dtype: np.dtype | type = np.float32) -> np.ndarray:
        """Fetch embeddings for an ordered list of IDs as an in-memory float array."""
        indices = [self.id_to_idx[item] for item in ids]
        return np.asarray(self.embeddings[indices], dtype=dtype)

    def save(
        self,
        directory: str | Path,
        prefix: str,
        dtype: str | np.dtype = np.float16,
        manifest: dict[str, Any] | None = None,
    ) -> Path:
        """Persist embeddings as .npy, ID mapping JSON, and optional manifest.json."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        npy_path = out_dir / f"{prefix}.npy"
        ids_path = out_dir / f"{prefix}_ids.json"

        arr = np.asarray(self.embeddings, dtype=dtype)
        np.save(npy_path, arr)
        save_json({"ids": self.ids, "id_to_idx": self.id_to_idx}, ids_path)

        manifest_to_write = manifest if manifest is not None else self.manifest
        if manifest_to_write:
            save_json(manifest_to_write, out_dir / "manifest.json")
        return npy_path

    @classmethod
    def create_memmap(
        cls,
        directory: str | Path,
        prefix: str,
        num_rows: int,
        dim: int,
        dtype: str | np.dtype = np.float16,
    ) -> np.memmap:
        """Allocate an on-disk .npy memmap file for million-scale streaming encoding."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        npy_path = out_dir / f"{prefix}.npy"
        return np.lib.format.open_memmap(
            npy_path,
            mode="w+",
            dtype=np.dtype(dtype),
            shape=(num_rows, dim),
        )

    @classmethod
    def load(
        cls,
        directory: str | Path,
        prefix: str,
        mmap_mode: str | None = "r",
    ) -> "EmbeddingStore":
        """Load an EmbeddingStore from disk with optional memory mapping."""
        in_dir = Path(directory)
        npy_path = in_dir / f"{prefix}.npy"
        ids_path = in_dir / f"{prefix}_ids.json"
        manifest_path = in_dir / "manifest.json"

        embeddings = np.load(npy_path, mmap_mode=mmap_mode)
        id_payload = load_json(ids_path)
        ids = list(id_payload["ids"])
        id_to_idx = {str(k): int(v) for k, v in id_payload["id_to_idx"].items()}
        manifest = load_json(manifest_path) if manifest_path.exists() else {}
        return cls(embeddings=embeddings, ids=ids, id_to_idx=id_to_idx, manifest=manifest)


class ShardedEmbeddingStore:
    """Resumable sharded FP16 memmap store for million-scale corpora (e.g., 8.84M MS MARCO).

    Each shard stores:
      - shard_XXXXX.npy      (N_s, D) float16 memmap
      - shard_XXXXX_ids.txt  N_s lines (compact, 1 doc_id per line; avoids multi-GB JSON parse)
      - shard_XXXXX.done     atomic completion marker JSON
    """

    def __init__(self, shards_dir: str | Path) -> None:
        self.shards_dir = Path(shards_dir)
        self.manifest_path = self.shards_dir / "corpus_shards.json"
        self.meta: dict[str, Any] = load_json(self.manifest_path) if self.manifest_path.exists() else {}

    @staticmethod
    def shard_stem(shard_idx: int) -> str:
        return f"shard_{shard_idx:05d}"

    @classmethod
    def is_shard_done(cls, shards_dir: str | Path, shard_idx: int) -> bool:
        sdir = Path(shards_dir)
        stem = cls.shard_stem(shard_idx)
        return (
            (sdir / f"{stem}.done").exists()
            and (sdir / f"{stem}.npy").exists()
            and (sdir / f"{stem}_ids.txt").exists()
        )

    @classmethod
    def write_shard_atomic(
        cls,
        shards_dir: str | Path,
        shard_idx: int,
        embeddings: np.ndarray,
        ids: Sequence[str],
        dtype: str | np.dtype = np.float16,
    ) -> dict[str, Any]:
        """Atomically persist one shard so a mid-write crash/disconnect never corrupts progress."""
        import os

        sdir = Path(shards_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        stem = cls.shard_stem(shard_idx)

        arr = np.asarray(embeddings, dtype=dtype)
        if arr.ndim != 2 or arr.shape[0] != len(ids):
            raise ValueError(f"Shard {shard_idx}: shape {arr.shape} mismatches len(ids)={len(ids)}")

        npy_tmp = sdir / f"{stem}.tmp.npy"
        npy_final = sdir / f"{stem}.npy"
        np.save(npy_tmp, arr)
        os.replace(npy_tmp, npy_final)

        ids_tmp = sdir / f"{stem}_ids.txt.tmp"
        ids_final = sdir / f"{stem}_ids.txt"
        with open(ids_tmp, "w", encoding="utf-8", newline="\n") as f:
            for item in ids:
                f.write(f"{item}\n")
        os.replace(ids_tmp, ids_final)

        info = {
            "shard_idx": int(shard_idx),
            "stem": stem,
            "num_rows": int(arr.shape[0]),
            "dim": int(arr.shape[1]),
            "dtype": str(arr.dtype),
        }
        done_tmp = sdir / f"{stem}.done.tmp"
        done_final = sdir / f"{stem}.done"
        save_json(info, done_tmp)
        os.replace(done_tmp, done_final)
        return info

    @classmethod
    def finalize_manifest(
        cls,
        shards_dir: str | Path,
        shard_infos: list[dict[str, Any]],
        backbone: str,
        shard_size: int,
        extra: dict[str, Any] | None = None,
    ) -> "ShardedEmbeddingStore":
        sdir = Path(shards_dir)
        ordered = sorted(shard_infos, key=lambda d: int(d["shard_idx"]))
        total_rows = int(sum(int(s["num_rows"]) for s in ordered))
        dim = int(ordered[0]["dim"]) if ordered else 0
        payload: dict[str, Any] = {
            "completed": True,
            "backbone": backbone,
            "num_shards": len(ordered),
            "total_rows": total_rows,
            "dim": dim,
            "shard_size": int(shard_size),
            "shards": ordered,
        }
        if extra:
            payload["extra"] = extra
        save_json(payload, sdir / "corpus_shards.json")
        return cls(sdir)

    @property
    def num_shards(self) -> int:
        return int(self.meta.get("num_shards", 0))

    @property
    def total_rows(self) -> int:
        return int(self.meta.get("total_rows", 0))

    @property
    def dim(self) -> int:
        return int(self.meta.get("dim", 0))

    def list_shards(self) -> list[dict[str, Any]]:
        if self.meta.get("shards"):
            return list(self.meta["shards"])
        # Fallback discovery from .done files
        found = []
        for done_file in sorted(self.shards_dir.glob("shard_*.done")):
            found.append(load_json(done_file))
        return sorted(found, key=lambda d: int(d["shard_idx"]))

    def load_shard(self, shard_idx: int, mmap_mode: str | None = "r") -> tuple[np.ndarray, list[str]]:
        stem = self.shard_stem(shard_idx)
        arr = np.load(self.shards_dir / f"{stem}.npy", mmap_mode=mmap_mode)
        with open(self.shards_dir / f"{stem}_ids.txt", "r", encoding="utf-8") as f:
            ids = [line.strip() for line in f if line.strip()]
        return arr, ids

    def extract_subset(
        self,
        needed_doc_ids: Iterable[str],
        dtype: np.dtype | type = np.float32,
        cache_dir: str | Path | None = None,
        cache_prefix: str = "active_corpus_subset",
    ) -> EmbeddingStore:
        """Stream over shards once and materialize ONLY `needed_doc_ids` into a compact store.

        Keeps RAM under ~1 GB for Stages 04-07 even when the full corpus has 8.84M passages.
        """
        target_set = {str(d) for d in needed_doc_ids}
        if cache_dir is not None:
            cdir = Path(cache_dir)
            if (cdir / f"{cache_prefix}.npy").exists() and (cdir / f"{cache_prefix}_ids.json").exists():
                cached = EmbeddingStore.load(cdir, cache_prefix, mmap_mode="r")
                if target_set.issubset(cached.id_to_idx.keys()):
                    return cached

        found_ids: list[str] = []
        found_chunks: list[np.ndarray] = []
        remaining = set(target_set)

        for shard_info in self.list_shards():
            if not remaining:
                break
            sidx = int(shard_info["shard_idx"])
            arr, ids = self.load_shard(sidx, mmap_mode="r")
            local_indices: list[int] = []
            local_ids: list[str] = []
            for row_i, doc_id in enumerate(ids):
                if doc_id in remaining:
                    local_indices.append(row_i)
                    local_ids.append(doc_id)
                    remaining.remove(doc_id)
            if local_indices:
                found_ids.extend(local_ids)
                found_chunks.append(np.asarray(arr[local_indices], dtype=dtype))
            mmap_obj = getattr(arr, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()

        if remaining:
            raise KeyError(
                f"Missing {len(remaining)} required doc IDs from sharded corpus: {sorted(remaining)[:5]}"
            )

        stacked = (
            np.concatenate(found_chunks, axis=0)
            if found_chunks
            else np.zeros((0, self.dim), dtype=dtype)
        )
        store = EmbeddingStore(stacked, found_ids)
        if cache_dir is not None:
            store.save(cache_dir, cache_prefix, dtype=np.float16)
        return store

    def close(self) -> None:
        return None
