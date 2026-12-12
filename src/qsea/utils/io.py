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
