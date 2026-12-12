"""Safe L2 normalization and inner-product utilities."""

from __future__ import annotations

from typing import TypeVar, overload

import numpy as np
import torch

EPS: float = 1e-12

ArrayOrTensor = TypeVar("ArrayOrTensor", np.ndarray, torch.Tensor)


@overload
def safe_l2_norm(x: torch.Tensor, eps: float = EPS, axis: int = -1) -> torch.Tensor: ...


@overload
def safe_l2_norm(x: np.ndarray, eps: float = EPS, axis: int = -1) -> np.ndarray: ...


def safe_l2_norm(x: ArrayOrTensor, eps: float = EPS, axis: int = -1) -> ArrayOrTensor:
    """Compute safe L2 normalization: x / max(||x||_2, eps)."""
    if isinstance(x, torch.Tensor):
        norm = torch.linalg.vector_norm(x, ord=2, dim=axis, keepdim=True)
        denom = torch.clamp(norm, min=eps)
        return x / denom
    arr = np.asarray(x)
    norm = np.linalg.norm(arr, ord=2, axis=axis, keepdims=True)
    denom = np.maximum(norm, eps)
    return arr / denom


@overload
def batch_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor: ...


@overload
def batch_dot(a: np.ndarray, b: np.ndarray) -> np.ndarray: ...


def batch_dot(a: ArrayOrTensor, b: ArrayOrTensor) -> ArrayOrTensor:
    """Row-wise dot product along the last dimension."""
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return (a * b).sum(dim=-1)
    return np.sum(np.asarray(a) * np.asarray(b), axis=-1)


@overload
def cosine_similarity(
    a: torch.Tensor, b: torch.Tensor, eps: float = EPS
) -> torch.Tensor: ...


@overload
def cosine_similarity(
    a: np.ndarray, b: np.ndarray, eps: float = EPS
) -> np.ndarray: ...


def cosine_similarity(
    a: ArrayOrTensor, b: ArrayOrTensor, eps: float = EPS
) -> ArrayOrTensor:
    """Row-wise cosine similarity using safe L2 normalization."""
    return batch_dot(safe_l2_norm(a, eps=eps), safe_l2_norm(b, eps=eps))


@overload
def pairwise_inner_product(q: torch.Tensor, d: torch.Tensor) -> torch.Tensor: ...


@overload
def pairwise_inner_product(q: np.ndarray, d: np.ndarray) -> np.ndarray: ...


def pairwise_inner_product(q: ArrayOrTensor, d: ArrayOrTensor) -> ArrayOrTensor:
    """Compute pairwise inner products Q @ D^T."""
    if isinstance(q, torch.Tensor) and isinstance(d, torch.Tensor):
        return q @ d.transpose(-1, -2)
    return np.asarray(q) @ np.asarray(d).T
