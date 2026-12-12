"""Unified BaseQueryAligner inference interface for Q-SEA and all baselines."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn as nn


class BaseQueryAligner(nn.Module, ABC):
    """Unified interface for all cross-lingual query alignment models.

    At inference time, `transform(e)` MUST require only source query embeddings `e`
    (NO parallel English query z_i and NO qrels).
    """

    @abstractmethod
    def transform(self, e: torch.Tensor) -> torch.Tensor:
        """Transform source query embeddings e (B, D) -> aligned unit embeddings e' (B, D)."""

    def count_trainable_parameters(self) -> int:
        """Return exact count of trainable parameters (excluding frozen buffers)."""
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def count_total_buffer_elements(self) -> int:
        """Return total number of elements stored in registered buffers."""
        return int(sum(b.numel() for b in self.buffers()))

    @torch.inference_mode()
    def transform_numpy(
        self,
        e: np.ndarray,
        batch_size: int = 512,
        device: str | torch.device | None = None,
    ) -> np.ndarray:
        """Run batched inference on a NumPy array of query embeddings."""
        self.eval()
        if device is None:
            params = list(self.parameters())
            bufs = list(self.buffers())
            if params:
                target_device = params[0].device
            elif bufs:
                target_device = bufs[0].device
            else:
                target_device = torch.device("cpu")
        else:
            target_device = torch.device(device)

        arr = np.asarray(e, dtype=np.float32)
        if arr.shape[0] == 0:
            return arr.copy()

        outputs: list[np.ndarray] = []
        for start in range(0, arr.shape[0], batch_size):
            batch = torch.from_numpy(arr[start : start + batch_size]).to(target_device)
            aligned = self.transform(batch)
            outputs.append(aligned.detach().cpu().numpy().astype(np.float32, copy=False))
        return np.concatenate(outputs, axis=0)
