"""Frozen multilingual backbone encoder with strict E5/BGE-M3 prefix and pooling rules."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Literal, Sequence

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
from tqdm import tqdm

from qsea.utils.io import EmbeddingStore, save_json
from qsea.utils.math_ops import EPS, safe_l2_norm

TextKind = Literal["query", "document"]


def resolve_backbone_family(model_name: str) -> Literal["e5", "bge-m3", "generic"]:
    """Identify backbone prefix and pooling conventions from model identifier."""
    lower = model_name.lower()
    if "multilingual-e5" in lower or "/e5-" in lower or lower.startswith("e5-"):
        return "e5"
    if "bge-m3" in lower:
        return "bge-m3"
    return "generic"


def format_backbone_texts(
    model_name: str,
    texts: Sequence[str],
    text_kind: TextKind,
) -> list[str]:
    """Apply mandatory backbone-specific prefixes.

    - intfloat/multilingual-e5-large: prepends 'query: ' to queries and 'passage: ' to documents.
    - BAAI/bge-m3: dense mode with NO prefix.
    """
    family = resolve_backbone_family(model_name)
    if family == "e5":
        prefix = "query: " if text_kind == "query" else "passage: "
        return [f"{prefix}{t}" for t in texts]
    return [str(t) for t in texts]


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Attention-masked mean pooling used by E5 models."""
    mask_expanded = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = torch.sum(last_hidden_state * mask_expanded, dim=1)
    counts = torch.clamp(mask_expanded.sum(dim=1), min=EPS)
    return summed / counts


def cls_pool(last_hidden_state: torch.Tensor) -> torch.Tensor:
    """CLS token pooling used by BGE-M3 dense mode."""
    return last_hidden_state[:, 0]


class BackboneEncoder:
    """Frozen HuggingFace encoder wrapper enforcing exact Q-SEA prefix & L2-norm conventions."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        fp16_inference: bool = True,
        fp16_autocast: bool = True,
        cpu_bf16: bool = False,
        max_length_query: int = 128,
        max_length_doc: int = 512,
    ) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.family = resolve_backbone_family(model_name)
        requested_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            warnings.warn(
                "CUDA requested but not available; falling back to CPU encoding.",
                RuntimeWarning,
                stacklevel=2,
            )
            requested_device = "cpu"
        self.device = requested_device
        self.fp16_inference = fp16_inference and self.device.startswith("cuda")
        self.fp16_autocast = fp16_autocast and self.device.startswith("cuda")
        self.cpu_bf16 = cpu_bf16 and (self.device == "cpu")
        self.max_length_query = max_length_query
        self.max_length_doc = max_length_doc

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.to(self.device)
        if self.fp16_inference and not self.fp16_autocast:
            self.model.half()

    @property
    def dim(self) -> int:
        return int(self.model.config.hidden_size)

    @torch.inference_mode()
    def encode(
        self,
        texts: Sequence[str],
        text_kind: TextKind,
        batch_size: int = 128,
        output_dtype: np.dtype | type = np.float32,
        show_progress: bool = False,
        sort_by_length: bool = True,
    ) -> np.ndarray:
        """Encode a list of queries or documents into safe-L2-normalized embeddings.

        Uses length-sorted batching (mathematically invariant after unsorting) to eliminate
        wasted padding tokens on CPU and GPU.
        """
        n = len(texts)
        if n == 0:
            return np.zeros((0, self.dim), dtype=output_dtype)

        formatted = format_backbone_texts(self.model_name, texts, text_kind)
        max_length = self.max_length_query if text_kind == "query" else self.max_length_doc

        if sort_by_length and n > batch_size:
            order = np.argsort([-len(t) for t in formatted], kind="stable")
        else:
            order = np.arange(n, dtype=np.int64)

        result = np.empty((n, self.dim), dtype=output_dtype)
        iterator = range(0, n, batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc=f"Encoding {text_kind}s ({self.model_name})")

        for start in iterator:
            batch_idx = order[start : start + batch_size]
            batch_texts = [formatted[int(i)] for i in batch_idx]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            if self.fp16_autocast:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.model(**encoded)
            elif self.cpu_bf16:
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    outputs = self.model(**encoded)
            else:
                outputs = self.model(**encoded)
            hidden = outputs.last_hidden_state.float()
            if self.family == "bge-m3":
                pooled = cls_pool(hidden)
            else:
                pooled = mean_pool(hidden, encoded["attention_mask"])
            normed = safe_l2_norm(pooled, eps=EPS)
            result[batch_idx] = normed.cpu().numpy().astype(output_dtype, copy=False)

        return result

    @torch.inference_mode()
    def encode_to_store(
        self,
        ids: Sequence[str],
        texts: Sequence[str],
        text_kind: TextKind,
        cache_dir: str | Path,
        prefix: str,
        batch_size: int = 256,
        storage_dtype: str | np.dtype = np.float16,
        manifest: dict[str, Any] | None = None,
        show_progress: bool = True,
        chunk_size: int = 4096,
    ) -> EmbeddingStore:
        """Stream-encode texts directly into an on-disk FP16 memmap EmbeddingStore."""
        if len(ids) != len(texts):
            raise ValueError(f"len(ids)={len(ids)} != len(texts)={len(texts)}")

        out_dir = Path(cache_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        mmap = EmbeddingStore.create_memmap(
            directory=out_dir,
            prefix=prefix,
            num_rows=len(ids),
            dim=self.dim,
            dtype=storage_dtype,
        )

        # Process in large length-sorted chunks for both bounded memory and tight dynamic padding
        eff_chunk = max(batch_size, int(chunk_size))
        pbar = (
            tqdm(total=len(texts), desc=f"Streaming {prefix} ({self.model_name})", unit="item")
            if show_progress
            else None
        )
        for start in range(0, len(texts), eff_chunk):
            end = min(len(texts), start + eff_chunk)
            chunk_texts = texts[start:end]
            # Inner progress per batch inside the chunk
            n_chunk = len(chunk_texts)
            formatted = format_backbone_texts(self.model_name, chunk_texts, text_kind)
            order = np.argsort([-len(t) for t in formatted], kind="stable") if n_chunk > batch_size else np.arange(n_chunk)
            max_length = self.max_length_query if text_kind == "query" else self.max_length_doc

            chunk_out = np.empty((n_chunk, self.dim), dtype=np.dtype(storage_dtype))
            for b_start in range(0, n_chunk, batch_size):
                b_idx = order[b_start : b_start + batch_size]
                batch_texts = [formatted[int(i)] for i in b_idx]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                if self.fp16_autocast:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        outputs = self.model(**encoded)
                elif self.cpu_bf16:
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                        outputs = self.model(**encoded)
                else:
                    outputs = self.model(**encoded)
                hidden = outputs.last_hidden_state.float()
                if self.family == "bge-m3":
                    pooled = cls_pool(hidden)
                else:
                    pooled = mean_pool(hidden, encoded["attention_mask"])
                normed = safe_l2_norm(pooled, eps=EPS)
                chunk_out[b_idx] = normed.cpu().numpy().astype(storage_dtype, copy=False)
                if pbar is not None:
                    pbar.update(len(b_idx))

            mmap[start:end] = chunk_out

        if pbar is not None:
            pbar.close()

        mmap.flush()
        id_list = [str(i) for i in ids]
        id_to_idx = {item: idx for idx, item in enumerate(id_list)}
        save_json({"ids": id_list, "id_to_idx": id_to_idx}, out_dir / f"{prefix}_ids.json")
        if manifest is not None:
            save_json(manifest, out_dir / "manifest.json")

        return EmbeddingStore.load(out_dir, prefix=prefix, mmap_mode="r")
