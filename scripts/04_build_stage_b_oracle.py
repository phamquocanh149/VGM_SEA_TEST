#!/usr/bin/env python3
"""Stage 04: Build Stage B Offline Relevance Oracle targets for train (and dev diagnostics)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from qsea.data.mmarco import load_split_bundle
from qsea.stage_a.alignment_space import AlignmentSpace
from qsea.stage_b.oracle import build_oracle_targets
from qsea.utils.io import EmbeddingStore, load_config, load_json


def run_build_stage_b(config: dict[str, Any]) -> None:
    out_root = Path(config["output_dir"])
    sb_cfg = config["stage_b"]
    primary_oracle = str(sb_cfg.get("oracle_type", "linear"))
    oracle_types = [str(x) for x in sb_cfg.get("oracle_types", [primary_oracle])]
    if primary_oracle not in oracle_types:
        oracle_types.insert(0, primary_oracle)
    max_k = sb_cfg.get("max_k")

    for lang in config["languages"]:
        lang_dir = out_root / lang
        emb_dir = lang_dir / "embeddings"
        bundle = load_split_bundle(lang_dir / "splits.json")
        space = AlignmentSpace.load(lang_dir / "stage_a")
        corpus_store = EmbeddingStore.load(emb_dir, "corpus", mmap_mode="r")

        for split in ("train", "dev"):
            hn_path = lang_dir / f"hard_negatives_{split}.json"
            if not hn_path.exists():
                continue
            e_store = EmbeddingStore.load(emb_dir, f"queries_src_{split}", mmap_mode="r")
            z_store = EmbeddingStore.load(emb_dir, f"queries_en_{split}", mmap_mode="r")
            hn_payload = load_json(hn_path)
            e_arr = np.asarray(e_store.embeddings, dtype=np.float32)
            z_arr = np.asarray(z_store.embeddings, dtype=np.float32)

            for otype in oracle_types:
                oracle = build_oracle_targets(
                    split=split,
                    query_ids=e_store.ids,
                    e_src=e_arr,
                    z_en=z_arr,
                    qrels=bundle.qrels,
                    hard_negatives=hn_payload["query_to_negatives"],
                    doc_id_to_idx=corpus_store.id_to_idx,
                    corpus_embeddings=corpus_store.embeddings,
                    alignment_space=space,
                    oracle_type=otype,  # type: ignore[arg-type]
                    max_k=max_k,
                )
                save_name = f"stage_b_{split}" if otype == primary_oracle else f"stage_b_{otype}_{split}"
                oracle.save(str(lang_dir / save_name))
                mean_active = float(np.mean(oracle.masks.sum(axis=1)))
                print(
                    f"[04_build_stage_b_oracle] Built '{otype}' oracle for '{lang}' ({split}): "
                    f"N={len(oracle.query_ids)}, mean_active={mean_active:.2f}/{space.rank}"
                )
            e_store.close()
            z_store.close()
        corpus_store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage B offline relevance oracle.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()
    run_build_stage_b(load_config(args.config))


if __name__ == "__main__":
    main()
