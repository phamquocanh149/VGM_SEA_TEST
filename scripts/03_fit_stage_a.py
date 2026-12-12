#!/usr/bin/env python3
"""Stage 03: Fit Stage A Offline Alignment Space (v_L, U_r) strictly on train split."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from qsea.data.mmarco import load_split_bundle
from qsea.stage_a.alignment_space import fit_alignment_space
from qsea.utils.io import EmbeddingStore, load_config, save_json
from qsea.utils.math_ops import EPS, batch_dot, safe_l2_norm


def run_fit_stage_a(config: dict[str, Any]) -> None:
    out_root = Path(config["output_dir"])
    backbone = str(config["backbone"])
    sa_cfg = config["stage_a"]
    rank = int(sa_cfg["rank"])
    rank_sweep = [int(r) for r in sa_cfg.get("rank_sweep", [rank])]
    if rank not in rank_sweep:
        rank_sweep.append(rank)
    rank_sweep = sorted(set(rank_sweep))
    use_mean_shift = bool(sa_cfg.get("use_mean_shift", True))

    for lang in config["languages"]:
        lang_dir = out_root / lang
        emb_dir = lang_dir / "embeddings"
        bundle = load_split_bundle(lang_dir / "splits.json")

        e_train_store = EmbeddingStore.load(emb_dir, "queries_src_train", mmap_mode="r")
        z_train_store = EmbeddingStore.load(emb_dir, "queries_en_train", mmap_mode="r")
        if e_train_store.ids != z_train_store.ids:
            raise ValueError("Source and English train query ID ordering mismatch.")

        e_tr = np.asarray(e_train_store.embeddings, dtype=np.float32)
        z_tr = np.asarray(z_train_store.embeddings, dtype=np.float32)

        space = fit_alignment_space(
            e_train=e_tr,
            z_train=z_tr,
            rank=rank,
            lang=lang,
            backbone=backbone,
            query_ids=e_train_store.ids,
            split_name="train",
            allowed_train_ids=bundle.train_ids,
            forbidden_query_ids=bundle.dev_ids + bundle.test_ids,
            use_mean_shift=use_mean_shift,
        )
        space.save(lang_dir / "stage_a")

        # Compute exact residual energy ratio across rank_sweep from full singular values
        sq_sv = space.singular_values**2
        total_energy = float(np.sum(sq_sv))
        sweep_ratios: dict[str, float] = {}
        for r_val in rank_sweep:
            if r_val <= len(sq_sv):
                ratio = float(np.sum(sq_sv[:r_val]) / max(total_energy, EPS))
                sweep_ratios[str(r_val)] = ratio

        mean_cos_train = float(
            np.mean(batch_dot(safe_l2_norm(e_tr, eps=EPS), safe_l2_norm(z_tr, eps=EPS)))
        )
        save_json(
            {
                "lang": lang,
                "backbone": backbone,
                "primary_rank": rank,
                "use_mean_shift": use_mean_shift,
                "residual_sum_norm": space.residual_sum_norm,
                "mean_parallel_cosine_train": mean_cos_train,
                "rank_sweep_energy_ratios": sweep_ratios,
            },
            lang_dir / "stage_a_rank_sweep.json",
        )
        sweep_str = ", ".join(f"r={k}: {v:.4f}" for k, v in sweep_ratios.items())
        print(
            f"[03_fit_stage_a] Fitted Stage A for '{lang}': primary_rank={space.rank}, "
            f"energy_ratio={space.energy_ratio:.4f}, ||sum eps||_2={space.residual_sum_norm:.3e}, "
            f"mean_cos(e,z)={mean_cos_train:.4f} | sweep=[{sweep_str}]"
        )
        e_train_store.close()
        z_train_store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Stage A offline alignment space.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()
    run_fit_stage_a(load_config(args.config))


if __name__ == "__main__":
    main()
