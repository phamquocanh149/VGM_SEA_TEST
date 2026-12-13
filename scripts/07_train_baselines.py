#!/usr/bin/env python3
"""Stage 07: Fit and train all required baseline aligners under identical backbone & index."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from qsea.data.mmarco import load_split_bundle
from qsea.data.schemas import OracleTargets
from qsea.encoding.index import load_corpus_index
from qsea.models.baselines import (
    DirectResidualMLP,
    LearningToSelectAdapter,
    LowRankMapper,
    ProcrustesAffine,
    RawCoordinateQSEA,
)
from qsea.models.qsea import QSEAModule
from qsea.stage_a.alignment_space import AlignmentSpace
from qsea.stage_b.oracle import build_oracle_targets
from qsea.training.trainer import (
    QSEATrainingDataset,
    TrainConfig,
    train_direct_residual_mlp,
    train_learning_to_select,
    train_low_rank_mapper,
    train_raw_coordinate_qsea,
    tune_global_shift_alpha,
)
from qsea.utils.io import EmbeddingStore, ShardedEmbeddingStore, load_config, load_json


def _make_train_config(config: dict[str, Any], seed: int, run_label: str = "") -> TrainConfig:
    tcfg = config["training"]
    lcfg = config["loss"]
    device = str(tcfg.get("device", "cpu"))
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    return TrainConfig(
        lr=float(tcfg.get("lr", 3e-4)),
        min_lr=float(tcfg.get("min_lr", 1e-5)),
        lr_scheduler=str(tcfg.get("lr_scheduler", "none")),
        grad_clip_norm=float(tcfg.get("grad_clip_norm", 1.0)),
        weight_decay=float(tcfg.get("weight_decay", 1e-2)),
        batch_size=int(tcfg.get("batch_size", 128)),
        warmup_epochs=int(tcfg.get("warmup_epochs", 2)),
        joint_epochs=int(tcfg.get("joint_epochs", 20)),
        early_stopping_patience=int(tcfg.get("early_stopping_patience", 5)),
        primary_metric=str(tcfg.get("primary_metric", "mrr@10")),
        device=device,
        temperature=float(lcfg.get("temperature", 0.05)),
        use_in_batch_negatives=bool(lcfg.get("use_in_batch_negatives", False)),
        lambda_en=float(lcfg.get("lambda_en", 0.2)),
        lambda_coef=float(lcfg.get("lambda_coef", 0.5)),
        lambda_sel=float(lcfg.get("lambda_sel", 0.5)),
        sel_loss_mode=str(lcfg.get("sel_loss_mode", "bce")),
        soft_sel_temp=float(lcfg.get("soft_sel_temp", 0.01)),
        reg_mode=str(lcfg.get("reg_mode", "origin")),
        lambda_reg=float(lcfg.get("lambda_reg", 0.05)),
        lambda_res=float(lcfg.get("lambda_res", 0.5)),
        lambda_shift=float(lcfg.get("lambda_shift", 0.15)),
        eta_sparsity=float(lcfg.get("eta_sparsity", 0.1)),
        lambda_margin=float(lcfg.get("lambda_margin", 0.0)),
        tune_gate_threshold=False,
        show_progress=bool(tcfg.get("show_progress", True)),
        run_label=run_label,
        seed=seed,
    )


def run_train_baselines(config: dict[str, Any]) -> None:
    out_root = Path(config["output_dir"])
    mcfg = config["model"]
    enc_cfg = config.get("encoding", {})
    index_type = str(enc_cfg.get("index_type", "flat_ip"))
    dropout = float(mcfg.get("dropout", 0.0))
    use_linear_skip = bool(mcfg.get("use_linear_skip", False))
    init_linear_skip_ridge = bool(mcfg.get("init_linear_skip_ridge", False))
    ridge_skip_alpha = float(mcfg.get("ridge_skip_alpha", 10.0))
    init_gate_g_bias = mcfg.get("init_gate_g_bias")
    init_gate_r_bias = mcfg.get("init_gate_r_bias")
    show_progress = bool(config["training"].get("show_progress", True))
    seeds = [int(s) for s in config.get("seeds", [42, 123, 2026])]
    primary_metric = str(config["training"].get("primary_metric", "mrr@10"))

    for lang in config["languages"]:
        lang_dir = out_root / lang
        emb_dir = lang_dir / "embeddings"
        base_dir = lang_dir / "checkpoints" / "baselines"
        base_dir.mkdir(parents=True, exist_ok=True)

        bundle = load_split_bundle(lang_dir / "splits.json")
        space = AlignmentSpace.load(lang_dir / "stage_a")
        oracle_train = OracleTargets.load(str(lang_dir / "stage_b_train"))
        index, raw_corpus_store = load_corpus_index(
            emb_dir=emb_dir,
            index_type=index_type,
            corpus_cache_dir=enc_cfg.get("corpus_cache_dir"),
            device=enc_cfg.get("device"),
            doc_chunk_size=int(enc_cfg.get("search_doc_chunk_size", 100_000)),
        )

        e_tr = EmbeddingStore.load(emb_dir, "queries_src_train", mmap_mode="r")
        z_tr = EmbeddingStore.load(emb_dir, "queries_en_train", mmap_mode="r")
        e_dv = EmbeddingStore.load(emb_dir, "queries_src_dev", mmap_mode="r")
        hn_train = load_json(lang_dir / "hard_negatives_train.json")["query_to_negatives"]

        if isinstance(raw_corpus_store, ShardedEmbeddingStore):
            needed = set()
            for qid in e_tr.ids:
                needed.update(bundle.qrels.get(qid, ()))
                needed.update(hn_train.get(qid, ()))
            corpus_store = raw_corpus_store.extract_subset(
                needed_doc_ids=needed,
                dtype=np.float32,
                cache_dir=emb_dir,
                cache_prefix="active_corpus_subset",
            )
        else:
            corpus_store = raw_corpus_store

        e_tr_np = np.asarray(e_tr.embeddings, dtype=np.float32)
        z_tr_np = np.asarray(z_tr.embeddings, dtype=np.float32)
        e_dv_np = np.asarray(e_dv.embeddings, dtype=np.float32)

        # Reference Q-SEA trainable param count for exact matching in DirectResidualMLP
        ref_qsea = QSEAModule(
            dim=space.dim,
            hidden_dim=int(mcfg.get("hidden_dim", 256)),
            rank=space.rank,
            v_l=space.v_l,
            u_r=space.u_r,
            variant=mcfg.get("variant", "single_gate"),
            dropout=dropout,
            use_linear_skip=use_linear_skip,
        )
        qsea_param_count = ref_qsea.count_trainable_parameters()

        # 1. GlobalShift (deterministic, tuned alpha on dev)
        gs_model, best_alpha = tune_global_shift_alpha(
            v_l=space.v_l,
            dev_query_ids=e_dv.ids,
            e_dev=e_dv_np,
            index=index,  # type: ignore[arg-type]
            qrels=bundle.qrels,
            primary_metric=primary_metric,
        )
        torch.save(
            {"state_dict": gs_model.state_dict(), "alpha": best_alpha, "dim": space.dim},
            base_dir / "global_shift.pt",
        )

        # 2. Orthogonal Procrustes (deterministic closed-form on train)
        proc = ProcrustesAffine(dim=space.dim, mode="procrustes").fit(e_tr_np, z_tr_np)
        torch.save(
            {"state_dict": proc.state_dict(), "dim": space.dim, "mode": "procrustes"},
            base_dir / "procrustes.pt",
        )

        # 3. Ridge-regularized Affine (deterministic closed-form on train)
        affine = ProcrustesAffine(dim=space.dim, mode="ridge_affine", ridge_alpha=1.0).fit(
            e_tr_np, z_tr_np
        )
        torch.save(
            {"state_dict": affine.state_dict(), "dim": space.dim, "mode": "ridge_affine"},
            base_dir / "ridge_affine.pt",
        )

        train_ds = QSEATrainingDataset(
            query_ids=e_tr.ids,
            e_src=e_tr_np,
            z_en=z_tr_np,
            qrels=bundle.qrels,
            hard_negatives=hn_train,
            doc_id_to_idx=corpus_store.id_to_idx,
            corpus_embeddings=corpus_store.embeddings,
            oracle_targets=oracle_train,
        )

        # Build RawCoordinate (I_D) alignment space & oracle for RawCoordinateQSEA ablation
        raw_space = AlignmentSpace(
            lang=space.lang,
            backbone=space.backbone,
            fit_split="train",
            use_mean_shift=space.use_mean_shift,
            rank=space.dim,
            dim=space.dim,
            num_train=space.num_train,
            v_l=space.v_l.copy(),
            u_r=np.eye(space.dim, dtype=np.float32),
            singular_values=space.singular_values,
            energy_ratio=1.0,
            residual_sum_norm=space.residual_sum_norm,
            fit_query_ids_hash=space.fit_query_ids_hash,
            fit_query_ids=space.fit_query_ids,
        )
        raw_oracle = build_oracle_targets(
            split="train",
            query_ids=e_tr.ids,
            e_src=e_tr_np,
            z_en=z_tr_np,
            qrels=bundle.qrels,
            hard_negatives=hn_train,
            doc_id_to_idx=corpus_store.id_to_idx,
            corpus_embeddings=corpus_store.embeddings,
            alignment_space=raw_space,
            oracle_type="linear",
            max_k=config.get("stage_b", {}).get("max_k"),
        )
        raw_train_ds = QSEATrainingDataset(
            query_ids=e_tr.ids,
            e_src=e_tr_np,
            z_en=z_tr_np,
            qrels=bundle.qrels,
            hard_negatives=hn_train,
            doc_id_to_idx=corpus_store.id_to_idx,
            corpus_embeddings=corpus_store.embeddings,
            oracle_targets=raw_oracle,
        )

        baseline_jobs = [
            (bname, seed)
            for seed in seeds
            for bname in ("DirectResidualMLP", "LowRankMapper", "LearningToSelect", "RawCoordinateQSEA")
        ]
        outer_pbar = tqdm(
            baseline_jobs,
            desc=f"[07_train_baselines | {lang}]",
            dynamic_ncols=True,
            disable=not show_progress,
        )
        last_mlp_params = 0

        for bname, seed in outer_pbar:
            outer_pbar.set_postfix(model=bname, seed=seed)
            tcfg = _make_train_config(config, seed=seed, run_label=f"{lang}:{bname}")

            if bname == "DirectResidualMLP":
                mlp = DirectResidualMLP(dim=space.dim, match_qsea_params=qsea_param_count)
                last_mlp_params = mlp.count_trainable_parameters()
                mlp_res = train_direct_residual_mlp(
                    mlp, train_ds, e_dv.ids, e_dv_np, index, bundle.qrels, tcfg  # type: ignore[arg-type]
                )
                torch.save(
                    {
                        "state_dict": mlp_res.model.cpu().state_dict(),
                        "dim": space.dim,
                        "hidden_dim": mlp.hidden_dim,
                        "trainable_params": last_mlp_params,
                    },
                    base_dir / f"direct_residual_mlp_seed_{seed}.pt",
                )
            elif bname == "LowRankMapper":
                lrm_variant = mcfg.get("variant", "single_gate")
                lrm = LowRankMapper(
                    dim=space.dim,
                    hidden_dim=int(mcfg.get("hidden_dim", 256)),
                    rank=space.rank,
                    v_l=space.v_l,
                    u_r=space.u_r,
                    variant=lrm_variant,
                    dropout=dropout,
                    init_gate_g_bias=init_gate_g_bias,
                    init_gate_r_bias=init_gate_r_bias if lrm_variant == "two_gate" else None,
                    use_linear_skip=use_linear_skip,
                )
                if use_linear_skip and init_linear_skip_ridge:
                    lrm.init_linear_skip_from_ridge(
                        e_train=e_tr_np,
                        a_star_train=oracle_train.a_star,
                        alpha=ridge_skip_alpha,
                    )
                lrm_res = train_low_rank_mapper(
                    lrm, train_ds, e_dv.ids, e_dv_np, index, bundle.qrels, tcfg  # type: ignore[arg-type]
                )
                torch.save(
                    {
                        "state_dict": lrm_res.model.cpu().state_dict(),
                        "dim": space.dim,
                        "hidden_dim": int(mcfg.get("hidden_dim", 256)),
                        "rank": space.rank,
                        "variant": lrm_variant,
                        "dropout": dropout,
                        "init_gate_g_bias": init_gate_g_bias,
                        "init_gate_r_bias": init_gate_r_bias if lrm_variant == "two_gate" else None,
                        "use_linear_skip": use_linear_skip,
                        "trainable_params": lrm.count_trainable_parameters(),
                    },
                    base_dir / f"low_rank_mapper_seed_{seed}.pt",
                )
            elif bname == "LearningToSelect":
                lts = LearningToSelectAdapter(
                    dim=space.dim,
                    hidden_dim=int(mcfg.get("hidden_dim", 256)),
                )
                lts_res = train_learning_to_select(
                    lts, train_ds, e_dv.ids, e_dv_np, index, bundle.qrels, tcfg  # type: ignore[arg-type]
                )
                torch.save(
                    {
                        "state_dict": lts_res.model.cpu().state_dict(),
                        "dim": space.dim,
                        "hidden_dim": int(mcfg.get("hidden_dim", 256)),
                        "trainable_params": lts.count_trainable_parameters(),
                    },
                    base_dir / f"learning_to_select_seed_{seed}.pt",
                )
            elif bname == "RawCoordinateQSEA":
                raw_variant = mcfg.get("variant", "single_gate")
                raw_qsea = RawCoordinateQSEA(
                    dim=space.dim,
                    hidden_dim=int(mcfg.get("hidden_dim", 256)),
                    v_l=space.v_l,
                    variant=raw_variant,
                    dropout=dropout,
                    init_gate_g_bias=init_gate_g_bias,
                    init_gate_r_bias=init_gate_r_bias if raw_variant == "two_gate" else None,
                )
                raw_res = train_raw_coordinate_qsea(
                    raw_qsea, raw_train_ds, e_dv.ids, e_dv_np, index, bundle.qrels, tcfg  # type: ignore[arg-type]
                )
                torch.save(
                    {
                        "state_dict": raw_res.model.cpu().state_dict(),
                        "dim": space.dim,
                        "hidden_dim": int(mcfg.get("hidden_dim", 256)),
                        "variant": raw_variant,
                        "dropout": dropout,
                        "init_gate_g_bias": init_gate_g_bias,
                        "init_gate_r_bias": init_gate_r_bias if raw_variant == "two_gate" else None,
                        "trainable_params": raw_qsea.count_trainable_parameters(),
                    },
                    base_dir / f"raw_coord_qsea_seed_{seed}.pt",
                )

        tqdm.write(
            f"[07_train_baselines] Finished all baselines for '{lang}' "
            f"(GlobalShift alpha={best_alpha:.2f}, DirectResidualMLP params={last_mlp_params} "
            f"vs Q-SEA params={qsea_param_count})."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all Q-SEA baseline aligners.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()
    run_train_baselines(load_config(args.config))


if __name__ == "__main__":
    main()
