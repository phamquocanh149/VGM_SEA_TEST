#!/usr/bin/env python3
"""Stage 07: Fit and train all required baseline aligners under identical backbone & index."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
    train_qsea,
    tune_global_shift_alpha,
)
from qsea.utils.io import EmbeddingStore, ShardedEmbeddingStore, load_config, load_json


def _make_train_config(config: dict[str, Any], seed: int) -> TrainConfig:
    tcfg = config["training"]
    lcfg = config["loss"]
    device = str(tcfg.get("device", "cpu"))
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    return TrainConfig(
        lr=float(tcfg.get("lr", 3e-4)),
        weight_decay=float(tcfg.get("weight_decay", 1e-2)),
        batch_size=int(tcfg.get("batch_size", 128)),
        warmup_epochs=int(tcfg.get("warmup_epochs", 2)),
        joint_epochs=int(tcfg.get("joint_epochs", 20)),
        early_stopping_patience=int(tcfg.get("early_stopping_patience", 5)),
        primary_metric=str(tcfg.get("primary_metric", "mrr@10")),
        device=device,
        temperature=float(lcfg.get("temperature", 0.05)),
        lambda_en=float(lcfg.get("lambda_en", 0.2)),
        lambda_coef=float(lcfg.get("lambda_coef", 0.5)),
        lambda_sel=float(lcfg.get("lambda_sel", 0.5)),
        lambda_reg=float(lcfg.get("lambda_reg", 0.05)),
        eta_sparsity=float(lcfg.get("eta_sparsity", 0.1)),
        lambda_margin=float(lcfg.get("lambda_margin", 0.0)),
        tune_gate_threshold=False,
        seed=seed,
    )


def run_train_baselines(config: dict[str, Any]) -> None:
    out_root = Path(config["output_dir"])
    mcfg = config["model"]
    enc_cfg = config.get("encoding", {})
    index_type = str(enc_cfg.get("index_type", "flat_ip"))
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
        )
        qsea_param_count = ref_qsea.count_trainable_parameters()

        # 1. GlobalShift (deterministic, tuned alpha on dev)
        gs_model, best_alpha = tune_global_shift_alpha(
            v_l=space.v_l,
            dev_query_ids=e_dv.ids,
            e_dev=e_dv_np,
            index=index,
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

        for seed in seeds:
            tcfg = _make_train_config(config, seed=seed)

            # 4. DirectResidualMLP (parameter-matched to Q-SEA)
            mlp = DirectResidualMLP(dim=space.dim, match_qsea_params=qsea_param_count)
            mlp_res = train_direct_residual_mlp(
                mlp, train_ds, e_dv.ids, e_dv_np, index, bundle.qrels, tcfg
            )
            torch.save(
                {
                    "state_dict": mlp_res.model.cpu().state_dict(),
                    "dim": space.dim,
                    "hidden_dim": mlp.hidden_dim,
                    "trainable_params": mlp.count_trainable_parameters(),
                },
                base_dir / f"direct_residual_mlp_seed_{seed}.pt",
            )

            # 5. LowRankMapper (no selector)
            lrm = LowRankMapper(
                dim=space.dim,
                hidden_dim=int(mcfg.get("hidden_dim", 256)),
                rank=space.rank,
                v_l=space.v_l,
                u_r=space.u_r,
                variant=mcfg.get("variant", "single_gate"),
            )
            lrm_res = train_low_rank_mapper(
                lrm, train_ds, e_dv.ids, e_dv_np, index, bundle.qrels, tcfg
            )
            torch.save(
                {
                    "state_dict": lrm_res.model.cpu().state_dict(),
                    "dim": space.dim,
                    "hidden_dim": int(mcfg.get("hidden_dim", 256)),
                    "rank": space.rank,
                    "variant": mcfg.get("variant", "single_gate"),
                    "trainable_params": lrm.count_trainable_parameters(),
                },
                base_dir / f"low_rank_mapper_seed_{seed}.pt",
            )

            # 6. LearningToSelectAdapter
            lts = LearningToSelectAdapter(
                dim=space.dim,
                hidden_dim=int(mcfg.get("hidden_dim", 256)),
            )
            lts_res = train_learning_to_select(
                lts, train_ds, e_dv.ids, e_dv_np, index, bundle.qrels, tcfg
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

            # 7. RawCoordinateQSEA (ablation: U_r = I_D)
            raw_qsea = RawCoordinateQSEA(
                dim=space.dim,
                hidden_dim=int(mcfg.get("hidden_dim", 256)),
                v_l=space.v_l,
                variant=mcfg.get("variant", "single_gate"),
            )
            raw_res = train_qsea(
                raw_qsea, raw_train_ds, e_dv.ids, e_dv_np, index, bundle.qrels, tcfg
            )
            torch.save(
                {
                    "state_dict": raw_res.model.cpu().state_dict(),
                    "dim": space.dim,
                    "hidden_dim": int(mcfg.get("hidden_dim", 256)),
                    "variant": mcfg.get("variant", "single_gate"),
                    "trainable_params": raw_qsea.count_trainable_parameters(),
                },
                base_dir / f"raw_coord_qsea_seed_{seed}.pt",
            )

        print(
            f"[07_train_baselines] Finished all baselines for '{lang}' "
            f"(GlobalShift alpha={best_alpha:.2f}, DirectResidualMLP params={mlp.count_trainable_parameters()} "
            f"vs Q-SEA params={qsea_param_count})."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all Q-SEA baseline aligners.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()
    run_train_baselines(load_config(args.config))


if __name__ == "__main__":
    main()
