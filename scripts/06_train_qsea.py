#!/usr/bin/env python3
"""Stage 06: Train Q-SEA (Single-Gate, Two-Gate, and/or No-Gate) across multiple seeds."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qsea.data.mmarco import load_split_bundle
from qsea.data.schemas import OracleTargets
from qsea.encoding.index import load_corpus_index
from qsea.models.qsea import GateVariant, QSEAModule
from qsea.stage_a.alignment_space import AlignmentSpace
from qsea.training.trainer import QSEATrainingDataset, TrainConfig, train_qsea
from qsea.utils.io import EmbeddingStore, ShardedEmbeddingStore, load_config, load_json, save_json


def resolve_gate_modes(config: dict[str, Any], gate_mode_arg: str | None = None) -> list[GateVariant]:
    """Resolve which Q-SEA gate variants to train from CLI arg or config."""
    if gate_mode_arg is not None:
        if gate_mode_arg == "both":
            return ["single_gate", "two_gate"]
        if gate_mode_arg in ("single_gate", "two_gate", "no_gate"):
            return [gate_mode_arg]  # type: ignore[list-item]
        raise ValueError(f"Unsupported --gate-mode '{gate_mode_arg}'.")

    mcfg = config.get("model", {})
    modes = mcfg.get("gate_modes")
    if modes:
        return [str(m) for m in modes]  # type: ignore[misc]
    return [str(mcfg.get("variant", "single_gate"))]  # type: ignore[list-item]


def _make_train_config(config: dict[str, Any], seed: int, run_label: str = "") -> TrainConfig:
    tcfg = config["training"]
    lcfg = config["loss"]
    mcfg = config["model"]
    tg_cfg = mcfg.get("two_gate", {})
    device = str(tcfg.get("device", "cpu"))
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    grid_single = tuple(
        float(x)
        for x in mcfg.get(
            "gate_threshold_grid", [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
        )
    )
    grid_g = tuple(float(x) for x in tg_cfg.get("gate_g_threshold_grid", [0.0, 0.1, 0.2, 0.3, 0.5]))
    grid_r = tuple(float(x) for x in tg_cfg.get("gate_r_threshold_grid", [0.0, 0.1, 0.2, 0.3, 0.5]))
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
        sparsity_mode=str(lcfg.get("sparsity_mode", "l1")),
        target_mask_density=float(lcfg.get("target_mask_density", 0.58)),
        lambda_margin=float(lcfg.get("lambda_margin", 0.0)),
        lambda_regret=float(lcfg.get("lambda_regret", 0.0)),
        regret_margin=float(lcfg.get("regret_margin", 0.0)),
        tune_gate_threshold=bool(mcfg.get("tune_gate_threshold", True)),
        gate_threshold_grid=grid_single,
        gate_g_threshold_grid=grid_g,
        gate_r_threshold_grid=grid_r,
        show_progress=bool(tcfg.get("show_progress", True)),
        run_label=run_label,
        seed=seed,
    )


def run_train_qsea(config: dict[str, Any], gate_mode: str | None = None) -> None:
    out_root = Path(config["output_dir"])
    mcfg = config["model"]
    tg_cfg = mcfg.get("two_gate", {})
    enc_cfg = config.get("encoding", {})
    index_type = str(enc_cfg.get("index_type", "flat_ip"))
    dropout = float(mcfg.get("dropout", 0.0))
    use_linear_skip = bool(mcfg.get("use_linear_skip", False))
    init_linear_skip_ridge = bool(mcfg.get("init_linear_skip_ridge", False))
    ridge_skip_alpha = float(mcfg.get("ridge_skip_alpha", 10.0))
    init_gate_g_bias = mcfg.get("init_gate_g_bias")
    init_gate_r_bias = mcfg.get("init_gate_r_bias")
    gate_r_confidence_features = bool(mcfg.get("gate_r_confidence_features", False))
    mask_temperature = float(mcfg.get("mask_temperature", 1.0))
    seeds = [int(s) for s in config.get("seeds", [42, 123, 2026])]
    gate_modes = resolve_gate_modes(config, gate_mode_arg=gate_mode)

    for lang in config["languages"]:
        lang_dir = out_root / lang
        emb_dir = lang_dir / "embeddings"

        bundle = load_split_bundle(lang_dir / "splits.json")
        space = AlignmentSpace.load(lang_dir / "stage_a")
        oracle_train = OracleTargets.load(str(lang_dir / "stage_b_train"))
        dev_oracle_path = lang_dir / "stage_b_dev_meta.json"
        dev_m_star = (
            OracleTargets.load(str(lang_dir / "stage_b_dev")).masks
            if dev_oracle_path.exists()
            else None
        )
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

        jobs = [(mode, seed) for mode in gate_modes for seed in seeds]
        for job_idx, (mode, seed) in enumerate(jobs, start=1):
            ckpt_dir = lang_dir / "checkpoints" / f"qsea_{mode}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"\n=== [06_train_qsea] ({job_idx}/{len(jobs)}) lang={lang} mode={mode} seed={seed} ===",
                flush=True,
            )

            tcfg = _make_train_config(config, seed=seed, run_label=f"{lang}:{mode}")
            model = QSEAModule(
                dim=space.dim,
                hidden_dim=int(mcfg.get("hidden_dim", 256)),
                rank=space.rank,
                v_l=space.v_l,
                u_r=space.u_r,
                variant=mode,
                gate_threshold=float(mcfg.get("gate_threshold", 0.0)),
                gate_g_threshold=float(tg_cfg.get("gate_g_threshold", 0.0))
                if mode == "two_gate"
                else None,
                gate_r_threshold=float(tg_cfg.get("gate_r_threshold", 0.0))
                if mode == "two_gate"
                else None,
                dropout=dropout,
                init_gate_g_bias=init_gate_g_bias,
                init_gate_r_bias=init_gate_r_bias if mode == "two_gate" else None,
                gate_r_confidence_features=(gate_r_confidence_features and mode == "two_gate"),
                use_linear_skip=use_linear_skip,
                mask_temperature=mask_temperature,
            )
            if use_linear_skip and init_linear_skip_ridge:
                model.init_linear_skip_from_ridge(
                    e_train=e_tr_np,
                    a_star_train=oracle_train.a_star,
                    alpha=ridge_skip_alpha,
                )

            result = train_qsea(
                model=model,
                train_dataset=train_ds,
                dev_query_ids=e_dv.ids,
                e_dev=e_dv_np,
                index=index,  # type: ignore[arg-type]
                qrels=bundle.qrels,
                cfg=tcfg,
                dev_m_star=dev_m_star,
            )
            ckpt_path = ckpt_dir / f"seed_{seed}.pt"
            torch.save(
                {
                    "state_dict": result.model.cpu().state_dict(),
                    "dim": space.dim,
                    "hidden_dim": int(mcfg.get("hidden_dim", 256)),
                    "rank": space.rank,
                    "variant": mode,
                    "gate_threshold": float(result.extra.get("tuned_gate_threshold", 0.0)),
                    "gate_g_threshold": float(result.extra.get("tuned_gate_g_threshold", 0.0)),
                    "gate_r_threshold": float(result.extra.get("tuned_gate_r_threshold", 0.0)),
                    "dropout": dropout,
                    "init_gate_g_bias": init_gate_g_bias,
                    "init_gate_r_bias": init_gate_r_bias if mode == "two_gate" else None,
                    "gate_r_confidence_features": (gate_r_confidence_features and mode == "two_gate"),
                    "use_linear_skip": use_linear_skip,
                    "mask_temperature": mask_temperature,
                    "trainable_params": result.model.count_trainable_parameters(),
                    "best_dev_metric": result.best_dev_metric,
                    "best_epoch": result.best_epoch,
                    "seed": seed,
                },
                ckpt_path,
            )
            save_json(
                {
                    "variant": mode,
                    "seed": seed,
                    "best_dev_metric": result.best_dev_metric,
                    "best_epoch": result.best_epoch,
                    "tuned_gate_threshold": result.extra.get("tuned_gate_threshold", 0.0),
                    "tuned_gate_g_threshold": result.extra.get("tuned_gate_g_threshold", 0.0),
                    "tuned_gate_r_threshold": result.extra.get("tuned_gate_r_threshold", 0.0),
                    "use_linear_skip": use_linear_skip,
                    "gate_r_confidence_features": (gate_r_confidence_features and mode == "two_gate"),
                    "mask_temperature": mask_temperature,
                    "trainable_params": result.model.count_trainable_parameters(),
                    "dev_diagnostics": result.extra.get("dev_diagnostics", {}),
                    "history": result.history,
                },
                ckpt_dir / f"seed_{seed}_meta.json",
            )
            dev_diag = result.extra.get("dev_diagnostics", {})
            if mode == "two_gate":
                print(
                    f"[06_train_qsea:{mode}] '{lang}' seed={seed}: "
                    f"best_dev_{tcfg.primary_metric}={result.best_dev_metric:.4f} "
                    f"(epoch={result.best_epoch}, "
                    f"theta_g={result.extra.get('tuned_gate_g_threshold', 0.0):.2f}, "
                    f"theta_r={result.extra.get('tuned_gate_r_threshold', 0.0):.2f}, "
                    f"rho={dev_diag.get('mean_residual_share', 0.0):.3f}, "
                    f"corr={dev_diag.get('corr_gamma_g_gamma_r', 0.0):+.3f}, "
                    f"params={result.model.count_trainable_parameters()})",
                    flush=True,
                )
            else:
                print(
                    f"[06_train_qsea:{mode}] '{lang}' seed={seed}: "
                    f"best_dev_{tcfg.primary_metric}={result.best_dev_metric:.4f} "
                    f"(epoch={result.best_epoch}, "
                    f"theta={result.extra.get('tuned_gate_threshold', 0.0):.2f}, "
                    f"params={result.model.count_trainable_parameters()})",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Q-SEA Stage C model(s).")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--gate-mode",
        type=str,
        default=None,
        choices=["single_gate", "two_gate", "no_gate", "both"],
        help="Override gate variant(s) to train (default: use config model.gate_modes).",
    )
    args = parser.parse_args()
    run_train_qsea(load_config(args.config), gate_mode=args.gate_mode)


if __name__ == "__main__":
    main()
