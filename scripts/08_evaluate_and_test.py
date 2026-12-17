#!/usr/bin/env python3
"""Stage 08: Evaluate Q-SEA (Single-Gate & Two-Gate) vs. all baselines with bootstrap CIs & diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qsea.data.mmarco import load_split_bundle
from qsea.data.schemas import OracleTargets
from qsea.encoding.index import FaissIndex, load_corpus_index
from qsea.evaluation.metrics import (
    compute_alignment_diagnostics,
    compute_qsea_gate_and_mask_diagnostics,
    evaluate_rankings,
    extract_post_threshold_gate_arrays,
    summarize_pooled_gate_arrays,
)
from qsea.evaluation.stats import (
    aggregate_multi_seed_metrics,
    holm_bonferroni_correction,
    paired_bootstrap_test,
)
from qsea.models.base import BaseQueryAligner
from qsea.models.baselines import (
    DirectResidualMLP,
    FrozenRetriever,
    GlobalShift,
    LearningToSelectAdapter,
    LowRankMapper,
    ProcrustesAffine,
    RandomSelectorQSEA,
    RawCoordinateQSEA,
    TranslateToENEval,
)
from qsea.models.qsea import QSEAModule
from qsea.stage_a.alignment_space import AlignmentSpace
from qsea.utils.io import EmbeddingStore, load_config, save_json

QSEA_SINGLE_LABEL = "Q-SEA (Single-Gate)"
QSEA_TWO_LABEL = "Q-SEA (Two-Gate)"
QSEA_NOGATE_LABEL = "Q-SEA (No-Gate)"


def _load_qsea(ckpt_path: Path, space: AlignmentSpace) -> QSEAModule:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    variant = payload.get("variant", "single_gate")
    model = QSEAModule(
        dim=int(payload["dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        rank=int(payload["rank"]),
        v_l=space.v_l,
        u_r=space.u_r,
        variant=variant,
        gate_threshold=float(payload.get("gate_threshold", 0.0)),
        gate_g_threshold=float(payload.get("gate_g_threshold", payload.get("gate_threshold", 0.0))),
        gate_r_threshold=float(payload.get("gate_r_threshold", payload.get("gate_threshold", 0.0))),
        dropout=float(payload.get("dropout", 0.0)),
        init_gate_g_bias=payload.get("init_gate_g_bias"),
        init_gate_r_bias=payload.get("init_gate_r_bias"),
        gate_r_confidence_features=bool(payload.get("gate_r_confidence_features", False)),
        use_linear_skip=bool(payload.get("use_linear_skip", False)),
        mask_temperature=float(payload.get("mask_temperature", 1.0)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def _find_qsea_ckpt(ckpt_root: Path, mode: str, seed: int) -> Path | None:
    preferred = ckpt_root / f"qsea_{mode}" / f"seed_{seed}.pt"
    if preferred.exists():
        return preferred
    # Backward-compatible fallback for single_gate saved under checkpoints/qsea/
    if mode == "single_gate":
        legacy = ckpt_root / "qsea" / f"seed_{seed}.pt"
        if legacy.exists():
            return legacy
    return None


def _eval_model(
    model: BaseQueryAligner,
    query_ids: list[str],
    e_test: np.ndarray,
    z_test: np.ndarray | None,
    index: FaissIndex,
    qrels: dict[str, list[str]],
    base_primary_scores: dict[str, float],
    en_primary_mean: float | None,
    primary_metric: str,
    top_k: int,
    harm_delta: float,
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, float | None]]:
    aligned = model.transform_numpy(e_test, device="cpu")
    _, doc_lists = index.search_ids(aligned, top_k=top_k)
    res = evaluate_rankings(query_ids, doc_lists, qrels, ndcg_k=10, mrr_k=10, recall_k=100)
    diag = compute_alignment_diagnostics(
        model=model,
        e_orig=e_test,
        e_aligned=aligned,
        model_primary_scores=res.per_query[primary_metric],
        base_primary_scores=base_primary_scores,
        en_primary_score=en_primary_mean,
        z_en=z_test,
        harm_delta=harm_delta,
        device="cpu",
    )
    return res.metrics, res.per_query, diag


def _mean_diag(diags: list[dict[str, float | None]], key: str) -> float | None:
    vals = [float(d[key]) for d in diags if d.get(key) is not None and np.isfinite(float(d[key]))]
    if not vals:
        return None
    return float(np.mean(vals))


def _fmt_opt(val: float | None, fmt: str = ".4f") -> str:
    return "—" if val is None else format(val, fmt)


def run_evaluation(config: dict[str, Any], gate_mode: str | None = None) -> dict[str, Any]:
    out_root = Path(config["output_dir"])
    ecfg = config.get("evaluation", {})
    top_k = int(ecfg.get("top_k", 100))
    n_bootstrap = int(ecfg.get("n_bootstrap", 10_000))
    harm_delta = float(ecfg.get("harm_delta", 0.0))
    alpha = float(ecfg.get("alpha", 0.05))
    primary_metric = str(config.get("training", {}).get("primary_metric", "mrr@10"))
    index_type = str(config.get("encoding", {}).get("index_type", "flat_ip"))
    seeds = [int(s) for s in config.get("seeds", [42, 123, 2026])]
    languages = list(config["languages"])

    if gate_mode == "single_gate":
        active_qsea_modes = [("single_gate", QSEA_SINGLE_LABEL)]
    elif gate_mode == "two_gate":
        active_qsea_modes = [("two_gate", QSEA_TWO_LABEL)]
    elif gate_mode == "no_gate":
        active_qsea_modes = [("no_gate", QSEA_NOGATE_LABEL)]
    else:
        active_qsea_modes = [
            ("single_gate", QSEA_SINGLE_LABEL),
            ("two_gate", QSEA_TWO_LABEL),
            ("no_gate", QSEA_NOGATE_LABEL),
        ]

    model_order = [
        "FrozenRetriever",
        "GlobalShift",
        "Procrustes",
        "RidgeAffine",
        "DirectResidualMLP",
        "LowRankMapper",
        "RandomSelectorQSEA",
        "LearningToSelect",
        "RawCoordinateQSEA",
        QSEA_SINGLE_LABEL,
        QSEA_TWO_LABEL,
        QSEA_NOGATE_LABEL,
        "TranslateToEN (Ref)",
    ]

    per_model_lang_seeds: dict[str, dict[str, list[dict[str, float]]]] = {
        m: {lang: [] for lang in languages} for m in model_order
    }
    pooled_per_query: dict[str, dict[str, dict[str, float]]] = {
        m: {primary_metric: {}, "ndcg@10": {}} for m in model_order
    }
    diagnostics_store: dict[str, dict[str, list[dict[str, float | None]]]] = {
        m: {lang: [] for lang in languages} for m in model_order
    }
    dev_qsea_diagnostics: dict[str, dict[str, list[dict[str, float | None]]]] = {
        label: {lang: [] for lang in languages} for _, label in active_qsea_modes
    }
    pooled_gate_buffers: dict[str, dict[str, list[np.ndarray]]] = {
        label: {"gg": [], "gr": [], "rho": [], "m": []} for _, label in active_qsea_modes
    }

    for lang in languages:
        lang_dir = out_root / lang
        emb_dir = lang_dir / "embeddings"
        ckpt_root = lang_dir / "checkpoints"
        bundle = load_split_bundle(lang_dir / "splits.json")
        space = AlignmentSpace.load(lang_dir / "stage_a")
        enc_cfg = config.get("encoding", {})
        index, corpus_store = load_corpus_index(
            emb_dir=emb_dir,
            index_type=index_type,
            corpus_cache_dir=enc_cfg.get("corpus_cache_dir"),
            device=enc_cfg.get("device"),
            doc_chunk_size=int(enc_cfg.get("search_doc_chunk_size", 100_000)),
        )

        e_te_store = EmbeddingStore.load(emb_dir, "queries_src_test", mmap_mode="r")
        e_te = np.asarray(e_te_store.embeddings, dtype=np.float32)
        test_qids = e_te_store.ids

        # Load dev queries & dev oracle masks (for dev mask_auroc / mask_f1 diagnostics)
        e_dv_path = emb_dir / "queries_src_dev.npy"
        e_dv = (
            np.asarray(EmbeddingStore.load(emb_dir, "queries_src_dev", mmap_mode="r").embeddings, dtype=np.float32)
            if e_dv_path.exists()
            else None
        )
        dev_oracle_meta = lang_dir / "stage_b_dev_meta.json"
        dev_m_star = (
            OracleTargets.load(str(lang_dir / "stage_b_dev")).masks
            if dev_oracle_meta.exists()
            else None
        )

        en_test_path = emb_dir / "queries_en_test.npy"
        z_te: np.ndarray | None = None
        if en_test_path.exists():
            z_te_store = EmbeddingStore.load(emb_dir, "queries_en_test", mmap_mode="r")
            z_te = np.asarray(z_te_store.embeddings, dtype=np.float32)

        # 1. FrozenRetriever baseline
        frozen = FrozenRetriever()
        frozen_aligned = frozen.transform_numpy(e_te, device="cpu")
        _, frozen_docs = index.search_ids(frozen_aligned, top_k=top_k)
        frozen_res = evaluate_rankings(test_qids, frozen_docs, bundle.qrels)
        base_primary = frozen_res.per_query[primary_metric]

        # TranslateToEN reference (upper benchmark)
        en_primary_mean: float | None = None
        if z_te is not None:
            t_en = TranslateToENEval({q: z_te[i] for i, q in enumerate(test_qids)})
            en_vecs = t_en.get_embeddings(test_qids)
            _, en_docs = index.search_ids(en_vecs, top_k=top_k)
            en_res = evaluate_rankings(test_qids, en_docs, bundle.qrels)
            en_primary_mean = en_res.metrics[primary_metric]
            en_diag = compute_alignment_diagnostics(
                model=None,
                e_orig=e_te,
                e_aligned=en_vecs,
                model_primary_scores=en_res.per_query[primary_metric],
                base_primary_scores=base_primary,
                en_primary_score=en_primary_mean,
                z_en=z_te,
                harm_delta=harm_delta,
            )
            for _ in seeds:
                per_model_lang_seeds["TranslateToEN (Ref)"][lang].append(
                    {
                        **en_res.metrics,
                        "harm_rate": float(en_diag["harm_rate"] or 0.0),
                        "recovery_rate": float(en_diag["recovery_rate"] or 0.0),
                    }
                )
                diagnostics_store["TranslateToEN (Ref)"][lang].append(en_diag)
            for qid in en_res.per_query[primary_metric]:
                key = f"{lang}:{qid}"
                pooled_per_query["TranslateToEN (Ref)"][primary_metric][key] = en_res.per_query[primary_metric][qid]
                pooled_per_query["TranslateToEN (Ref)"]["ndcg@10"][key] = en_res.per_query["ndcg@10"][qid]

        frozen_diag = compute_alignment_diagnostics(
            model=frozen,
            e_orig=e_te,
            e_aligned=frozen_aligned,
            model_primary_scores=base_primary,
            base_primary_scores=base_primary,
            en_primary_score=en_primary_mean,
            z_en=z_te,
            harm_delta=harm_delta,
        )
        for _ in seeds:
            per_model_lang_seeds["FrozenRetriever"][lang].append(
                {**frozen_res.metrics, "harm_rate": 0.0, "recovery_rate": 0.0}
            )
            diagnostics_store["FrozenRetriever"][lang].append(frozen_diag)
        for qid in base_primary:
            key = f"{lang}:{qid}"
            pooled_per_query["FrozenRetriever"][primary_metric][key] = base_primary[qid]
            pooled_per_query["FrozenRetriever"]["ndcg@10"][key] = frozen_res.per_query["ndcg@10"][qid]

        # Deterministic baselines: GlobalShift, Procrustes, RidgeAffine
        base_dir = ckpt_root / "baselines"
        det_models: dict[str, BaseQueryAligner] = {}

        if (base_dir / "global_shift.pt").exists():
            gs_ckpt = torch.load(base_dir / "global_shift.pt", map_location="cpu", weights_only=True)
            gs_m = GlobalShift(v_l=space.v_l, alpha=float(gs_ckpt["alpha"]))
            gs_m.load_state_dict(gs_ckpt["state_dict"])
            det_models["GlobalShift"] = gs_m

        for name, fname, mode in (
            ("Procrustes", "procrustes.pt", "procrustes"),
            ("RidgeAffine", "ridge_affine.pt", "ridge_affine"),
        ):
            p_path = base_dir / fname
            if p_path.exists():
                p_ckpt = torch.load(p_path, map_location="cpu", weights_only=True)
                pm = ProcrustesAffine(dim=int(p_ckpt["dim"]), mode=mode)
                pm.load_state_dict(p_ckpt["state_dict"])
                det_models[name] = pm

        for name, model in det_models.items():
            mets, pq, diag = _eval_model(
                model, test_qids, e_te, z_te, index, bundle.qrels,
                base_primary, en_primary_mean, primary_metric, top_k, harm_delta
            )
            for _ in seeds:
                per_model_lang_seeds[name][lang].append(
                    {
                        **mets,
                        "harm_rate": float(diag["harm_rate"] or 0.0),
                        "recovery_rate": float(diag["recovery_rate"] or 0.0),
                    }
                )
                diagnostics_store[name][lang].append(diag)
            for qid in pq[primary_metric]:
                key = f"{lang}:{qid}"
                pooled_per_query[name][primary_metric][key] = pq[primary_metric][qid]
                pooled_per_query[name]["ndcg@10"][key] = pq["ndcg@10"][qid]

        # Multi-seed neural models
        neural_names = [
            "DirectResidualMLP",
            "LowRankMapper",
            "RandomSelectorQSEA",
            "LearningToSelect",
            "RawCoordinateQSEA",
            QSEA_SINGLE_LABEL,
            QSEA_TWO_LABEL,
            QSEA_NOGATE_LABEL,
        ]
        seed_pq_accum: dict[str, dict[str, dict[str, list[float]]]] = {
            name: {primary_metric: {}, "ndcg@10": {}} for name in neural_names
        }

        for seed in seeds:
            seed_models: dict[str, BaseQueryAligner] = {}

            # Load available Q-SEA variants
            loaded_qsea_for_rand: QSEAModule | None = None
            for mode, label in active_qsea_modes:
                ckpt_path = _find_qsea_ckpt(ckpt_root, mode, seed)
                if ckpt_path is not None:
                    qsea_m = _load_qsea(ckpt_path, space)
                    seed_models[label] = qsea_m
                    if mode == "single_gate" or loaded_qsea_for_rand is None:
                        loaded_qsea_for_rand = qsea_m
                    gg_t, gr_t, rho_t, m_t = extract_post_threshold_gate_arrays(
                        model=qsea_m, e_orig=e_te, device="cpu"
                    )
                    pooled_gate_buffers[label]["gg"].append(gg_t)
                    pooled_gate_buffers[label]["gr"].append(gr_t)
                    pooled_gate_buffers[label]["rho"].append(rho_t)
                    pooled_gate_buffers[label]["m"].append(m_t)
                    if e_dv is not None:
                        d_diag = compute_qsea_gate_and_mask_diagnostics(
                            model=qsea_m,
                            e_orig=e_dv,
                            m_star=dev_m_star,
                            device="cpu",
                        )
                        dev_qsea_diagnostics[label][lang].append(d_diag)

            if loaded_qsea_for_rand is not None:
                with torch.inference_mode():
                    q_out = loaded_qsea_for_rand.forward(torch.from_numpy(e_te))
                    mean_mask_prob = float(q_out.m.mean().item())
                seed_models["RandomSelectorQSEA"] = RandomSelectorQSEA(
                    loaded_qsea_for_rand, keep_prob=mean_mask_prob, continuous=False, seed=seed
                )

            mlp_path = base_dir / f"direct_residual_mlp_seed_{seed}.pt"
            if mlp_path.exists():
                mlp_ckpt = torch.load(mlp_path, map_location="cpu", weights_only=True)
                mlp_m = DirectResidualMLP(dim=int(mlp_ckpt["dim"]), hidden_dim=int(mlp_ckpt["hidden_dim"]))
                mlp_m.load_state_dict(mlp_ckpt["state_dict"])
                seed_models["DirectResidualMLP"] = mlp_m

            lrm_path = base_dir / f"low_rank_mapper_seed_{seed}.pt"
            if lrm_path.exists():
                lrm_ckpt = torch.load(lrm_path, map_location="cpu", weights_only=True)
                lrm_m = LowRankMapper(
                    dim=int(lrm_ckpt["dim"]),
                    hidden_dim=int(lrm_ckpt["hidden_dim"]),
                    rank=int(lrm_ckpt["rank"]),
                    v_l=space.v_l,
                    u_r=space.u_r,
                    variant=lrm_ckpt.get("variant", "single_gate"),
                    dropout=float(lrm_ckpt.get("dropout", 0.0)),
                    init_gate_g_bias=lrm_ckpt.get("init_gate_g_bias"),
                    init_gate_r_bias=lrm_ckpt.get("init_gate_r_bias"),
                    use_linear_skip=bool(lrm_ckpt.get("use_linear_skip", False)),
                )
                lrm_m.load_state_dict(lrm_ckpt["state_dict"])
                seed_models["LowRankMapper"] = lrm_m

            lts_path = base_dir / f"learning_to_select_seed_{seed}.pt"
            if lts_path.exists():
                lts_ckpt = torch.load(lts_path, map_location="cpu", weights_only=True)
                lts_m = LearningToSelectAdapter(dim=int(lts_ckpt["dim"]), hidden_dim=int(lts_ckpt["hidden_dim"]))
                lts_m.load_state_dict(lts_ckpt["state_dict"])
                seed_models["LearningToSelect"] = lts_m

            raw_path = base_dir / f"raw_coord_qsea_seed_{seed}.pt"
            if raw_path.exists():
                raw_ckpt = torch.load(raw_path, map_location="cpu", weights_only=True)
                raw_m = RawCoordinateQSEA(
                    dim=int(raw_ckpt["dim"]),
                    hidden_dim=int(raw_ckpt["hidden_dim"]),
                    v_l=space.v_l,
                    variant=raw_ckpt.get("variant", "single_gate"),
                    dropout=float(raw_ckpt.get("dropout", 0.0)),
                    init_gate_g_bias=raw_ckpt.get("init_gate_g_bias"),
                    init_gate_r_bias=raw_ckpt.get("init_gate_r_bias"),
                    gate_r_confidence_features=bool(raw_ckpt.get("gate_r_confidence_features", False)),
                    use_linear_skip=bool(raw_ckpt.get("use_linear_skip", False)),
                    mask_temperature=float(raw_ckpt.get("mask_temperature", 1.0)),
                )
                raw_m.load_state_dict(raw_ckpt["state_dict"])
                seed_models["RawCoordinateQSEA"] = raw_m

            for name, model in seed_models.items():
                mets, pq, diag = _eval_model(
                    model, test_qids, e_te, z_te, index, bundle.qrels,
                    base_primary, en_primary_mean, primary_metric, top_k, harm_delta
                )
                per_model_lang_seeds[name][lang].append(
                    {
                        **mets,
                        "harm_rate": float(diag["harm_rate"] or 0.0),
                        "recovery_rate": float(diag["recovery_rate"] or 0.0),
                    }
                )
                diagnostics_store[name][lang].append(diag)
                for qid in pq[primary_metric]:
                    seed_pq_accum[name][primary_metric].setdefault(qid, []).append(pq[primary_metric][qid])
                    seed_pq_accum[name]["ndcg@10"].setdefault(qid, []).append(pq["ndcg@10"][qid])

        for name, acc in seed_pq_accum.items():
            for qid, vals in acc[primary_metric].items():
                key = f"{lang}:{qid}"
                pooled_per_query[name][primary_metric][key] = float(np.mean(vals))
                pooled_per_query[name]["ndcg@10"][key] = float(np.mean(acc["ndcg@10"][qid]))

    # Multi-seed aggregation per model
    aggregated: dict[str, Any] = {}
    for name in model_order:
        if any(per_model_lang_seeds[name][l] for l in languages):
            aggregated[name] = aggregate_multi_seed_metrics(per_model_lang_seeds[name])

    # Primary reference model for main-table delta column (prefer Two-Gate if available, else Single-Gate)
    ref_qsea_name = (
        QSEA_SINGLE_LABEL
        if pooled_per_query[QSEA_SINGLE_LABEL][primary_metric]
        else (QSEA_TWO_LABEL if pooled_per_query[QSEA_TWO_LABEL][primary_metric] else QSEA_NOGATE_LABEL)
    )

    compared_baselines = [
        m for m in model_order
        if m not in (ref_qsea_name, "TranslateToEN (Ref)") and pooled_per_query[m][primary_metric]
    ]
    bootstrap_results: dict[str, dict[str, Any]] = {}
    raw_p_primary: list[float] = []
    raw_p_ndcg: list[float] = []

    for base_name in compared_baselines:
        res_p = paired_bootstrap_test(
            pooled_per_query[ref_qsea_name][primary_metric],
            pooled_per_query[base_name][primary_metric],
            n_resamples=n_bootstrap,
            seed=seeds[0],
            alpha=alpha,
        )
        res_n = paired_bootstrap_test(
            pooled_per_query[ref_qsea_name]["ndcg@10"],
            pooled_per_query[base_name]["ndcg@10"],
            n_resamples=n_bootstrap,
            seed=seeds[0],
            alpha=alpha,
        )
        raw_p_primary.append(res_p.p_value)
        raw_p_ndcg.append(res_n.p_value)
        bootstrap_results[base_name] = {
            primary_metric: res_p.__dict__,
            "ndcg@10": res_n.__dict__,
        }

    if compared_baselines:
        adj_p_primary, rej_primary = holm_bonferroni_correction(raw_p_primary, alpha=alpha)
        adj_p_ndcg, rej_ndcg = holm_bonferroni_correction(raw_p_ndcg, alpha=alpha)
        for idx, base_name in enumerate(compared_baselines):
            bootstrap_results[base_name][primary_metric]["holm_p_value"] = adj_p_primary[idx]
            bootstrap_results[base_name][primary_metric]["holm_significant"] = rej_primary[idx]
            bootstrap_results[base_name]["ndcg@10"]["holm_p_value"] = adj_p_ndcg[idx]
            bootstrap_results[base_name]["ndcg@10"]["holm_significant"] = rej_ndcg[idx]

    # Dedicated Head-to-Head Paired Bootstrap Table: Q-SEA (Two-Gate) vs key targets
    two_gate_h2h: dict[str, dict[str, Any]] = {}
    h2h_targets = [
        t for t in (QSEA_SINGLE_LABEL, "FrozenRetriever", "GlobalShift", "LowRankMapper")
        if pooled_per_query[QSEA_TWO_LABEL][primary_metric] and pooled_per_query[t][primary_metric]
    ]
    if h2h_targets:
        h2h_raw_p_prim: list[float] = []
        h2h_raw_p_ndcg: list[float] = []
        for target in h2h_targets:
            rp = paired_bootstrap_test(
                pooled_per_query[QSEA_TWO_LABEL][primary_metric],
                pooled_per_query[target][primary_metric],
                n_resamples=n_bootstrap,
                seed=seeds[0],
                alpha=alpha,
            )
            rn = paired_bootstrap_test(
                pooled_per_query[QSEA_TWO_LABEL]["ndcg@10"],
                pooled_per_query[target]["ndcg@10"],
                n_resamples=n_bootstrap,
                seed=seeds[0],
                alpha=alpha,
            )
            h2h_raw_p_prim.append(rp.p_value)
            h2h_raw_p_ndcg.append(rn.p_value)
            two_gate_h2h[target] = {
                primary_metric: rp.__dict__,
                "ndcg@10": rn.__dict__,
            }
        adj_hp, rej_hp = holm_bonferroni_correction(h2h_raw_p_prim, alpha=alpha)
        adj_hn, rej_hn = holm_bonferroni_correction(h2h_raw_p_ndcg, alpha=alpha)
        for idx, target in enumerate(h2h_targets):
            two_gate_h2h[target][primary_metric]["holm_p_value"] = adj_hp[idx]
            two_gate_h2h[target][primary_metric]["holm_significant"] = rej_hp[idx]
            two_gate_h2h[target]["ndcg@10"]["holm_p_value"] = adj_hn[idx]
            two_gate_h2h[target]["ndcg@10"]["holm_significant"] = rej_hn[idx]

    # Build Markdown comparison table
    md_lines = [
        f"# Q-SEA vs. Baselines Evaluation Report (Macro-Average across {', '.join(languages)}, {len(seeds)} seeds)",
        "",
        "| Model | nDCG@10 (mean ± std) | MRR@10 (mean ± std) | Recall@100 (mean ± std) | HarmRate ↓ | RecoveryRate ↑ | Latency p50/p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in model_order:
        if name not in aggregated:
            continue
        macro = aggregated[name]["macro_average"]
        ndcg = macro["ndcg@10"]
        mrr = macro["mrr@10"]
        rec = macro["recall@100"]
        hr = macro["harm_rate"]
        rr = macro["recovery_rate"]
        all_diags = [d for l in languages for d in diagnostics_store[name][l]]
        p50 = _mean_diag(all_diags, "latency_p50_ms")
        p95 = _mean_diag(all_diags, "latency_p95_ms")
        lat_str = f"{p50:.3f} / {p95:.3f}" if (p50 is not None and p95 is not None) else "—"
        md_lines.append(
            f"| {name} | {ndcg['mean']:.4f} ± {ndcg['std']:.4f} | "
            f"{mrr['mean']:.4f} ± {mrr['std']:.4f} | "
            f"{rec['mean']:.4f} ± {rec['std']:.4f} | "
            f"{hr['mean']:.4f} | {rr['mean']:.4f} | {lat_str} |"
        )

    # Dedicated Head-to-Head Paired Bootstrap Table for Q-SEA (Two-Gate)
    if two_gate_h2h:
        md_lines.extend(
            [
                "",
                f"## Head-to-Head Paired Bootstrap: `{QSEA_TWO_LABEL}` vs. Comparators (`n_resamples={n_bootstrap}`, 95% CI, Holm-Bonferroni)",
                "",
                f"| Comparator | Δ{primary_metric} [95% CI] | Raw $p$ | Holm $p$ | ΔnDCG@10 [95% CI] | Holm $p$ (nDCG@10) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for target in h2h_targets:
            bp = two_gate_h2h[target][primary_metric]
            bn = two_gate_h2h[target]["ndcg@10"]
            sig_p = "*" if bp["holm_significant"] else ""
            sig_n = "*" if bn["holm_significant"] else ""
            md_lines.append(
                f"| {target} | {bp['mean_delta']:+.4f} [{bp['ci_low']:+.4f}, {bp['ci_high']:+.4f}] | "
                f"{bp['p_value']:.4f} | {bp['holm_p_value']:.4f}{sig_p} | "
                f"{bn['mean_delta']:+.4f} [{bn['ci_low']:+.4f}, {bn['ci_high']:+.4f}] | "
                f"{bn['holm_p_value']:.4f}{sig_n} |"
            )

    # Dedicated Gate & Mask Diagnostics Summary (Test + Dev)
    qsea_diag_summary: dict[str, dict[str, float | None]] = {}
    qsea_labels_present = [
        label for _, label in active_qsea_modes if label in aggregated
    ]
    if qsea_labels_present:
        md_lines.extend(
            [
                "",
                "## Q-SEA Gate & Mask Diagnostics Summary",
                "",
                "| Variant | Params | $\\gamma_g$ mean ± std (p10/p50/p90) | $\\gamma_r$ mean ± std (p10/p50/p90) | corr($\\gamma_g, \\gamma_r$) | Mean $\\rho$ (Res. Share) | Frac($\\gamma_r < 0.1$) | Dev Mask AUROC | Dev Mask F1 | Active Dirs (Test/Dev) | Mask Median |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label in qsea_labels_present:
            t_diags = [d for l in languages for d in diagnostics_store[label][l]]
            d_diags = [d for l in languages for d in dev_qsea_diagnostics.get(label, {}).get(l, [])]
            buf = pooled_gate_buffers[label]
            pooled_gate_stats = summarize_pooled_gate_arrays(
                gamma_g_arrays=buf["gg"],
                gamma_r_arrays=buf["gr"],
                rho_arrays=buf["rho"],
                mask_arrays=buf["m"],
            )
            summary_row: dict[str, float | None] = {
                "trainable_params": _mean_diag(t_diags, "trainable_params"),
                "memory_footprint_kb": _mean_diag(t_diags, "memory_footprint_kb"),
                "latency_p50_ms": _mean_diag(t_diags, "latency_p50_ms"),
                "latency_p95_ms": _mean_diag(t_diags, "latency_p95_ms"),
                "mean_shift_norm": _mean_diag(t_diags, "mean_shift_norm"),
                "gamma_g_mean": pooled_gate_stats["gamma_g_mean"],
                "gamma_g_std": pooled_gate_stats["gamma_g_std"],
                "gamma_g_p10": pooled_gate_stats["gamma_g_p10"],
                "gamma_g_p50": pooled_gate_stats["gamma_g_p50"],
                "gamma_g_p90": pooled_gate_stats["gamma_g_p90"],
                "gamma_r_mean": pooled_gate_stats["gamma_r_mean"],
                "gamma_r_std": pooled_gate_stats["gamma_r_std"],
                "gamma_r_p10": pooled_gate_stats["gamma_r_p10"],
                "gamma_r_p50": pooled_gate_stats["gamma_r_p50"],
                "gamma_r_p90": pooled_gate_stats["gamma_r_p90"],
                "corr_gamma_g_gamma_r": pooled_gate_stats["corr_gamma_g_gamma_r"],
                "mean_residual_share": pooled_gate_stats["mean_residual_share"],
                "frac_gamma_r_below_0.1": pooled_gate_stats["frac_gamma_r_below_0.1"],
                "test_mean_active_dirs": pooled_gate_stats["mean_active_dirs"],
                "test_mask_median": pooled_gate_stats["mask_median"],
                "dev_mask_auroc": _mean_diag(d_diags, "mask_auroc"),
                "dev_mask_f1": _mean_diag(d_diags, "mask_f1"),
                "dev_mean_active_dirs": _mean_diag(d_diags, "mean_active_dirs"),
                "dev_mask_median": _mean_diag(d_diags, "mask_median"),
            }
            qsea_diag_summary[label] = summary_row
            params_str = f"{int(summary_row['trainable_params'] or 0):,}"
            gg_str = (
                f"{_fmt_opt(summary_row['gamma_g_mean'], '.3f')} ± {_fmt_opt(summary_row['gamma_g_std'], '.3f')} "
                f"({_fmt_opt(summary_row['gamma_g_p10'], '.2f')}/{_fmt_opt(summary_row['gamma_g_p50'], '.2f')}/{_fmt_opt(summary_row['gamma_g_p90'], '.2f')})"
            )
            gr_str = (
                f"{_fmt_opt(summary_row['gamma_r_mean'], '.3f')} ± {_fmt_opt(summary_row['gamma_r_std'], '.3f')} "
                f"({_fmt_opt(summary_row['gamma_r_p10'], '.2f')}/{_fmt_opt(summary_row['gamma_r_p50'], '.2f')}/{_fmt_opt(summary_row['gamma_r_p90'], '.2f')})"
            )
            active_str = (
                f"{_fmt_opt(summary_row['test_mean_active_dirs'], '.2f')} / "
                f"{_fmt_opt(summary_row['dev_mean_active_dirs'], '.2f')}"
            )
            md_lines.append(
                f"| {label} | {params_str} | {gg_str} | {gr_str} | "
                f"{_fmt_opt(summary_row['corr_gamma_g_gamma_r'], '+.4f')} | "
                f"{_fmt_opt(summary_row['mean_residual_share'], '.4f')} | "
                f"{_fmt_opt(summary_row['frac_gamma_r_below_0.1'], '.4f')} | "
                f"{_fmt_opt(summary_row['dev_mask_auroc'], '.4f')} | "
                f"{_fmt_opt(summary_row['dev_mask_f1'], '.4f')} | "
                f"{active_str} | {_fmt_opt(summary_row['test_mask_median'], '.3f')} |"
            )

    report_md = "\n".join(md_lines) + "\n"
    (out_root / "evaluation_report.md").write_text(report_md, encoding="utf-8")

    summary = {
        "primary_metric": primary_metric,
        "languages": languages,
        "seeds": seeds,
        "aggregated": aggregated,
        "paired_bootstrap_qsea_vs_baselines": bootstrap_results,
        "head_to_head_two_gate_bootstrap": two_gate_h2h,
        "qsea_gate_and_mask_diagnostics": qsea_diag_summary,
        "diagnostics": diagnostics_store,
        "dev_qsea_diagnostics": dev_qsea_diagnostics,
    }
    save_json(summary, out_root / "evaluation_summary.json")
    print(report_md)
    return summary


def run_xor_ood_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    """Run pure-inference OOD XOR-Retrieve evaluation (R@2kt, R@5kt; no parallel EN queries)."""
    from qsea.data.xor_retrieve import load_wiki_passages, load_xor_queries
    from qsea.encoding.encoder import BackboneEncoder
    from qsea.evaluation.metrics import evaluate_xor_retrieve

    out_root = Path(config["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    dcfg = config["data"]
    ecfg = config.get("evaluation", {})
    enc_cfg = config.get("encoding", {})
    ckpt_root = Path(config["checkpoint_root"])
    token_budgets = tuple(int(b) for b in dcfg.get("token_budgets", [2000, 5000]))
    top_k = int(ecfg.get("top_k", 100))
    seeds = [int(s) for s in config.get("seeds", [42])]
    gate_modes = list(config.get("gate_modes", ["single_gate", "two_gate"]))

    doc_ids, passage_texts = load_wiki_passages(dcfg["wiki_corpus_path"])
    doc_id_to_text = dict(zip(doc_ids, passage_texts))
    encoder = BackboneEncoder(
        model_name=str(config["backbone"]),
        max_length_query=int(enc_cfg.get("max_length_query", 128)),
        max_length_doc=int(enc_cfg.get("max_length_doc", 256)),
    )
    cache_dir = Path(enc_cfg.get("cache_dir", out_root / "cache"))
    corpus_npy = cache_dir / "wiki_corpus.npy"
    if corpus_npy.exists():
        corpus_store = EmbeddingStore.load(cache_dir, "wiki_corpus", mmap_mode="r")
    else:
        corpus_store = encoder.encode_to_store(
            ids=doc_ids,
            texts=passage_texts,
            text_kind="document",
            cache_dir=cache_dir,
            prefix="wiki_corpus",
            batch_size=int(enc_cfg.get("batch_size", 256)),
            storage_dtype=np.dtype(enc_cfg.get("dtype", "float16")),
        )
    index = FaissIndex.from_embeddings(
        corpus_store.embeddings,
        doc_ids=corpus_store.ids,
        index_type=str(enc_cfg.get("index_type", "flat_ip")),
    )

    label_map = {
        "single_gate": QSEA_SINGLE_LABEL,
        "two_gate": QSEA_TWO_LABEL,
        "no_gate": QSEA_NOGATE_LABEL,
    }
    results: dict[str, Any] = {}
    for lang in config["languages"]:
        queries = load_xor_queries(dcfg["xor_queries_path"], languages=[lang])
        q_embs = encoder.encode(
            [q.question for q in queries],
            text_kind="query",
            batch_size=int(enc_cfg.get("batch_size", 256)),
        )
        space = AlignmentSpace.load(ckpt_root / lang / "stage_a")

        lang_results: dict[str, Any] = {}
        _, base_doc_lists = index.search_ids(q_embs, top_k=top_k)
        base_passages = {
            q.query_id: [doc_id_to_text[d] for d in docs]
            for q, docs in zip(queries, base_doc_lists)
        }
        base_eval = evaluate_xor_retrieve(queries, base_passages, token_budgets=token_budgets)
        lang_results["FrozenRetriever"] = base_eval.metrics

        for mode in gate_modes:
            seed_metrics: list[dict[str, float]] = []
            for seed in seeds:
                ckpt_path = _find_qsea_ckpt(ckpt_root / lang / "checkpoints", mode, seed)
                if ckpt_path is None:
                    continue
                qsea = _load_qsea(ckpt_path, space)
                aligned = qsea.transform_numpy(q_embs, device="cpu")
                _, qsea_doc_lists = index.search_ids(aligned, top_k=top_k)
                qsea_passages = {
                    q.query_id: [doc_id_to_text[d] for d in docs]
                    for q, docs in zip(queries, qsea_doc_lists)
                }
                qsea_eval = evaluate_xor_retrieve(queries, qsea_passages, token_budgets=token_budgets)
                seed_metrics.append(qsea_eval.metrics)
            if seed_metrics:
                lang_results[label_map.get(mode, mode)] = aggregate_multi_seed_metrics(
                    {lang: seed_metrics}
                )["per_language"][lang]
        results[lang] = lang_results

    save_json(results, out_root / "xor_ood_summary.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Q-SEA (Single-Gate & Two-Gate) and all baselines.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--gate-mode",
        type=str,
        default=None,
        choices=["single_gate", "two_gate", "no_gate", "both"],
        help="Optional gate variant filter.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.get("mode") == "xor_retrieve":
        run_xor_ood_evaluation(cfg)
    else:
        run_evaluation(cfg, gate_mode=args.gate_mode)


if __name__ == "__main__":
    main()
