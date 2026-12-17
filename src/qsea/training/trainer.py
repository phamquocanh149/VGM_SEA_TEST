"""Two-phase training loops for Q-SEA and all trainable baselines with dev early stopping."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from qsea.data.schemas import OracleTargets
from qsea.encoding.index import FaissIndex
from qsea.evaluation.metrics import (
    compute_qsea_gate_and_mask_diagnostics,
    evaluate_rankings,
    harm_rate,
)
from qsea.losses.objectives import (
    QSEALoss,
    coefficient_mse_loss,
    coordinate_importance_loss,
    multi_positive_infonce_loss,
    regularization_loss,
    residual_focused_regularization_loss,
    soft_english_reference_loss,
)
from qsea.models.base import BaseQueryAligner
from qsea.models.baselines import (
    DirectResidualMLP,
    GlobalShift,
    LearningToSelectAdapter,
    LowRankMapper,
)
from qsea.models.qsea import QSEAModule
from qsea.utils.math_ops import EPS, safe_l2_norm
from qsea.utils.seed import set_seed


@dataclass
class TrainConfig:
    """Hyperparameters for Q-SEA and baseline training."""

    lr: float = 3e-4
    min_lr: float = 1e-5
    lr_scheduler: str = "none"  # "none" | "cosine"
    grad_clip_norm: float = 1.0
    weight_decay: float = 1e-2
    batch_size: int = 128
    warmup_epochs: int = 2
    joint_epochs: int = 20
    early_stopping_patience: int = 5
    primary_metric: str = "mrr@10"
    device: str = "cpu"
    temperature: float = 0.05
    use_in_batch_negatives: bool = False
    lambda_en: float = 0.2
    lambda_coef: float = 0.5
    lambda_sel: float = 0.5
    sel_loss_mode: str = "bce"  # "bce" | "gain_weighted_bce" | "soft_bce"
    soft_sel_temp: float = 0.01
    reg_mode: str = "origin"  # "origin" | "residual_focused"
    lambda_reg: float = 0.05
    lambda_res: float = 0.5
    lambda_shift: float = 0.15
    eta_sparsity: float = 0.1
    sparsity_mode: str = "l1"  # "l1" | "target_density"
    target_mask_density: float = 0.58
    lambda_margin: float = 0.0
    lambda_regret: float = 0.0
    regret_margin: float = 0.0
    tune_gate_threshold: bool = True
    gate_threshold_grid: tuple[float, ...] = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
    gate_g_threshold_grid: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5)
    gate_r_threshold_grid: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5)
    show_progress: bool = True
    run_label: str = ""
    seed: int = 42


@dataclass
class TrainResult:
    """Trained model artifact, best dev metric, and per-epoch history."""

    model: BaseQueryAligner
    best_dev_metric: float
    best_epoch: int
    seed: int
    history: list[dict[str, float]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


class QSEATrainingDataset(Dataset):
    """In-memory or memmap-backed training dataset yielding padded positive/negative sets."""

    def __init__(
        self,
        query_ids: Sequence[str],
        e_src: np.ndarray,
        z_en: np.ndarray,
        qrels: Mapping[str, Sequence[str]],
        hard_negatives: Mapping[str, Sequence[str]],
        doc_id_to_idx: Mapping[str, int],
        corpus_embeddings: np.ndarray,
        oracle_targets: OracleTargets,
    ) -> None:
        self.query_ids = list(query_ids)
        self.e_src = safe_l2_norm(np.asarray(e_src, dtype=np.float32), eps=EPS)
        self.z_en = safe_l2_norm(np.asarray(z_en, dtype=np.float32), eps=EPS)
        self.corpus_embeddings = corpus_embeddings
        self.a_star = oracle_targets.a_star.astype(np.float32)
        self.m_star = oracle_targets.masks.astype(np.float32)
        self.gains = oracle_targets.gains.astype(np.float32)
        self.b_vec = oracle_targets.b_vectors.astype(np.float32)

        self.pos_indices: list[list[int]] = []
        self.neg_indices: list[list[int]] = []
        for qid in self.query_ids:
            p_idx = [doc_id_to_idx[d] for d in qrels[qid]]
            n_idx = [doc_id_to_idx[d] for d in hard_negatives[qid]]
            self.pos_indices.append(p_idx)
            self.neg_indices.append(n_idx)

    def __len__(self) -> int:
        return len(self.query_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        pos_doc_ids = self.pos_indices[idx]
        pos_embs = safe_l2_norm(
            np.asarray(self.corpus_embeddings[pos_doc_ids], dtype=np.float32), eps=EPS
        )
        neg_embs = safe_l2_norm(
            np.asarray(self.corpus_embeddings[self.neg_indices[idx]], dtype=np.float32), eps=EPS
        )
        return {
            "e_src": self.e_src[idx],
            "z_en": self.z_en[idx],
            "pos_embs": pos_embs,
            "pos_doc_indices": np.asarray(pos_doc_ids, dtype=np.int64),
            "neg_embs": neg_embs,
            "a_star": self.a_star[idx],
            "m_star": self.m_star[idx],
            "gains": self.gains[idx],
            "b_vec": self.b_vec[idx],
        }


def collate_qsea_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Collate variable-sized positive/negative sets into padded tensors with validity masks."""
    bsz = len(batch)
    dim = batch[0]["e_src"].shape[0]
    max_p = max(item["pos_embs"].shape[0] for item in batch)
    max_h = max(item["neg_embs"].shape[0] for item in batch)

    pos_embs = np.zeros((bsz, max_p, dim), dtype=np.float32)
    pos_mask = np.zeros((bsz, max_p), dtype=np.float32)
    pos_doc_indices = np.full((bsz, max_p), -1, dtype=np.int64)
    neg_embs = np.zeros((bsz, max_h, dim), dtype=np.float32)
    neg_mask = np.zeros((bsz, max_h), dtype=np.float32)

    for i, item in enumerate(batch):
        p_len = item["pos_embs"].shape[0]
        h_len = item["neg_embs"].shape[0]
        pos_embs[i, :p_len] = item["pos_embs"]
        pos_mask[i, :p_len] = 1.0
        pos_doc_indices[i, :p_len] = item["pos_doc_indices"]
        neg_embs[i, :h_len] = item["neg_embs"]
        neg_mask[i, :h_len] = 1.0

    return {
        "e_src": torch.from_numpy(np.stack([item["e_src"] for item in batch], axis=0)),
        "z_en": torch.from_numpy(np.stack([item["z_en"] for item in batch], axis=0)),
        "pos_embs": torch.from_numpy(pos_embs),
        "pos_mask": torch.from_numpy(pos_mask),
        "pos_doc_indices": torch.from_numpy(pos_doc_indices),
        "neg_embs": torch.from_numpy(neg_embs),
        "neg_mask": torch.from_numpy(neg_mask),
        "a_star": torch.from_numpy(np.stack([item["a_star"] for item in batch], axis=0)),
        "m_star": torch.from_numpy(np.stack([item["m_star"] for item in batch], axis=0)),
        "gains": torch.from_numpy(np.stack([item["gains"] for item in batch], axis=0)),
        "b_vec": torch.from_numpy(np.stack([item["b_vec"] for item in batch], axis=0)),
    }


_BATCH_BAR_FORMAT = (
    "{desc} {percentage:3.0f}%|{bar:12}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}"
)


def _make_batch_pbar(loader: DataLoader, desc: str, show_progress: bool) -> tqdm:
    """Create a strictly single-line (<85 char) tqdm batch bar safe for Colab subprocesses."""
    return tqdm(
        loader,
        desc=desc,
        ncols=90,
        dynamic_ncols=False,
        mininterval=1.0,
        leave=False,
        ascii=True,
        bar_format=_BATCH_BAR_FORMAT,
        disable=not show_progress,
    )


def _log_epoch(msg: str, show_progress: bool) -> None:
    """Always emit a 1-line per-epoch summary, decoupled from batch progress bars."""
    if show_progress:
        tqdm.write(msg)
    else:
        print(msg, flush=True)


def _build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainConfig
) -> torch.optim.lr_scheduler.LRScheduler | None:
    if cfg.lr_scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(cfg.joint_epochs)),
            eta_min=float(cfg.min_lr),
        )
    if cfg.lr_scheduler == "none":
        return None
    raise ValueError(f"Unsupported lr_scheduler '{cfg.lr_scheduler}'. Expected 'none' or 'cosine'.")


def _clip_grads(model: torch.nn.Module, grad_clip_norm: float) -> None:
    if grad_clip_norm and grad_clip_norm > 0.0:
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            max_norm=float(grad_clip_norm),
        )


def _evaluate_dev_primary(
    model: BaseQueryAligner,
    dev_query_ids: Sequence[str],
    e_dev: np.ndarray,
    index: FaissIndex,
    qrels: Mapping[str, Sequence[str]],
    primary_metric: str,
    device: str,
) -> tuple[float, dict[str, float]]:
    aligned = model.transform_numpy(e_dev, device=device)
    _, doc_lists = index.search_ids(aligned, top_k=100)
    res = evaluate_rankings(dev_query_ids, doc_lists, qrels, ndcg_k=10, mrr_k=10, recall_k=100)
    return res.metrics[primary_metric], res.per_query[primary_metric]


def tune_gate_threshold(
    model: QSEAModule,
    dev_query_ids: Sequence[str],
    e_dev: np.ndarray,
    index: FaissIndex,
    qrels: Mapping[str, Sequence[str]],
    primary_metric: str = "mrr@10",
    device: str = "cpu",
    grid: Sequence[float] = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5),
) -> float:
    """Tune inference-only gate_threshold on held-out dev (tie-breaking toward lower HarmRate)."""
    if model.variant == "no_gate":
        model.set_gate_threshold(0.0)
        return 0.0

    e_dev_unit = safe_l2_norm(np.asarray(e_dev, dtype=np.float32), eps=EPS)
    _, base_docs = index.search_ids(e_dev_unit, top_k=100)
    base_res = evaluate_rankings(dev_query_ids, base_docs, qrels, ndcg_k=10, mrr_k=10, recall_k=100)
    base_scores = base_res.per_query[primary_metric]

    best_theta = 0.0
    best_key = (-1.0, -1.0)  # (primary_metric, -harm_rate)
    for theta in grid:
        model.set_gate_threshold(theta)
        score, per_q = _evaluate_dev_primary(
            model, dev_query_ids, e_dev_unit, index, qrels, primary_metric, device
        )
        hr = harm_rate(per_q, base_scores, delta=0.0)
        cand_key = (round(score, 6), -hr)
        if cand_key > best_key:
            best_key = cand_key
            best_theta = float(theta)

    model.set_gate_threshold(best_theta)
    return best_theta


def tune_two_gate_thresholds(
    model: QSEAModule,
    dev_query_ids: Sequence[str],
    e_dev: np.ndarray,
    index: FaissIndex,
    qrels: Mapping[str, Sequence[str]],
    primary_metric: str = "mrr@10",
    device: str = "cpu",
    grid_g: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.5),
    grid_r: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.5),
) -> tuple[float, float]:
    """Independently tune inference-only (theta_g, theta_r) on held-out dev for two_gate."""
    if model.variant != "two_gate":
        theta = tune_gate_threshold(
            model, dev_query_ids, e_dev, index, qrels, primary_metric=primary_metric, device=device
        )
        return theta, theta

    e_dev_unit = safe_l2_norm(np.asarray(e_dev, dtype=np.float32), eps=EPS)
    _, base_docs = index.search_ids(e_dev_unit, top_k=100)
    base_res = evaluate_rankings(dev_query_ids, base_docs, qrels, ndcg_k=10, mrr_k=10, recall_k=100)
    base_scores = base_res.per_query[primary_metric]

    best_pair = (0.0, 0.0)
    best_key = (-1.0, -1.0)
    for theta_g in grid_g:
        for theta_r in grid_r:
            model.set_gate_thresholds(gate_g_threshold=theta_g, gate_r_threshold=theta_r)
            score, per_q = _evaluate_dev_primary(
                model, dev_query_ids, e_dev_unit, index, qrels, primary_metric, device
            )
            hr = harm_rate(per_q, base_scores, delta=0.0)
            cand_key = (round(score, 6), -hr)
            if cand_key > best_key:
                best_key = cand_key
                best_pair = (float(theta_g), float(theta_r))

    model.set_gate_thresholds(gate_g_threshold=best_pair[0], gate_r_threshold=best_pair[1])
    return best_pair


def tune_global_shift_alpha(
    v_l: np.ndarray,
    dev_query_ids: Sequence[str],
    e_dev: np.ndarray,
    index: FaissIndex,
    qrels: Mapping[str, Sequence[str]],
    primary_metric: str = "mrr@10",
    grid: Sequence[float] | None = None,
) -> tuple[GlobalShift, float]:
    """Tune scalar alpha for GlobalShift on dev split."""
    alphas = list(grid) if grid is not None else [round(x, 2) for x in np.linspace(0.0, 2.0, 21)]
    model = GlobalShift(v_l=v_l, alpha=1.0)
    best_alpha = 1.0
    best_score = -1.0
    for alpha in alphas:
        model.set_alpha(alpha)
        score, _ = _evaluate_dev_primary(
            model, dev_query_ids, e_dev, index, qrels, primary_metric, device="cpu"
        )
        if score > best_score:
            best_score = score
            best_alpha = float(alpha)
    model.set_alpha(best_alpha)
    return model, best_alpha


def train_qsea(
    model: QSEAModule,
    train_dataset: QSEATrainingDataset,
    dev_query_ids: Sequence[str],
    e_dev: np.ndarray,
    index: FaissIndex,
    qrels: Mapping[str, Sequence[str]],
    cfg: TrainConfig,
    dev_m_star: np.ndarray | None = None,
) -> TrainResult:
    """Two-phase Q-SEA training: Phase 1 warm-up (frozen gates, coef + sel) -> Phase 2 joint."""
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    model = model.to(device)
    model.set_gate_thresholds(0.0, 0.0)
    label = cfg.run_label or model.variant

    loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_qsea_batch,
        generator=torch.Generator().manual_seed(cfg.seed),
    )

    loss_fn = QSEALoss(
        temperature=cfg.temperature,
        lambda_en=cfg.lambda_en,
        lambda_coef=cfg.lambda_coef,
        lambda_sel=cfg.lambda_sel,
        lambda_reg=cfg.lambda_reg,
        eta_sparsity=cfg.eta_sparsity,
        lambda_margin=cfg.lambda_margin,
        use_in_batch_negatives=cfg.use_in_batch_negatives,
        reg_mode=cfg.reg_mode,
        lambda_res=cfg.lambda_res,
        lambda_shift=cfg.lambda_shift,
        sel_loss_mode=cfg.sel_loss_mode,
        soft_sel_temp=cfg.soft_sel_temp,
        sparsity_mode=cfg.sparsity_mode,
        target_mask_density=cfg.target_mask_density,
        lambda_regret=cfg.lambda_regret,
        regret_margin=cfg.regret_margin,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    history: list[dict[str, float]] = []

    # Phase 1: Warm-up on L_coef + L_sel with gate heads frozen so gate bias init is preserved
    model.set_gate_heads_trainable(False)
    for epoch in range(1, cfg.warmup_epochs + 1):
        model.train()
        running_loss = 0.0
        running_coef = 0.0
        running_sel = 0.0
        steps = 0
        pbar = _make_batch_pbar(
            loader,
            desc=f"P1 {epoch:02d}/{cfg.warmup_epochs:02d}",
            show_progress=cfg.show_progress,
        )
        for batch in pbar:
            e_src = batch["e_src"].to(device)
            a_star = batch["a_star"].to(device)
            m_star = batch["m_star"].to(device)
            gains = batch["gains"].to(device)

            optimizer.zero_grad()
            out = model.forward(e_src)
            breakdown = loss_fn.compute_warmup(out, a_star=a_star, m_star=m_star, gains=gains)
            breakdown.total.backward()
            _clip_grads(model, cfg.grad_clip_norm)
            optimizer.step()

            running_loss += float(breakdown.total.item())
            running_coef += float(breakdown.coef.item())
            running_sel += float(breakdown.sel.item())
            steps += 1
            if cfg.show_progress:
                pbar.set_postfix_str(f"loss={running_loss / steps:.3f}", refresh=False)
        pbar.close()

        history.append(
            {
                "phase": 1.0,
                "epoch": float(epoch),
                "train_loss": running_loss / max(steps, 1),
                "train_coef": running_coef / max(steps, 1),
                "train_sel": running_sel / max(steps, 1),
            }
        )

    # Phase 2: Unfreeze gate heads & optimize joint objective with early stopping
    model.set_gate_heads_trainable(True)
    scheduler = _build_scheduler(optimizer, cfg)

    best_state = copy.deepcopy(model.state_dict())
    best_metric = -1.0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, cfg.joint_epochs + 1):
        model.train()
        running_loss = 0.0
        running_rank = 0.0
        running_coef = 0.0
        running_sel = 0.0
        running_reg = 0.0
        running_regret = 0.0
        steps = 0
        pbar = _make_batch_pbar(
            loader,
            desc=f"P2 {epoch:02d}/{cfg.joint_epochs:02d}",
            show_progress=cfg.show_progress,
        )
        for batch in pbar:
            e_src = batch["e_src"].to(device)
            z_en = batch["z_en"].to(device)
            pos_embs = batch["pos_embs"].to(device)
            pos_mask = batch["pos_mask"].to(device)
            pos_doc_indices = batch["pos_doc_indices"].to(device)
            neg_embs = batch["neg_embs"].to(device)
            neg_mask = batch["neg_mask"].to(device)
            a_star = batch["a_star"].to(device)
            m_star = batch["m_star"].to(device)
            gains = batch["gains"].to(device)
            b_vec = batch["b_vec"].to(device)

            optimizer.zero_grad()
            out = model.forward(e_src)
            breakdown = loss_fn.compute_joint(
                output=out,
                e_orig=e_src,
                z_en=z_en,
                pos_embs=pos_embs,
                neg_embs=neg_embs,
                a_star=a_star,
                m_star=m_star,
                b_vec=b_vec,
                pos_mask=pos_mask,
                neg_mask=neg_mask,
                pos_doc_indices=pos_doc_indices,
                gains=gains,
                v_l=model.v_l,
            )
            breakdown.total.backward()
            _clip_grads(model, cfg.grad_clip_norm)
            optimizer.step()

            running_loss += float(breakdown.total.item())
            running_rank += float(breakdown.rank.item())
            running_coef += float(breakdown.coef.item())
            running_sel += float(breakdown.sel.item())
            running_reg += float(breakdown.reg.item())
            running_regret += float(breakdown.l_regret.item())
            steps += 1
            if cfg.show_progress:
                pbar.set_postfix_str(
                    f"loss={running_loss / steps:.3f} rk={running_rank / steps:.3f}",
                    refresh=False,
                )
        pbar.close()

        curr_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()

        dev_score, _ = _evaluate_dev_primary(
            model, dev_query_ids, e_dev, index, qrels, cfg.primary_metric, cfg.device
        )
        epoch_diag = compute_qsea_gate_and_mask_diagnostics(
            model=model,
            e_orig=e_dev,
            m_star=dev_m_star,
            device=cfg.device,
        )

        if dev_score > best_metric:
            best_metric = dev_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        avg_loss = running_loss / max(steps, 1)
        avg_rank = running_rank / max(steps, 1)
        avg_coef = running_coef / max(steps, 1)
        avg_sel = running_sel / max(steps, 1)
        avg_reg = running_reg / max(steps, 1)
        avg_regret = running_regret / max(steps, 1)

        epoch_record: dict[str, float] = {
            "phase": 2.0,
            "epoch": float(epoch),
            "lr": curr_lr,
            "train_loss": avg_loss,
            "train_rank": avg_rank,
            "train_coef": avg_coef,
            "train_sel": avg_sel,
            "train_reg": avg_reg,
            f"dev_{cfg.primary_metric}": dev_score,
            "dev_gamma_g_mean": float(epoch_diag["gamma_g_mean"] or 0.0),
            "dev_gamma_r_mean": float(epoch_diag["gamma_r_mean"] or 0.0),
            "dev_corr_gamma_g_gamma_r": float(epoch_diag["corr_gamma_g_gamma_r"] or 0.0),
            "dev_mean_residual_share": float(epoch_diag["mean_residual_share"] or 0.0),
            "dev_frac_gamma_r_below_0.1": float(epoch_diag["frac_gamma_r_below_0.1"] or 0.0),
        }
        if cfg.lambda_regret > 0.0:
            epoch_record["train_regret"] = avg_regret
        if epoch_diag["mask_auroc"] is not None:
            epoch_record["dev_mask_auroc"] = float(epoch_diag["mask_auroc"])
        if epoch_diag["mask_f1"] is not None:
            epoch_record["dev_mask_f1"] = float(epoch_diag["mask_f1"])
        history.append(epoch_record)

        auroc_str = (
            f"{float(epoch_diag['mask_auroc']):.4f}"
            if epoch_diag["mask_auroc"] is not None
            else "n/a"
        )
        dirs_val = float(epoch_diag["mean_active_dirs"] or 0.0)
        regret_part = f" regret={avg_regret:.4f}" if cfg.lambda_regret > 0.0 else ""
        _log_epoch(
            f"[{label} | seed={cfg.seed} | ep {epoch:02d}/{cfg.joint_epochs:02d}] "
            f"loss={avg_loss:.4f} rank={avg_rank:.4f} coef={avg_coef:.4f} "
            f"sel={avg_sel:.4f} reg={avg_reg:.4f}{regret_part} | "
            f"dev_{cfg.primary_metric}={dev_score:.4f} (best={best_metric:.4f}) | "
            f"gg={float(epoch_diag['gamma_g_mean'] or 0.0):.3f} "
            f"gr={float(epoch_diag['gamma_r_mean'] or 0.0):.3f} "
            f"rho={float(epoch_diag['mean_residual_share'] or 0.0):.3f} "
            f"auroc={auroc_str} dirs={dirs_val:.1f} | lr={curr_lr:.2e}",
            show_progress=cfg.show_progress,
        )

        if patience_counter >= cfg.early_stopping_patience:
            break

    model.load_state_dict(best_state)
    tuned_theta = 0.0
    tuned_theta_g = 0.0
    tuned_theta_r = 0.0
    if cfg.tune_gate_threshold:
        if model.variant == "two_gate":
            tuned_theta_g, tuned_theta_r = tune_two_gate_thresholds(
                model=model,
                dev_query_ids=dev_query_ids,
                e_dev=e_dev,
                index=index,
                qrels=qrels,
                primary_metric=cfg.primary_metric,
                device=cfg.device,
                grid_g=cfg.gate_g_threshold_grid,
                grid_r=cfg.gate_r_threshold_grid,
            )
            tuned_theta = 0.5 * (tuned_theta_g + tuned_theta_r)
        else:
            tuned_theta = tune_gate_threshold(
                model=model,
                dev_query_ids=dev_query_ids,
                e_dev=e_dev,
                index=index,
                qrels=qrels,
                primary_metric=cfg.primary_metric,
                device=cfg.device,
                grid=cfg.gate_threshold_grid,
            )
            tuned_theta_g = tuned_theta
            tuned_theta_r = tuned_theta
        best_metric, _ = _evaluate_dev_primary(
            model, dev_query_ids, e_dev, index, qrels, cfg.primary_metric, cfg.device
        )

    dev_diagnostics = compute_qsea_gate_and_mask_diagnostics(
        model=model,
        e_orig=e_dev,
        m_star=dev_m_star,
        device=cfg.device,
    )

    return TrainResult(
        model=model,
        best_dev_metric=best_metric,
        best_epoch=best_epoch,
        seed=cfg.seed,
        history=history,
        extra={
            "tuned_gate_threshold": tuned_theta,
            "tuned_gate_g_threshold": tuned_theta_g,
            "tuned_gate_r_threshold": tuned_theta_r,
            "dev_diagnostics": dev_diagnostics,
        },
    )


def train_direct_residual_mlp(
    model: DirectResidualMLP,
    train_dataset: QSEATrainingDataset,
    dev_query_ids: Sequence[str],
    e_dev: np.ndarray,
    index: FaissIndex,
    qrels: Mapping[str, Sequence[str]],
    cfg: TrainConfig,
) -> TrainResult:
    """Train DirectResidualMLP with the exact same ranking + EN + reg losses."""
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    model = model.to(device)
    label = cfg.run_label or "DirectResidualMLP"

    loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_qsea_batch,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_scheduler(optimizer, cfg)

    best_state = copy.deepcopy(model.state_dict())
    best_metric = -1.0
    best_epoch = 0
    patience_counter = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.joint_epochs + 1):
        model.train()
        running_loss = 0.0
        running_rank = 0.0
        running_reg = 0.0
        steps = 0
        pbar = _make_batch_pbar(
            loader,
            desc=f"Ep {epoch:02d}/{cfg.joint_epochs:02d}",
            show_progress=cfg.show_progress,
        )
        for batch in pbar:
            e_src = batch["e_src"].to(device)
            z_en = batch["z_en"].to(device)
            pos_embs = batch["pos_embs"].to(device)
            pos_mask = batch["pos_mask"].to(device)
            pos_doc_indices = batch["pos_doc_indices"].to(device)
            neg_embs = batch["neg_embs"].to(device)
            neg_mask = batch["neg_mask"].to(device)

            optimizer.zero_grad()
            e_aligned = model.forward(e_src)
            l_rank = multi_positive_infonce_loss(
                e_aligned,
                pos_embs,
                neg_embs,
                pos_mask=pos_mask,
                neg_mask=neg_mask,
                temperature=cfg.temperature,
                use_in_batch_negatives=cfg.use_in_batch_negatives,
                pos_doc_indices=pos_doc_indices,
            )
            l_en = soft_english_reference_loss(e_aligned, z_en)
            l_reg = regularization_loss(e_aligned, e_orig=e_src, m=None)
            loss = l_rank + cfg.lambda_en * l_en + cfg.lambda_reg * l_reg
            loss.backward()
            _clip_grads(model, cfg.grad_clip_norm)
            optimizer.step()

            running_loss += float(loss.item())
            running_rank += float(l_rank.item())
            running_reg += float(l_reg.item())
            steps += 1
            if cfg.show_progress:
                pbar.set_postfix_str(
                    f"loss={running_loss / steps:.3f} rk={running_rank / steps:.3f}",
                    refresh=False,
                )
        pbar.close()

        curr_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()

        dev_score, _ = _evaluate_dev_primary(
            model, dev_query_ids, e_dev, index, qrels, cfg.primary_metric, cfg.device
        )
        if dev_score > best_metric:
            best_metric = dev_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        avg_loss = running_loss / max(steps, 1)
        avg_rank = running_rank / max(steps, 1)
        avg_reg = running_reg / max(steps, 1)
        history.append(
            {
                "epoch": float(epoch),
                "lr": curr_lr,
                "train_loss": avg_loss,
                f"dev_{cfg.primary_metric}": dev_score,
            }
        )
        _log_epoch(
            f"[{label} | seed={cfg.seed} | ep {epoch:02d}/{cfg.joint_epochs:02d}] "
            f"loss={avg_loss:.4f} rank={avg_rank:.4f} reg={avg_reg:.4f} | "
            f"dev_{cfg.primary_metric}={dev_score:.4f} (best={best_metric:.4f}) | lr={curr_lr:.2e}",
            show_progress=cfg.show_progress,
        )
        if patience_counter >= cfg.early_stopping_patience:
            break

    model.load_state_dict(best_state)
    return TrainResult(model=model, best_dev_metric=best_metric, best_epoch=best_epoch, seed=cfg.seed, history=history)


def train_low_rank_mapper(
    model: LowRankMapper,
    train_dataset: QSEATrainingDataset,
    dev_query_ids: Sequence[str],
    e_dev: np.ndarray,
    index: FaissIndex,
    qrels: Mapping[str, Sequence[str]],
    cfg: TrainConfig,
) -> TrainResult:
    """Train LowRankMapper (no selector mask) symmetrically with Q-SEA's warm-up & joint protocol."""
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    model = model.to(device)
    label = cfg.run_label or "LowRankMapper"

    loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_qsea_batch,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    history: list[dict[str, float]] = []
    # Phase 1: coefficient warm-up with gate heads frozen (symmetric with Q-SEA)
    model.set_gate_heads_trainable(False)
    for epoch in range(1, cfg.warmup_epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        pbar = _make_batch_pbar(
            loader,
            desc=f"P1 {epoch:02d}/{cfg.warmup_epochs:02d}",
            show_progress=cfg.show_progress,
        )
        for batch in pbar:
            e_src = batch["e_src"].to(device)
            a_star = batch["a_star"].to(device)
            optimizer.zero_grad()
            out = model.forward(e_src)
            loss = coefficient_mse_loss(out.a, a_star)
            loss.backward()
            _clip_grads(model, cfg.grad_clip_norm)
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1
            if cfg.show_progress:
                pbar.set_postfix_str(f"loss={running_loss / steps:.3f}", refresh=False)
        pbar.close()
        history.append({"phase": 1.0, "epoch": float(epoch), "train_loss": running_loss / max(steps, 1)})

    model.set_gate_heads_trainable(True)
    scheduler = _build_scheduler(optimizer, cfg)

    best_state = copy.deepcopy(model.state_dict())
    best_metric = -1.0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, cfg.joint_epochs + 1):
        model.train()
        running_loss = 0.0
        running_rank = 0.0
        running_coef = 0.0
        running_reg = 0.0
        steps = 0
        pbar = _make_batch_pbar(
            loader,
            desc=f"P2 {epoch:02d}/{cfg.joint_epochs:02d}",
            show_progress=cfg.show_progress,
        )
        for batch in pbar:
            e_src = batch["e_src"].to(device)
            z_en = batch["z_en"].to(device)
            pos_embs = batch["pos_embs"].to(device)
            pos_mask = batch["pos_mask"].to(device)
            pos_doc_indices = batch["pos_doc_indices"].to(device)
            neg_embs = batch["neg_embs"].to(device)
            neg_mask = batch["neg_mask"].to(device)
            a_star = batch["a_star"].to(device)

            optimizer.zero_grad()
            out = model.forward(e_src)
            l_rank = multi_positive_infonce_loss(
                out.e_aligned,
                pos_embs,
                neg_embs,
                pos_mask=pos_mask,
                neg_mask=neg_mask,
                temperature=cfg.temperature,
                use_in_batch_negatives=cfg.use_in_batch_negatives,
                pos_doc_indices=pos_doc_indices,
            )
            l_en = soft_english_reference_loss(out.e_aligned, z_en)
            l_coef = coefficient_mse_loss(out.a, a_star)
            if cfg.reg_mode == "residual_focused" and out.residual_vec is not None:
                l_reg = residual_focused_regularization_loss(
                    e_aligned=out.e_aligned,
                    e_orig=e_src,
                    v_l=model.v_l,
                    residual_vec=out.residual_vec,
                    m=None,
                    lambda_res=cfg.lambda_res,
                    lambda_shift=cfg.lambda_shift,
                    eta_sparsity=0.0,
                )
                reg_term = l_reg
            else:
                l_reg = regularization_loss(out.e_aligned, e_orig=e_src, m=None)
                reg_term = cfg.lambda_reg * l_reg
            loss = l_rank + cfg.lambda_en * l_en + cfg.lambda_coef * l_coef + reg_term
            loss.backward()
            _clip_grads(model, cfg.grad_clip_norm)
            optimizer.step()

            running_loss += float(loss.item())
            running_rank += float(l_rank.item())
            running_coef += float(l_coef.item())
            running_reg += float(l_reg.item())
            steps += 1
            if cfg.show_progress:
                pbar.set_postfix_str(
                    f"loss={running_loss / steps:.3f} rk={running_rank / steps:.3f}",
                    refresh=False,
                )
        pbar.close()

        curr_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()

        dev_score, _ = _evaluate_dev_primary(
            model, dev_query_ids, e_dev, index, qrels, cfg.primary_metric, cfg.device
        )
        if dev_score > best_metric:
            best_metric = dev_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        avg_loss = running_loss / max(steps, 1)
        avg_rank = running_rank / max(steps, 1)
        avg_coef = running_coef / max(steps, 1)
        avg_reg = running_reg / max(steps, 1)
        history.append(
            {
                "phase": 2.0,
                "epoch": float(epoch),
                "lr": curr_lr,
                "train_loss": avg_loss,
                f"dev_{cfg.primary_metric}": dev_score,
            }
        )
        _log_epoch(
            f"[{label} | seed={cfg.seed} | ep {epoch:02d}/{cfg.joint_epochs:02d}] "
            f"loss={avg_loss:.4f} rank={avg_rank:.4f} coef={avg_coef:.4f} reg={avg_reg:.4f} | "
            f"dev_{cfg.primary_metric}={dev_score:.4f} (best={best_metric:.4f}) | lr={curr_lr:.2e}",
            show_progress=cfg.show_progress,
        )
        if patience_counter >= cfg.early_stopping_patience:
            break

    model.load_state_dict(best_state)
    return TrainResult(model=model, best_dev_metric=best_metric, best_epoch=best_epoch, seed=cfg.seed, history=history)


def train_learning_to_select(
    model: LearningToSelectAdapter,
    train_dataset: QSEATrainingDataset,
    dev_query_ids: Sequence[str],
    e_dev: np.ndarray,
    index: FaissIndex,
    qrels: Mapping[str, Sequence[str]],
    cfg: TrainConfig,
) -> TrainResult:
    """Train LearningToSelectAdapter via coordinate margin importance + ranking loss."""
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    model = model.to(device)
    label = cfg.run_label or "LearningToSelect"

    loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_qsea_batch,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_scheduler(optimizer, cfg)

    best_state = copy.deepcopy(model.state_dict())
    best_metric = -1.0
    best_epoch = 0
    patience_counter = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.joint_epochs + 1):
        model.train()
        running_loss = 0.0
        running_rank = 0.0
        running_reg = 0.0
        steps = 0
        pbar = _make_batch_pbar(
            loader,
            desc=f"Ep {epoch:02d}/{cfg.joint_epochs:02d}",
            show_progress=cfg.show_progress,
        )
        for batch in pbar:
            e_src = batch["e_src"].to(device)
            pos_embs = batch["pos_embs"].to(device)
            pos_mask = batch["pos_mask"].to(device)
            pos_doc_indices = batch["pos_doc_indices"].to(device)
            neg_embs = batch["neg_embs"].to(device)
            neg_mask = batch["neg_mask"].to(device)
            b_vec = batch["b_vec"].to(device)

            optimizer.zero_grad()
            out = model.forward(e_src)
            l_rank = multi_positive_infonce_loss(
                out.e_aligned,
                pos_embs,
                neg_embs,
                pos_mask=pos_mask,
                neg_mask=neg_mask,
                temperature=cfg.temperature,
                use_in_batch_negatives=cfg.use_in_batch_negatives,
                pos_doc_indices=pos_doc_indices,
            )
            l_imp = coordinate_importance_loss(out.coord_logits, e_src, b_vec)
            l_reg = regularization_loss(out.e_aligned, e_orig=e_src, m=None)
            loss = l_rank + cfg.lambda_sel * l_imp + cfg.lambda_reg * l_reg
            loss.backward()
            _clip_grads(model, cfg.grad_clip_norm)
            optimizer.step()

            running_loss += float(loss.item())
            running_rank += float(l_rank.item())
            running_reg += float(l_reg.item())
            steps += 1
            if cfg.show_progress:
                pbar.set_postfix_str(
                    f"loss={running_loss / steps:.3f} rk={running_rank / steps:.3f}",
                    refresh=False,
                )
        pbar.close()

        curr_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()

        dev_score, _ = _evaluate_dev_primary(
            model, dev_query_ids, e_dev, index, qrels, cfg.primary_metric, cfg.device
        )
        if dev_score > best_metric:
            best_metric = dev_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        avg_loss = running_loss / max(steps, 1)
        avg_rank = running_rank / max(steps, 1)
        avg_reg = running_reg / max(steps, 1)
        history.append(
            {
                "epoch": float(epoch),
                "lr": curr_lr,
                "train_loss": avg_loss,
                f"dev_{cfg.primary_metric}": dev_score,
            }
        )
        _log_epoch(
            f"[{label} | seed={cfg.seed} | ep {epoch:02d}/{cfg.joint_epochs:02d}] "
            f"loss={avg_loss:.4f} rank={avg_rank:.4f} reg={avg_reg:.4f} | "
            f"dev_{cfg.primary_metric}={dev_score:.4f} (best={best_metric:.4f}) | lr={curr_lr:.2e}",
            show_progress=cfg.show_progress,
        )
        if patience_counter >= cfg.early_stopping_patience:
            break

    model.load_state_dict(best_state)
    return TrainResult(model=model, best_dev_metric=best_metric, best_epoch=best_epoch, seed=cfg.seed, history=history)


# Alias for RawCoordinateQSEA (subclass of QSEAModule) so callers can import explicitly
train_raw_coordinate_qsea = train_qsea
