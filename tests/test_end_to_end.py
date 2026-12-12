"""End-to-end synthetic pipeline test verifying zero leakage and artifact serialization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qsea.data.hard_negatives import mine_hard_negatives
from qsea.data.mmarco import load_split_bundle, save_split_bundle
from qsea.data.schemas import OracleTargets, validate_split_disjointness
from qsea.data.synthetic import generate_synthetic_clir_dataset
from qsea.encoding.index import FaissIndex
from qsea.evaluation.feasibility import run_feasibility_check
from qsea.evaluation.metrics import evaluate_rankings
from qsea.models.qsea import QSEAModule
from qsea.stage_a.alignment_space import AlignmentSpace, fit_alignment_space
from qsea.stage_b.oracle import build_oracle_targets
from qsea.training.trainer import QSEATrainingDataset, TrainConfig, train_qsea
from qsea.utils.io import DataLeakageError, EmbeddingStore, build_manifest


def test_end_to_end_synthetic_zero_leakage_and_serialization(tmp_path: Path) -> None:
    syn = generate_synthetic_clir_dataset(
        lang="syn_vi",
        dim=32,
        n_train=120,
        n_dev=40,
        n_test=40,
        n_corpus=250,
        true_rank=6,
        seed=42,
    )
    bundle = syn.split_bundle

    # Anti-leakage: splits must be mutually disjoint
    validate_split_disjointness(bundle.train_ids, bundle.dev_ids, bundle.test_ids)
    assert set(bundle.train_ids).isdisjoint(bundle.dev_ids)
    assert set(bundle.train_ids).isdisjoint(bundle.test_ids)
    assert set(bundle.dev_ids).isdisjoint(bundle.test_ids)

    # Save & reload SplitBundle and FP16 memmap EmbeddingStore + manifest
    split_path = save_split_bundle(bundle, tmp_path / "splits.json")
    loaded_bundle = load_split_bundle(split_path)
    assert loaded_bundle.train_ids == bundle.train_ids

    manifest = build_manifest(
        backbone="synthetic-encoder",
        dataset_name="synthetic:syn_vi",
        split_ids={
            "train": bundle.train_ids,
            "dev": bundle.dev_ids,
            "test": bundle.test_ids,
        },
    )
    emb_dir = tmp_path / "embeddings"
    EmbeddingStore(syn.corpus_embeddings, syn.corpus_ids, manifest=manifest).save(
        emb_dir, "corpus", dtype=np.float16, manifest=manifest
    )
    corpus_store = EmbeddingStore.load(emb_dir, "corpus", mmap_mode="r")
    assert corpus_store.shape == (250, 32)
    assert corpus_store.manifest["backbone"] == "synthetic-encoder"

    index = FaissIndex.from_embeddings(corpus_store.embeddings, doc_ids=corpus_store.ids)

    # Hard negative mining with zero positive overlap
    hn_train = mine_hard_negatives(
        query_ids=bundle.train_ids,
        query_embeddings=syn.src_query_embeddings["train"],
        index=index,
        qrels=bundle.qrels,
        num_negatives=8,
        mine_top_k=40,
        min_rank=3,
        split="train",
    )
    hn_dev = mine_hard_negatives(
        query_ids=bundle.dev_ids,
        query_embeddings=syn.src_query_embeddings["dev"],
        index=index,
        qrels=bundle.qrels,
        num_negatives=8,
        mine_top_k=40,
        min_rank=3,
        split="dev",
    )
    hn_train.validate_disjoint_from_qrels(bundle.qrels)
    hn_dev.validate_disjoint_from_qrels(bundle.qrels)

    # Stage A: fails loudly if fed dev IDs, succeeds cleanly on train IDs
    with pytest.raises(DataLeakageError):
        fit_alignment_space(
            e_train=syn.src_query_embeddings["dev"],
            z_train=syn.en_query_embeddings["dev"],
            rank=8,
            lang="syn_vi",
            backbone="synthetic-encoder",
            query_ids=bundle.dev_ids,
            split_name="train",
            forbidden_query_ids=bundle.dev_ids + bundle.test_ids,
        )

    space = fit_alignment_space(
        e_train=syn.src_query_embeddings["train"],
        z_train=syn.en_query_embeddings["train"],
        rank=8,
        lang="syn_vi",
        backbone="synthetic-encoder",
        query_ids=bundle.train_ids,
        split_name="train",
        allowed_train_ids=bundle.train_ids,
        forbidden_query_ids=bundle.dev_ids + bundle.test_ids,
    )
    space.save(tmp_path / "stage_a")
    space_loaded = AlignmentSpace.load(tmp_path / "stage_a")

    # Stage B oracle serialization
    oracle_train = build_oracle_targets(
        split="train",
        query_ids=bundle.train_ids,
        e_src=syn.src_query_embeddings["train"],
        z_en=syn.en_query_embeddings["train"],
        qrels=bundle.qrels,
        hard_negatives=hn_train.query_to_negatives,
        doc_id_to_idx=corpus_store.id_to_idx,
        corpus_embeddings=corpus_store.embeddings,
        alignment_space=space_loaded,
        oracle_type="linear",
    )
    oracle_train.save(str(tmp_path / "stage_b_train"))
    oracle_loaded = OracleTargets.load(str(tmp_path / "stage_b_train"))
    np.testing.assert_allclose(oracle_loaded.masks, oracle_train.masks)

    # Feasibility check
    feas = run_feasibility_check(
        alignment_space=space_loaded,
        e_train=syn.src_query_embeddings["train"],
        z_train=syn.en_query_embeddings["train"],
        dev_query_ids=bundle.dev_ids,
        e_dev=syn.src_query_embeddings["dev"],
        z_dev=syn.en_query_embeddings["dev"],
        qrels=bundle.qrels,
        dev_hard_negatives=hn_dev.query_to_negatives,
        doc_id_to_idx=corpus_store.id_to_idx,
        corpus_embeddings=corpus_store.embeddings,
        index=index,
    )
    assert len(feas.oracle_metrics) == 7
    assert "ridge_r2" in feas.predictability and "mlp_sign_accuracy" in feas.predictability

    # Stage C Q-SEA quick training (Single-Gate & Two-Gate) + pure inference on test (no z_test)
    oracle_dev = build_oracle_targets(
        split="dev",
        query_ids=bundle.dev_ids,
        e_src=syn.src_query_embeddings["dev"],
        z_en=syn.en_query_embeddings["dev"],
        qrels=bundle.qrels,
        hard_negatives=hn_dev.query_to_negatives,
        doc_id_to_idx=corpus_store.id_to_idx,
        corpus_embeddings=corpus_store.embeddings,
        alignment_space=space_loaded,
        oracle_type="linear",
    )
    ds = QSEATrainingDataset(
        query_ids=bundle.train_ids,
        e_src=syn.src_query_embeddings["train"],
        z_en=syn.en_query_embeddings["train"],
        qrels=bundle.qrels,
        hard_negatives=hn_train.query_to_negatives,
        doc_id_to_idx=corpus_store.id_to_idx,
        corpus_embeddings=corpus_store.embeddings,
        oracle_targets=oracle_loaded,
    )
    for variant in ("single_gate", "two_gate"):
        model = QSEAModule(
            dim=32,
            hidden_dim=32,
            rank=8,
            v_l=space_loaded.v_l,
            u_r=space_loaded.u_r,
            variant=variant,
        )
        res = train_qsea(
            model=model,
            train_dataset=ds,
            dev_query_ids=bundle.dev_ids,
            e_dev=syn.src_query_embeddings["dev"],
            index=index,
            qrels=bundle.qrels,
            cfg=TrainConfig(warmup_epochs=1, joint_epochs=4, batch_size=32, lr=1e-3, seed=42),
            dev_m_star=oracle_dev.masks,
        )
        dev_diag = res.extra["dev_diagnostics"]
        assert dev_diag["mask_auroc"] is not None and np.isfinite(dev_diag["mask_auroc"])
        assert dev_diag["mask_f1"] is not None and np.isfinite(dev_diag["mask_f1"])
        assert np.isfinite(dev_diag["corr_gamma_g_gamma_r"])
        assert np.isfinite(dev_diag["mean_residual_share"])
        assert np.isfinite(dev_diag["frac_gamma_r_below_0.1"])

        test_aligned = res.model.transform_numpy(syn.src_query_embeddings["test"], device="cpu")
        _, doc_lists = index.search_ids(test_aligned, top_k=50)
        eval_res = evaluate_rankings(bundle.test_ids, doc_lists, bundle.qrels)
        assert eval_res.num_valid_queries == len(bundle.test_ids)
        assert eval_res.metrics["mrr@10"] > 0.0
    corpus_store.close()


def test_gpu_config_and_gitignore_rules() -> None:
    from qsea.utils.io import load_config

    repo_root = Path(__file__).resolve().parents[1]
    gitignore_lines = {
        line.strip()
        for line in (repo_root / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    required_ignores = {
        ".venv/",
        "outputs/",
        "hf_cache/",
        "*.npy",
        "*.memmap",
        "*.faiss",
        "*.index",
        "*.pt",
        "*.ckpt",
        "__pycache__/",
        ".pytest_cache/",
    }
    assert required_ignores.issubset(gitignore_lines)

    cfg = load_config(repo_root / "configs" / "mmarco_e5_gpu.yaml")
    assert cfg["backbone"] == "intfloat/multilingual-e5-large"
    assert cfg["encoding"]["fp16_autocast"] is True
    assert cfg["encoding"]["batch_size_passages"] == 128
    assert cfg["encoding"]["batch_size_queries"] == 256
    assert cfg["data"]["split_mode"] == "official_train_dev"
    assert cfg["data"]["n_train"] == 10000
    assert cfg["data"]["n_dev"] == 1000
    assert cfg["data"]["n_test"] == 1000
    assert cfg["data"]["corpus_size"] == 100000
    assert cfg["data"]["hard_negatives_k"] == 16
    assert cfg["data"]["mine_min_rank"] == 5
    assert cfg["model"]["gate_modes"] == ["single_gate", "two_gate"]
    assert len(cfg["seeds"]) == 3
