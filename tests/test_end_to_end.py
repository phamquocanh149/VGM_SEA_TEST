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

    full_cfg = load_config(repo_root / "configs" / "mmarco_e5_full_colab_l4.yaml")
    assert full_cfg["backbone"] == "intfloat/multilingual-e5-large"
    assert full_cfg["data"]["split_mode"] == "official_train_dev"
    assert full_cfg["data"]["corpus_size"] is None
    assert full_cfg["encoding"]["sharded"] is True
    assert full_cfg["encoding"]["index_type"] == "chunked_exact_gpu"
    assert full_cfg["model"]["dropout"] == pytest.approx(0.1)
    assert full_cfg["model"]["gate_modes"] == ["single_gate", "two_gate"]

    v2_cfg = load_config(repo_root / "configs" / "mmarco_e5_full_colab_l4_v2.yaml")
    assert v2_cfg["output_dir"] == full_cfg["output_dir"]
    assert v2_cfg["encoding"]["corpus_cache_dir"] == full_cfg["encoding"]["corpus_cache_dir"]
    assert v2_cfg["model"]["use_linear_skip"] is True
    assert v2_cfg["model"]["init_linear_skip_ridge"] is True
    assert v2_cfg["model"]["gate_r_confidence_features"] is True
    assert v2_cfg["loss"]["use_in_batch_negatives"] is True
    assert v2_cfg["loss"]["reg_mode"] == "residual_focused"
    assert v2_cfg["loss"]["sel_loss_mode"] == "gain_weighted_bce"
    assert v2_cfg["training"]["lr_scheduler"] == "cosine"
    assert v2_cfg["training"]["show_progress"] is True

    v3_cfg = load_config(repo_root / "configs" / "mmarco_e5_full_colab_l4_v3_r128.yaml")
    assert v3_cfg["output_dir"] == v2_cfg["output_dir"]
    assert v3_cfg["encoding"]["corpus_cache_dir"] == v2_cfg["encoding"]["corpus_cache_dir"]
    assert v3_cfg["stage_a"]["rank"] == 128
    assert v3_cfg["stage_a"]["rank_sweep"] == [8, 16, 32, 64, 128]
    assert v3_cfg["model"]["mask_temperature"] == pytest.approx(0.5)
    assert v3_cfg["model"]["tune_gate_threshold"] is False
    assert v3_cfg["loss"]["lambda_en"] == pytest.approx(0.3)
    assert v3_cfg["loss"]["lambda_coef"] == pytest.approx(96.0)
    assert v3_cfg["loss"]["sparsity_mode"] == "target_density"
    assert v3_cfg["loss"]["target_mask_density"] == pytest.approx(0.58)
    assert v3_cfg["loss"]["eta_sparsity"] == pytest.approx(4.0)
    assert v3_cfg["loss"]["lambda_regret"] == pytest.approx(2.0)
    assert v3_cfg["loss"]["regret_margin"] == pytest.approx(0.02)
    assert v3_cfg["training"]["show_progress"] is False


def test_v3_r128_direction_b_end_to_end_mini_run(tmp_path: Path) -> None:
    from qsea.utils.io import load_config

    repo_root = Path(__file__).resolve().parents[1]
    v3_cfg = load_config(repo_root / "configs" / "mmarco_e5_full_colab_l4_v3_r128.yaml")

    syn = generate_synthetic_clir_dataset(
        lang="syn_v3",
        dim=24,
        n_train=64,
        n_dev=24,
        n_test=24,
        n_corpus=120,
        true_rank=8,
        seed=23,
    )
    bundle = syn.split_bundle
    doc_to_idx = {d: i for i, d in enumerate(syn.corpus_ids)}
    index = FaissIndex.from_embeddings(syn.corpus_embeddings, doc_ids=syn.corpus_ids)
    hn_train = mine_hard_negatives(
        bundle.train_ids, syn.src_query_embeddings["train"], index, bundle.qrels, num_negatives=6, min_rank=2
    )
    space = fit_alignment_space(
        syn.src_query_embeddings["train"],
        syn.en_query_embeddings["train"],
        rank=8,
        lang="syn_v3",
        backbone="synthetic-encoder",
        query_ids=bundle.train_ids,
    )
    oracle_tr = build_oracle_targets(
        "train",
        bundle.train_ids,
        syn.src_query_embeddings["train"],
        syn.en_query_embeddings["train"],
        bundle.qrels,
        hn_train.query_to_negatives,
        doc_to_idx,
        syn.corpus_embeddings,
        space,
    )
    ds = QSEATrainingDataset(
        bundle.train_ids,
        syn.src_query_embeddings["train"],
        syn.en_query_embeddings["train"],
        bundle.qrels,
        hn_train.query_to_negatives,
        doc_to_idx,
        syn.corpus_embeddings,
        oracle_tr,
    )

    mcfg = v3_cfg["model"]
    lcfg = v3_cfg["loss"]
    for variant in ("single_gate", "two_gate"):
        model = QSEAModule(
            dim=24,
            hidden_dim=24,
            rank=8,
            v_l=space.v_l,
            u_r=space.u_r,
            variant=variant,
            dropout=float(mcfg["dropout"]),
            init_gate_g_bias=float(mcfg["init_gate_g_bias"]),
            init_gate_r_bias=float(mcfg["init_gate_r_bias"]) if variant == "two_gate" else None,
            gate_r_confidence_features=(bool(mcfg["gate_r_confidence_features"]) and variant == "two_gate"),
            use_linear_skip=bool(mcfg["use_linear_skip"]),
            mask_temperature=float(mcfg["mask_temperature"]),
        )
        model.init_linear_skip_from_ridge(
            syn.src_query_embeddings["train"], oracle_tr.a_star, alpha=float(mcfg["ridge_skip_alpha"])
        )
        tcfg = TrainConfig(
            lr=1e-3,
            min_lr=1e-5,
            lr_scheduler="cosine",
            grad_clip_norm=1.0,
            batch_size=32,
            warmup_epochs=1,
            joint_epochs=2,
            use_in_batch_negatives=bool(lcfg["use_in_batch_negatives"]),
            temperature=float(lcfg["temperature"]),
            lambda_en=float(lcfg["lambda_en"]),
            lambda_coef=float(lcfg["lambda_coef"]),
            lambda_sel=float(lcfg["lambda_sel"]),
            sel_loss_mode=str(lcfg["sel_loss_mode"]),
            reg_mode=str(lcfg["reg_mode"]),
            lambda_res=float(lcfg["lambda_res"]),
            lambda_shift=float(lcfg["lambda_shift"]),
            sparsity_mode=str(lcfg["sparsity_mode"]),
            target_mask_density=float(lcfg["target_mask_density"]),
            eta_sparsity=float(lcfg["eta_sparsity"]),
            lambda_regret=float(lcfg["lambda_regret"]),
            regret_margin=float(lcfg["regret_margin"]),
            tune_gate_threshold=bool(mcfg["tune_gate_threshold"]),
            show_progress=bool(v3_cfg["training"]["show_progress"]),
            seed=42,
        )
        res = train_qsea(
            model, ds, bundle.dev_ids, syn.src_query_embeddings["dev"], index, bundle.qrels, tcfg
        )
        assert res.best_dev_metric >= 0.0
        p2_records = [h for h in res.history if h.get("phase") == 2.0]
        assert len(p2_records) == 2
        assert all("train_regret" in r and np.isfinite(r["train_regret"]) for r in p2_records)


def test_v2_training_upgrades_and_tqdm_progress_modes(tmp_path: Path) -> None:
    from qsea.models.baselines import LowRankMapper
    from qsea.training.trainer import train_low_rank_mapper

    syn = generate_synthetic_clir_dataset(
        lang="syn_v2",
        dim=24,
        n_train=64,
        n_dev=24,
        n_test=24,
        n_corpus=120,
        true_rank=6,
        seed=11,
    )
    bundle = syn.split_bundle
    doc_to_idx = {d: i for i, d in enumerate(syn.corpus_ids)}
    index = FaissIndex.from_embeddings(syn.corpus_embeddings, doc_ids=syn.corpus_ids)
    hn_train = mine_hard_negatives(
        bundle.train_ids, syn.src_query_embeddings["train"], index, bundle.qrels, num_negatives=6, min_rank=2
    )
    space = fit_alignment_space(
        syn.src_query_embeddings["train"],
        syn.en_query_embeddings["train"],
        rank=6,
        lang="syn_v2",
        backbone="synthetic-encoder",
        query_ids=bundle.train_ids,
    )
    oracle_tr = build_oracle_targets(
        "train",
        bundle.train_ids,
        syn.src_query_embeddings["train"],
        syn.en_query_embeddings["train"],
        bundle.qrels,
        hn_train.query_to_negatives,
        doc_to_idx,
        syn.corpus_embeddings,
        space,
    )
    ds = QSEATrainingDataset(
        bundle.train_ids,
        syn.src_query_embeddings["train"],
        syn.en_query_embeddings["train"],
        bundle.qrels,
        hn_train.query_to_negatives,
        doc_to_idx,
        syn.corpus_embeddings,
        oracle_tr,
    )

    for show_prog in (False, True):
        model = QSEAModule(
            dim=24,
            hidden_dim=24,
            rank=6,
            v_l=space.v_l,
            u_r=space.u_r,
            variant="two_gate",
            dropout=0.1,
            init_gate_g_bias=1.0,
            init_gate_r_bias=-1.5,
            gate_r_confidence_features=True,
            use_linear_skip=True,
        )
        model.init_linear_skip_from_ridge(syn.src_query_embeddings["train"], oracle_tr.a_star, alpha=10.0)
        cfg = TrainConfig(
            lr=1e-3,
            min_lr=1e-5,
            lr_scheduler="cosine",
            grad_clip_norm=1.0,
            batch_size=32,
            warmup_epochs=1,
            joint_epochs=2,
            use_in_batch_negatives=True,
            reg_mode="residual_focused",
            lambda_res=0.5,
            lambda_shift=0.15,
            eta_sparsity=0.03,
            sel_loss_mode="gain_weighted_bce",
            show_progress=show_prog,
            gate_g_threshold_grid=(0.0, 0.4),
            gate_r_threshold_grid=(0.0, 0.4),
            seed=42,
        )
        res = train_qsea(
            model, ds, bundle.dev_ids, syn.src_query_embeddings["dev"], index, bundle.qrels, cfg
        )
        assert res.best_dev_metric >= 0.0
        # Gate heads must be unfrozen at the end of Phase 2
        assert all(p.requires_grad for p in res.model.parameters())

    # Symmetric LowRankMapper with linear skip + residual_focused reg + in-batch negatives
    lrm = LowRankMapper(
        dim=24,
        hidden_dim=24,
        rank=6,
        v_l=space.v_l,
        u_r=space.u_r,
        variant="two_gate",
        dropout=0.1,
        init_gate_g_bias=1.0,
        init_gate_r_bias=-1.5,
        use_linear_skip=True,
    )
    lrm.init_linear_skip_from_ridge(syn.src_query_embeddings["train"], oracle_tr.a_star, alpha=10.0)
    lrm_res = train_low_rank_mapper(
        lrm,
        ds,
        bundle.dev_ids,
        syn.src_query_embeddings["dev"],
        index,
        bundle.qrels,
        TrainConfig(
            lr=1e-3,
            lr_scheduler="cosine",
            grad_clip_norm=1.0,
            batch_size=32,
            warmup_epochs=1,
            joint_epochs=2,
            use_in_batch_negatives=True,
            reg_mode="residual_focused",
            show_progress=False,
            seed=42,
        ),
    )
    assert lrm_res.best_dev_metric >= 0.0


def test_sharded_store_exact_chunked_search_and_dropout_param_count(tmp_path: Path) -> None:
    from qsea.encoding.index import ShardedCorpusIndex
    from qsea.utils.io import ShardedEmbeddingStore
    from qsea.utils.math_ops import safe_l2_norm

    # Verify dropout adds 0 trainable parameters (exact 279,105 & 279,362 preserved)
    sg = QSEAModule(dim=1024, hidden_dim=256, rank=32, variant="single_gate", dropout=0.1)
    tg = QSEAModule(dim=1024, hidden_dim=256, rank=32, variant="two_gate", dropout=0.1)
    assert sg.count_trainable_parameters() == 279_105
    assert tg.count_trainable_parameters() == 279_362

    # Build 3 FP16 shards and verify ShardedCorpusIndex == FaissIndex(flat_ip) exactly
    rng = np.random.default_rng(123)
    n_docs, dim = 250, 32
    docs_fp16 = safe_l2_norm(rng.standard_normal((n_docs, dim))).astype(np.float16)
    doc_ids = [f"p_{i:05d}" for i in range(n_docs)]
    queries = safe_l2_norm(rng.standard_normal((15, dim))).astype(np.float32)

    shards_dir = tmp_path / "corpus_shards"
    infos = []
    for sidx, start in enumerate(range(0, n_docs, 90)):
        end = min(n_docs, start + 90)
        info = ShardedEmbeddingStore.write_shard_atomic(
            shards_dir, sidx, docs_fp16[start:end], doc_ids[start:end], dtype=np.float16
        )
        assert ShardedEmbeddingStore.is_shard_done(shards_dir, sidx)
        infos.append(info)
    store = ShardedEmbeddingStore.finalize_manifest(
        shards_dir, infos, backbone="test", shard_size=90
    )
    assert store.total_rows == n_docs
    assert store.num_shards == 3

    # Exact chunked search vs flat_ip over identical FP16 vectors
    flat_idx = FaissIndex.from_embeddings(docs_fp16, doc_ids=doc_ids, index_type="flat_ip")
    sharded_idx = ShardedCorpusIndex(store, device="cpu", doc_chunk_size=40)

    s_flat, ids_flat = flat_idx.search_ids(queries, top_k=20)
    s_shard, ids_shard = sharded_idx.search_ids(queries, top_k=20)
    assert ids_shard == ids_flat
    np.testing.assert_allclose(s_shard, s_flat, atol=1e-5)

    # Verify sq_fp16 FAISS index builds and searches cleanly
    sq_idx = FaissIndex.from_embeddings(docs_fp16, doc_ids=doc_ids, index_type="sq_fp16")
    _, ids_sq = sq_idx.search_ids(queries, top_k=10)
    assert len(ids_sq) == len(queries) and len(ids_sq[0]) == 10

    # Verify active-doc subset extraction
    needed = ["p_00003", "p_00105", "p_00249"]
    sub = store.extract_subset(needed, dtype=np.float32, cache_dir=tmp_path / "sub_cache")
    for pid in needed:
        orig_i = doc_ids.index(pid)
        np.testing.assert_allclose(
            sub.get_by_ids([pid])[0], docs_fp16[orig_i].astype(np.float32), atol=1e-4
        )
    sub.close()
