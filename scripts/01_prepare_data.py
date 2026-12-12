#!/usr/bin/env python3
"""Stage 01: Prepare leak-free train/dev/test query splits strictly by original query ID."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from qsea.data.mmarco import (
    load_mmarco_official_train_dev_bundle,
    load_mmarco_pairs,
    load_tsv_id_text,
    save_split_bundle,
    split_query_pairs_by_counts,
    split_query_pairs_by_id,
    stream_mmarco_pilot_corpus,
)
from qsea.data.synthetic import generate_synthetic_clir_dataset
from qsea.utils.io import EmbeddingStore, build_manifest, load_config, save_json
from qsea.utils.seed import set_seed


def run_prepare_data(config: dict[str, Any]) -> None:
    out_root = Path(config["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    mode = config.get("mode", "synthetic")
    backbone = str(config["backbone"])
    languages = list(config["languages"])
    base_seed = int(config.get("seeds", [42])[0])

    for lang_idx, lang in enumerate(languages):
        lang_dir = out_root / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        lang_seed = base_seed + lang_idx * 100
        set_seed(lang_seed)

        if mode == "synthetic":
            dcfg = config["data"]
            syn = generate_synthetic_clir_dataset(
                lang=lang,
                dim=int(dcfg["dim"]),
                n_train=int(dcfg["n_train"]),
                n_dev=int(dcfg["n_dev"]),
                n_test=int(dcfg["n_test"]),
                n_corpus=int(dcfg["n_corpus"]),
                true_rank=int(dcfg.get("true_rank", 12)),
                helpful_fraction=float(dcfg.get("helpful_fraction", 0.6)),
                positives_per_query=int(dcfg.get("positives_per_query", 2)),
                seed=lang_seed,
            )
            save_split_bundle(syn.split_bundle, lang_dir / "splits.json")

            emb_dir = lang_dir / "embeddings"
            manifest = build_manifest(
                backbone=backbone,
                dataset_name=f"synthetic:{lang}",
                split_ids={
                    "train": syn.split_bundle.train_ids,
                    "dev": syn.split_bundle.dev_ids,
                    "test": syn.split_bundle.test_ids,
                    "corpus": syn.corpus_ids,
                },
                extra=syn.split_bundle.metadata,
            )
            storage_dtype = np.dtype(config.get("encoding", {}).get("dtype", "float16"))
            EmbeddingStore(syn.corpus_embeddings, syn.corpus_ids, manifest=manifest).save(
                emb_dir, "corpus", dtype=storage_dtype, manifest=manifest
            )
            for split in ("train", "dev", "test"):
                ids = syn.split_bundle.get_split_ids(split)
                EmbeddingStore(syn.src_query_embeddings[split], ids).save(
                    emb_dir, f"queries_src_{split}", dtype=storage_dtype
                )
                EmbeddingStore(syn.en_query_embeddings[split], ids).save(
                    emb_dir, f"queries_en_{split}", dtype=storage_dtype
                )
            print(
                f"[01_prepare_data] Prepared synthetic '{lang}': "
                f"train={len(syn.split_bundle.train_ids)}, "
                f"dev={len(syn.split_bundle.dev_ids)}, "
                f"test={len(syn.split_bundle.test_ids)}, "
                f"corpus={len(syn.corpus_ids)}"
            )
        elif mode == "mmarco":
            dcfg = config["data"]
            split_mode = str(dcfg.get("split_mode", "dev_small_split"))
            if split_mode == "official_train_dev":
                bundle = load_mmarco_official_train_dev_bundle(
                    lang=lang,
                    backbone=backbone,
                    n_train=int(dcfg["n_train"]),
                    n_dev=int(dcfg["n_dev"]),
                    n_test=int(dcfg["n_test"]),
                    seed=lang_seed,
                    hf_dataset_name=str(dcfg.get("dataset_name", "unicamp-dl/mmarco")),
                    dev_queries_split=str(dcfg.get("queries_split", "dev.small")),
                    cache_dir=dcfg.get("hf_cache_dir"),
                )
            else:
                pairs = load_mmarco_pairs(
                    lang=lang,
                    src_queries_path=dcfg.get(f"src_queries_{lang}_path"),
                    en_queries_path=dcfg.get("en_queries_path"),
                    qrels_path=dcfg.get("qrels_path"),
                    hf_dataset_name=str(dcfg.get("dataset_name", "unicamp-dl/mmarco")),
                    queries_split=str(dcfg.get("queries_split", "dev.small")),
                    cache_dir=dcfg.get("hf_cache_dir"),
                    max_queries=dcfg.get("max_queries"),
                )
                if all(k in dcfg for k in ("n_train", "n_dev", "n_test")):
                    bundle = split_query_pairs_by_counts(
                        pairs=pairs,
                        backbone=backbone,
                        n_train=int(dcfg["n_train"]),
                        n_dev=int(dcfg["n_dev"]),
                        n_test=int(dcfg["n_test"]),
                        seed=lang_seed,
                    )
                else:
                    bundle = split_query_pairs_by_id(
                        pairs=pairs,
                        backbone=backbone,
                        train_ratio=float(dcfg.get("train_ratio", 0.8)),
                        dev_ratio=float(dcfg.get("dev_ratio", 0.1)),
                        test_ratio=float(dcfg.get("test_ratio", 0.1)),
                        seed=lang_seed,
                    )

            # Collect 100% of positive passages referenced by train, dev, and test qrels
            all_qids = bundle.train_ids + bundle.dev_ids + bundle.test_ids
            required_pos_ids = sorted({doc_id for qid in all_qids for doc_id in bundle.qrels.get(qid, ())})
            avg_pos = float(np.mean([len(bundle.qrels.get(q, ())) for q in all_qids]))

            corpus_meta: dict[str, Any] = {}
            corpus_ids: list[str] = []
            corpus_tsv_path: Path | None = None
            target_corpus_size = dcfg.get("corpus_size", dcfg.get("pilot_corpus_size"))

            if target_corpus_size is not None:
                pilot_tsv = lang_dir / "pilot_corpus.tsv"
                corpus_seed = int(dcfg.get("corpus_seed", lang_seed))
                corpus_meta = stream_mmarco_pilot_corpus(
                    required_positive_ids=required_pos_ids,
                    target_corpus_size=int(target_corpus_size),
                    output_tsv_path=pilot_tsv,
                    corpus_seed=corpus_seed,
                    hf_dataset_name=str(dcfg.get("dataset_name", "unicamp-dl/mmarco")),
                )
                corpus_tsv_path = pilot_tsv
                corpus_map = load_tsv_id_text(pilot_tsv)
                corpus_ids = sorted(corpus_map.keys())
                bundle.metadata["corpus_tsv_path"] = str(pilot_tsv)
                bundle.metadata["corpus_meta"] = corpus_meta
            elif dcfg.get("corpus_tsv_path"):
                corpus_tsv_path = Path(dcfg["corpus_tsv_path"])
                corpus_map = load_tsv_id_text(corpus_tsv_path)
                corpus_ids = sorted(corpus_map.keys())
            else:
                corpus_map = {}

            save_split_bundle(bundle, lang_dir / "splits.json")
            split_id_map: dict[str, list[str]] = {
                "train": bundle.train_ids,
                "dev": bundle.dev_ids,
                "test": bundle.test_ids,
            }
            if corpus_ids:
                split_id_map["corpus"] = corpus_ids

            manifest = build_manifest(
                backbone=backbone,
                dataset_name=f"mmarco:{lang}",
                split_ids=split_id_map,
                extra={
                    "queries_split": str(dcfg.get("queries_split", "dev.small")),
                    "avg_positives_per_query": avg_pos,
                    "num_unique_positive_passages": len(required_pos_ids),
                    "corpus_sampling": corpus_meta,
                },
            )
            save_json(manifest, lang_dir / "manifest.json")
            print(
                f"[01_prepare_data] Prepared mMARCO '{lang}': "
                f"train={len(bundle.train_ids)}, dev={len(bundle.dev_ids)}, test={len(bundle.test_ids)}, "
                f"avg_pos/query={avg_pos:.3f}, corpus={len(corpus_ids):,} "
                f"(positives={len(required_pos_ids):,})"
            )

            # Data sanity check: print 3 sample train tuples
            if corpus_map:
                print("\n[01_prepare_data] Sample train alignment sanity check (3 examples):")
                for qid in bundle.train_ids[:3]:
                    pos_doc_id = bundle.qrels[qid][0]
                    snippet = corpus_map.get(pos_doc_id, "")[:180]
                    print(f"  - query_id={qid}")
                    print(f"      q_{lang}: {bundle.queries_src[qid]}")
                    print(f"      q_en : {bundle.queries_en[qid]}")
                    print(f"      doc[{pos_doc_id}]: {snippet}...")
                print()
        else:
            raise ValueError(f"Unsupported mode '{mode}' in 01_prepare_data.py")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leak-free Q-SEA query splits.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()
    run_prepare_data(load_config(args.config))


if __name__ == "__main__":
    main()
