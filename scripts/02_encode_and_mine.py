#!/usr/bin/env python3
"""Stage 02: Encode corpus/queries in FP16 memmap (if real text) and mine hard negatives."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from qsea.data.hard_negatives import mine_hard_negatives
from qsea.data.mmarco import load_split_bundle, load_tsv_id_text
from qsea.encoding.encoder import BackboneEncoder
from qsea.encoding.index import FaissIndex
from qsea.utils.io import EmbeddingStore, build_manifest, load_config, load_json, save_json


def run_encode_and_mine(config: dict[str, Any]) -> None:
    out_root = Path(config["output_dir"])
    mode = config.get("mode", "synthetic")
    backbone = str(config["backbone"])
    enc_cfg = config.get("encoding", {})
    data_cfg = config["data"]
    index_type = str(enc_cfg.get("index_type", "flat_ip"))
    storage_dtype = np.dtype(enc_cfg.get("dtype", "float16"))

    encoder: BackboneEncoder | None = None
    if mode != "synthetic":
        encoder = BackboneEncoder(
            model_name=backbone,
            device=enc_cfg.get("device", config.get("training", {}).get("device")),
            fp16_inference=bool(enc_cfg.get("fp16_inference", True)),
            fp16_autocast=bool(enc_cfg.get("fp16_autocast", True)),
            cpu_bf16=bool(enc_cfg.get("cpu_bf16", False)),
            max_length_query=int(enc_cfg.get("max_length_query", 128)),
            max_length_doc=int(enc_cfg.get("max_length_doc", 256)),
        )
        print(
            f"[02_encode_and_mine] Loaded {backbone} (family={encoder.family}, "
            f"dim={encoder.dim}, device={encoder.device}, fp16={encoder.fp16_inference}, "
            f"cpu_bf16={encoder.cpu_bf16})"
        )

    for lang in config["languages"]:
        lang_dir = out_root / lang
        emb_dir = lang_dir / "embeddings"
        bundle = load_split_bundle(lang_dir / "splits.json")

        encode_stats: dict[str, float | int | str] = {}
        if mode != "synthetic":
            assert encoder is not None
            corpus_path = data_cfg.get("corpus_tsv_path") or bundle.metadata.get("corpus_tsv_path")
            if not corpus_path:
                default_pilot = lang_dir / "pilot_corpus.tsv"
                if default_pilot.exists():
                    corpus_path = str(default_pilot)
            if not corpus_path:
                raise ValueError("mMARCO encoding requires data.corpus_tsv_path or prepared pilot_corpus.tsv.")

            corpus_map = load_tsv_id_text(corpus_path)
            corpus_ids = sorted(corpus_map.keys())
            corpus_texts = [corpus_map[cid] for cid in corpus_ids]

            prior_manifest_path = lang_dir / "manifest.json"
            prior_extra = (
                load_json(prior_manifest_path).get("extra", {})
                if prior_manifest_path.exists()
                else {}
            )
            manifest = build_manifest(
                backbone=backbone,
                dataset_name=f"{mode}:{lang}",
                split_ids={
                    "train": bundle.train_ids,
                    "dev": bundle.dev_ids,
                    "test": bundle.test_ids,
                    "corpus": corpus_ids,
                },
                extra={
                    **prior_extra,
                    "encoding_device": encoder.device,
                    "storage_dtype": str(storage_dtype),
                    "max_length_query": encoder.max_length_query,
                    "max_length_doc": encoder.max_length_doc,
                },
            )

            doc_bs = int(
                enc_cfg.get(
                    "batch_size_passages",
                    enc_cfg.get("doc_batch_size", enc_cfg.get("batch_size", 64)),
                )
            )
            query_bs = int(
                enc_cfg.get(
                    "batch_size_queries",
                    enc_cfg.get("query_batch_size", enc_cfg.get("batch_size", 128)),
                )
            )

            t_corpus_0 = time.perf_counter()
            encoder.encode_to_store(
                ids=corpus_ids,
                texts=corpus_texts,
                text_kind="document",
                cache_dir=emb_dir,
                prefix="corpus",
                batch_size=doc_bs,
                storage_dtype=storage_dtype,
                manifest=manifest,
            )
            corpus_sec = time.perf_counter() - t_corpus_0

            t_queries_0 = time.perf_counter()
            total_queries_encoded = 0
            for split in ("train", "dev", "test"):
                qids = bundle.get_split_ids(split)
                encoder.encode_to_store(
                    ids=qids,
                    texts=[bundle.queries_src[q] for q in qids],
                    text_kind="query",
                    cache_dir=emb_dir,
                    prefix=f"queries_src_{split}",
                    batch_size=query_bs,
                    storage_dtype=storage_dtype,
                )
                total_queries_encoded += len(qids)
                if all(q in bundle.queries_en for q in qids):
                    encoder.encode_to_store(
                        ids=qids,
                        texts=[bundle.queries_en[q] for q in qids],
                        text_kind="query",
                        cache_dir=emb_dir,
                        prefix=f"queries_en_{split}",
                        batch_size=query_bs,
                        storage_dtype=storage_dtype,
                    )
                    total_queries_encoded += len(qids)
            queries_sec = time.perf_counter() - t_queries_0

            encode_stats = {
                "backbone": backbone,
                "device": encoder.device,
                "num_corpus_passages": len(corpus_ids),
                "num_queries_encoded_total": total_queries_encoded,
                "corpus_encode_sec": round(corpus_sec, 2),
                "queries_encode_sec": round(queries_sec, 2),
                "total_encode_sec": round(corpus_sec + queries_sec, 2),
                "corpus_passages_per_sec": round(len(corpus_ids) / max(corpus_sec, 1e-6), 2),
            }
            save_json(encode_stats, lang_dir / "encoding_stats.json")
            save_json(manifest, lang_dir / "manifest.json")
            print(
                f"[02_encode_and_mine] Encoded {len(corpus_ids):,} passages in {corpus_sec:.1f}s "
                f"({encode_stats['corpus_passages_per_sec']} p/s) and {total_queries_encoded:,} queries in {queries_sec:.1f}s."
            )

        corpus_store = EmbeddingStore.load(emb_dir, "corpus", mmap_mode="r")
        index = FaissIndex.from_embeddings(
            corpus_store.embeddings,
            doc_ids=corpus_store.ids,
            index_type=index_type,
        )

        # Mine hard negatives strictly for train (supervision) and dev (offline feasibility diagnostics only)
        mine_splits = ("train", "dev") if bool(data_cfg.get("mine_dev_for_diagnostics", True)) else ("train",)
        for split in mine_splits:
            q_store = EmbeddingStore.load(emb_dir, f"queries_src_{split}", mmap_mode="r")
            hn = mine_hard_negatives(
                query_ids=q_store.ids,
                query_embeddings=np.asarray(q_store.embeddings, dtype=np.float32),
                index=index,
                qrels=bundle.qrels,
                num_negatives=int(data_cfg.get("hard_negatives_k", 16)),
                mine_top_k=int(data_cfg.get("mine_top_k", 100)),
                min_rank=int(data_cfg.get("mine_min_rank", 5)),
                split=split,
            )
            save_json(
                {
                    "split": hn.split,
                    "min_rank": hn.min_rank,
                    "top_k": hn.top_k,
                    "query_to_negatives": hn.query_to_negatives,
                },
                lang_dir / f"hard_negatives_{split}.json",
            )
            q_store.close()
        corpus_store.close()
        print(
            f"[02_encode_and_mine] Built {index.backend} ({index_type}) index for '{lang}' "
            f"(N_corpus={index.ntotal}) and mined leak-free {', '.join(mine_splits)} hard negatives "
            f"(k={int(data_cfg.get('hard_negatives_k', 16))}, min_rank={int(data_cfg.get('mine_min_rank', 5))})."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode embeddings and mine hard negatives.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()
    run_encode_and_mine(load_config(args.config))


if __name__ == "__main__":
    main()
