#!/usr/bin/env python3
"""Stage 02: Encode corpus/queries in FP16 memmap (single-file or resumable shards) & mine hard negatives."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from qsea.data.hard_negatives import mine_hard_negatives
from qsea.data.mmarco import load_split_bundle, load_tsv_id_text
from qsea.encoding.encoder import BackboneEncoder
from qsea.encoding.index import load_corpus_index
from qsea.utils.io import (
    EmbeddingStore,
    ShardedEmbeddingStore,
    build_manifest,
    load_config,
    load_json,
    save_json,
)


def _resolve_full_collection_source(config: dict[str, Any]) -> str:
    """Resolve full English MS MARCO collection TSV (local path, HF cache download, or HF stream URL)."""
    from huggingface_hub import hf_hub_download, hf_hub_url

    dcfg = config["data"]
    if dcfg.get("corpus_tsv_path") and Path(dcfg["corpus_tsv_path"]).exists():
        return str(dcfg["corpus_tsv_path"])

    repo_id = str(dcfg.get("dataset_name", "unicamp-dl/mmarco"))
    filename = "data/google/collections/english_collection.tsv"
    if bool(dcfg.get("download_full_collection_tsv", True)):
        dl_kwargs: dict[str, Any] = {"repo_id": repo_id, "repo_type": "dataset"}
        if dcfg.get("hf_cache_dir"):
            dl_kwargs["cache_dir"] = str(dcfg["hf_cache_dir"])
        print(f"[02_encode_and_mine] Ensuring local cached {filename} from {repo_id}...")
        return str(hf_hub_download(filename=filename, **dl_kwargs))

    return hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")


def run_encode_and_mine(config: dict[str, Any]) -> None:
    out_root = Path(config["output_dir"])
    mode = config.get("mode", "synthetic")
    backbone = str(config["backbone"])
    enc_cfg = config.get("encoding", {})
    data_cfg = config["data"]
    index_type = str(enc_cfg.get("index_type", "flat_ip"))
    storage_dtype = np.dtype(enc_cfg.get("dtype", "float16"))
    resume = bool(enc_cfg.get("resume", True))
    sharded = bool(enc_cfg.get("sharded", False))
    shard_size = int(enc_cfg.get("shard_size", 200_000))
    doc_chunk_size = int(enc_cfg.get("search_doc_chunk_size", 100_000))
    corpus_cache_dir = enc_cfg.get("corpus_cache_dir")
    sync_dir = enc_cfg.get("sync_dir")

    encoder: BackboneEncoder | None = None
    if mode != "synthetic":
        encoder = BackboneEncoder(
            model_name=backbone,
            device=enc_cfg.get("device", config.get("training", {}).get("device")),
            fp16_inference=bool(enc_cfg.get("fp16_inference", True)),
            fp16_autocast=bool(enc_cfg.get("fp16_autocast", True)),
            autocast_dtype=str(enc_cfg.get("autocast_dtype", "fp16")),
            cpu_bf16=bool(enc_cfg.get("cpu_bf16", False)),
            max_length_query=int(enc_cfg.get("max_length_query", 128)),
            max_length_doc=int(enc_cfg.get("max_length_doc", 256)),
        )
        print(
            f"[02_encode_and_mine] Loaded {backbone} (family={encoder.family}, "
            f"dim={encoder.dim}, device={encoder.device}, autocast={encoder.fp16_autocast} "
            f"[{encoder.autocast_dtype}])"
        )

    for lang in config["languages"]:
        lang_dir = out_root / lang
        emb_dir = lang_dir / "embeddings"
        emb_dir.mkdir(parents=True, exist_ok=True)
        bundle = load_split_bundle(lang_dir / "splits.json")
        is_full_corpus = bundle.metadata.get("corpus_mode") == "full"
        use_sharded = sharded or is_full_corpus

        encode_stats: dict[str, float | int | str] = {}
        if mode != "synthetic":
            assert encoder is not None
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
            if use_sharded:
                shards_dir = Path(corpus_cache_dir) if corpus_cache_dir else (emb_dir / "corpus_shards")
                if resume and (shards_dir / "corpus_shards.json").exists():
                    sharded_store = ShardedEmbeddingStore(shards_dir)
                    num_passages = sharded_store.total_rows
                    print(
                        f"[02_encode_and_mine] Reusing completed sharded corpus at {shards_dir} "
                        f"({num_passages:,} passages across {sharded_store.num_shards} shards)."
                    )
                else:
                    corpus_src = (
                        bundle.metadata.get("corpus_tsv_path")
                        or data_cfg.get("corpus_tsv_path")
                        or _resolve_full_collection_source(config)
                    )
                    sharded_store = encoder.encode_sharded_tsv_corpus(
                        tsv_source=corpus_src,
                        shards_dir=shards_dir,
                        shard_size=shard_size,
                        batch_size=doc_bs,
                        storage_dtype=storage_dtype,
                        resume=resume,
                        sync_dir=sync_dir,
                        show_progress=True,
                    )
                    num_passages = sharded_store.total_rows
            else:
                corpus_path = data_cfg.get("corpus_tsv_path") or bundle.metadata.get("corpus_tsv_path")
                if not corpus_path:
                    default_pilot = lang_dir / "pilot_corpus.tsv"
                    if default_pilot.exists():
                        corpus_path = str(default_pilot)
                if not corpus_path:
                    raise ValueError(
                        "mMARCO encoding requires data.corpus_tsv_path or prepared pilot_corpus.tsv."
                    )
                if resume and (emb_dir / "corpus.npy").exists() and (emb_dir / "corpus_ids.json").exists():
                    existing = EmbeddingStore.load(emb_dir, "corpus", mmap_mode="r")
                    num_passages = existing.shape[0]
                    existing.close()
                    print(f"[02_encode_and_mine] Reusing cached corpus.npy ({num_passages:,} passages).")
                else:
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
                    save_json(manifest, lang_dir / "manifest.json")
                    num_passages = len(corpus_ids)

            corpus_sec = time.perf_counter() - t_corpus_0

            t_queries_0 = time.perf_counter()
            total_queries_encoded = 0
            for split in ("train", "dev", "test"):
                qids = bundle.get_split_ids(split)
                src_prefix = f"queries_src_{split}"
                if not (resume and (emb_dir / f"{src_prefix}.npy").exists() and (emb_dir / f"{src_prefix}_ids.json").exists()):
                    encoder.encode_to_store(
                        ids=qids,
                        texts=[bundle.queries_src[q] for q in qids],
                        text_kind="query",
                        cache_dir=emb_dir,
                        prefix=src_prefix,
                        batch_size=query_bs,
                        storage_dtype=storage_dtype,
                    )
                    total_queries_encoded += len(qids)
                if all(q in bundle.queries_en for q in qids):
                    en_prefix = f"queries_en_{split}"
                    if not (resume and (emb_dir / f"{en_prefix}.npy").exists() and (emb_dir / f"{en_prefix}_ids.json").exists()):
                        encoder.encode_to_store(
                            ids=qids,
                            texts=[bundle.queries_en[q] for q in qids],
                            text_kind="query",
                            cache_dir=emb_dir,
                            prefix=en_prefix,
                            batch_size=query_bs,
                            storage_dtype=storage_dtype,
                        )
                        total_queries_encoded += len(qids)
            queries_sec = time.perf_counter() - t_queries_0

            encode_stats = {
                "backbone": backbone,
                "device": encoder.device,
                "sharded": use_sharded,
                "num_corpus_passages": num_passages,
                "num_queries_encoded_this_run": total_queries_encoded,
                "corpus_encode_sec": round(corpus_sec, 2),
                "queries_encode_sec": round(queries_sec, 2),
                "total_encode_sec": round(corpus_sec + queries_sec, 2),
                "corpus_passages_per_sec": round(num_passages / max(corpus_sec, 1e-6), 2),
            }
            save_json(encode_stats, lang_dir / "encoding_stats.json")
            print(
                f"[02_encode_and_mine] Corpus ({num_passages:,} passages) ready in {corpus_sec:.1f}s; "
                f"encoded {total_queries_encoded:,} queries in {queries_sec:.1f}s."
            )

        # Build or load memory-safe retrieval index (ShardedCorpusIndex or FaissIndex)
        index, corpus_store = load_corpus_index(
            emb_dir=emb_dir,
            index_type=index_type,
            corpus_cache_dir=corpus_cache_dir,
            device=enc_cfg.get("device"),
            doc_chunk_size=doc_chunk_size,
        )

        # Mine hard negatives strictly for train (supervision) and dev (offline feasibility diagnostics only)
        mine_splits = ("train", "dev") if bool(data_cfg.get("mine_dev_for_diagnostics", True)) else ("train",)
        for split in mine_splits:
            hn_file = lang_dir / f"hard_negatives_{split}.json"
            if resume and hn_file.exists():
                print(f"[02_encode_and_mine] Reusing cached {hn_file.name}.")
                continue
            q_store = EmbeddingStore.load(emb_dir, f"queries_src_{split}", mmap_mode="r")
            hn = mine_hard_negatives(
                query_ids=q_store.ids,
                query_embeddings=np.asarray(q_store.embeddings, dtype=np.float32),
                index=index,  # type: ignore[arg-type]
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
                hn_file,
            )
            q_store.close()
        corpus_store.close()
        print(
            f"[02_encode_and_mine] Built {index.backend} ({index_type}) index for '{lang}' "
            f"(N_corpus={index.ntotal:,}) and mined leak-free {', '.join(mine_splits)} hard negatives "
            f"(k={int(data_cfg.get('hard_negatives_k', 16))}, min_rank={int(data_cfg.get('mine_min_rank', 5))})."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode embeddings and mine hard negatives.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()
    run_encode_and_mine(load_config(args.config))


if __name__ == "__main__":
    main()
