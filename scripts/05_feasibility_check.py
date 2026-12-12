#!/usr/bin/env python3
"""Stage 05: Held-out dev Feasibility Check (Oracles + Residual Predictability Diagnostics)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from qsea.data.mmarco import load_split_bundle
from qsea.encoding.index import load_corpus_index
from qsea.evaluation.feasibility import (
    FeasibilityReport,
    format_feasibility_markdown,
    run_feasibility_check,
)
from qsea.stage_a.alignment_space import AlignmentSpace
from qsea.utils.io import EmbeddingStore, ShardedEmbeddingStore, load_config, load_json, save_json


def run_feasibility_stage(config: dict[str, Any]) -> dict[str, FeasibilityReport]:
    out_root = Path(config["output_dir"])
    enc_cfg = config.get("encoding", {})
    index_type = str(enc_cfg.get("index_type", "flat_ip"))
    max_k = config.get("stage_b", {}).get("max_k")
    top_k = int(config.get("evaluation", {}).get("top_k", 100))
    seed = int(config.get("seeds", [42])[0])

    reports: dict[str, FeasibilityReport] = {}
    md_sections: list[str] = ["# Q-SEA Pre-Training Feasibility Report", ""]

    for lang in config["languages"]:
        lang_dir = out_root / lang
        emb_dir = lang_dir / "embeddings"
        bundle = load_split_bundle(lang_dir / "splits.json")
        space = AlignmentSpace.load(lang_dir / "stage_a")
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
        z_dv = EmbeddingStore.load(emb_dir, "queries_en_dev", mmap_mode="r")
        hn_dev = load_json(lang_dir / "hard_negatives_dev.json")["query_to_negatives"]

        if isinstance(raw_corpus_store, ShardedEmbeddingStore):
            needed = set()
            for qid in e_dv.ids:
                needed.update(bundle.qrels.get(qid, ()))
                needed.update(hn_dev.get(qid, ()))
            doc_store = raw_corpus_store.extract_subset(
                needed_doc_ids=needed,
                dtype=np.float32,
                cache_dir=emb_dir,
                cache_prefix="active_corpus_subset",
            )
        else:
            doc_store = raw_corpus_store

        report = run_feasibility_check(
            alignment_space=space,
            e_train=np.asarray(e_tr.embeddings, dtype=np.float32),
            z_train=np.asarray(z_tr.embeddings, dtype=np.float32),
            dev_query_ids=e_dv.ids,
            e_dev=np.asarray(e_dv.embeddings, dtype=np.float32),
            z_dev=np.asarray(z_dv.embeddings, dtype=np.float32),
            qrels=bundle.qrels,
            dev_hard_negatives=hn_dev,
            doc_id_to_idx=doc_store.id_to_idx,
            corpus_embeddings=doc_store.embeddings,
            index=index,  # type: ignore[arg-type]
            max_k=max_k,
            top_k=top_k,
            seed=seed,
        )
        reports[lang] = report
        save_json(report.to_dict(), lang_dir / "feasibility.json")
        md_text = format_feasibility_markdown(report)
        (lang_dir / "feasibility.md").write_text(md_text, encoding="utf-8")
        md_sections.append(md_text)
        print(md_text)

        e_tr.close()
        z_tr.close()
        e_dv.close()
        z_dv.close()
        doc_store.close()
        raw_corpus_store.close()

    combined_md = "\n".join(md_sections)
    (out_root / "feasibility_report.md").write_text(combined_md, encoding="utf-8")
    save_json({k: v.to_dict() for k, v in reports.items()}, out_root / "feasibility_report.json")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage A/B feasibility check on dev.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()
    run_feasibility_stage(load_config(args.config))


if __name__ == "__main__":
    main()
