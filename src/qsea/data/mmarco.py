"""mMARCO parallel query pairing, leak-free ID splitting, and streaming pilot corpus builder."""

from __future__ import annotations

import csv
import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from tqdm import tqdm

from qsea.data.schemas import QueryPair, SplitBundle, validate_split_disjointness
from qsea.utils.io import DataLeakageError

MMARCO_LANG_MAP: dict[str, str] = {
    "vi": "vietnamese",
    "ja": "japanese",
    "ar": "arabic",
    "en": "english",
    "zh": "chinese",
    "fr": "french",
    "de": "german",
    "es": "spanish",
    "ru": "russian",
}

MSMARCO_COLLECTION_SIZE: int = 8_841_823


def load_tsv_id_text(path: str | Path) -> dict[str, str]:
    """Load a two-column tab-separated file (id \\t text) into a dictionary."""
    mapping: dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) == 2:
                mapping[parts[0].strip()] = parts[1].strip()
    return mapping


def load_qrels_tsv(path: str | Path) -> dict[str, list[str]]:
    """Load TREC or 2-column qrels TSV into {query_id: [positive_doc_ids]}."""
    qrels: dict[str, list[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) >= 4:
                qid, _, doc_id, rel = parts[0], parts[1], parts[2], float(parts[3])
                if rel <= 0:
                    continue
            elif len(parts) >= 2:
                qid, doc_id = parts[0], parts[1]
            else:
                continue
            qrels.setdefault(str(qid), [])
            if str(doc_id) not in qrels[str(qid)]:
                qrels[str(qid)].append(str(doc_id))
    return qrels


def download_mmarco_queries_and_qrels(
    lang: str,
    cache_dir: str | Path | None = None,
    hf_dataset_name: str = "unicamp-dl/mmarco",
    queries_split: str = "dev.small",
) -> tuple[Path, Path, Path]:
    """Download only lightweight mMARCO query & qrel TSVs via huggingface_hub (no 8.8M corpus)."""
    from huggingface_hub import hf_hub_download

    hf_lang = MMARCO_LANG_MAP.get(lang, lang)
    if queries_split == "dev.small":
        src_file = f"data/google/queries/dev/{hf_lang}_queries.dev.small.tsv"
        en_file = "data/google/queries/dev/english_queries.dev.small.tsv"
        qrels_file = "data/qrels.dev.small.tsv"
    elif queries_split == "dev":
        src_file = f"data/google/queries/dev/{hf_lang}_queries.dev.tsv"
        en_file = "data/google/queries/dev/english_queries.dev.tsv"
        qrels_file = "data/qrels.dev.tsv"
    else:
        raise ValueError(f"Unsupported queries_split '{queries_split}'. Expected 'dev.small' or 'dev'.")

    kwargs: dict[str, Any] = {"repo_id": hf_dataset_name, "repo_type": "dataset"}
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)

    src_path = Path(hf_hub_download(filename=src_file, **kwargs))
    en_path = Path(hf_hub_download(filename=en_file, **kwargs))
    qrels_path = Path(hf_hub_download(filename=qrels_file, **kwargs))
    return src_path, en_path, qrels_path


def iter_tsv_shards(
    source_path_or_url: str | Path,
    shard_size: int = 200_000,
):
    """Stream a 2-column TSV (id \\t text) from local disk or HTTP URL in constant-RAM shards.

    Yields `(shard_idx, doc_ids, doc_texts)` with at most `shard_size` rows in memory.
    """
    src = str(source_path_or_url)
    is_url = src.startswith("http://") or src.startswith("https://")
    shard_idx = 0
    doc_ids: list[str] = []
    doc_texts: list[str] = []

    if is_url:
        req = urllib.request.Request(src, headers={"User-Agent": "q-sea-sharded/0.1"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            for raw_line in resp:
                tab_idx = raw_line.find(b"\t")
                if tab_idx <= 0:
                    continue
                pid = raw_line[:tab_idx].decode("utf-8", errors="ignore").strip()
                txt = (
                    raw_line[tab_idx + 1 :]
                    .decode("utf-8", errors="replace")
                    .replace("\t", " ")
                    .replace("\r", " ")
                    .replace("\n", " ")
                    .strip()
                )
                doc_ids.append(pid)
                doc_texts.append(txt)
                if len(doc_ids) >= shard_size:
                    yield shard_idx, doc_ids, doc_texts
                    shard_idx += 1
                    doc_ids = []
                    doc_texts = []
    else:
        with open(src, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue
                doc_ids.append(parts[0].strip())
                doc_texts.append(parts[1].strip())
                if len(doc_ids) >= shard_size:
                    yield shard_idx, doc_ids, doc_texts
                    shard_idx += 1
                    doc_ids = []
                    doc_texts = []

    if doc_ids:
        yield shard_idx, doc_ids, doc_texts


def load_mmarco_official_train_dev_bundle(
    lang: str,
    backbone: str,
    n_train: int | None,
    n_dev: int | None,
    n_test: int | None,
    seed: int = 42,
    hf_dataset_name: str = "unicamp-dl/mmarco",
    dev_queries_split: str = "dev.small",
    cache_dir: str | Path | None = None,
) -> SplitBundle:
    """Load official mMARCO train queries for `train` and official dev queries split into `dev`/`test`.

    - If `n_dev` and `n_test` are None, splits ALL official `dev.small` queries 50/50 by `query_id`.
    - If `n_train` is None, uses all eligible official train queries found in `triples.train.ids.small.tsv`.
    - Strictly excludes ALL official dev query IDs from `train` to guarantee zero leakage.
    """
    from huggingface_hub import hf_hub_download, hf_hub_url

    hf_lang = MMARCO_LANG_MAP.get(lang, lang)
    dl_kwargs: dict[str, Any] = {"repo_id": hf_dataset_name, "repo_type": "dataset"}
    if cache_dir is not None:
        dl_kwargs["cache_dir"] = str(cache_dir)

    # 1. Official dev.small (or dev) -> strictly disjoint dev & test splits
    dev_pairs = load_mmarco_pairs(
        lang=lang,
        hf_dataset_name=hf_dataset_name,
        queries_split=dev_queries_split,
        cache_dir=cache_dir,
    )
    all_dev_source_ids = {p.query_id for p in dev_pairs}
    if n_dev is None and n_test is None:
        eff_dev = len(dev_pairs) // 2
        eff_test = len(dev_pairs) - eff_dev
    elif n_dev is not None and n_test is not None:
        eff_dev = int(n_dev)
        eff_test = int(n_test)
    else:
        raise ValueError("Specify both n_dev and n_test, or leave both null for full 50/50 dev.small split.")

    dev_needed = eff_dev + eff_test
    if len(dev_pairs) < dev_needed:
        raise ValueError(
            f"Requested n_dev+n_test={dev_needed}, but only {len(dev_pairs)} dev pairs available."
        )
    dev_pairs.sort(key=lambda p: p.query_id)
    rng = np.random.default_rng(seed)
    dev_perm = rng.permutation(len(dev_pairs))[:dev_needed]
    dev_sel = [dev_pairs[int(i)] for i in dev_perm[:eff_dev]]
    test_sel = [dev_pairs[int(i)] for i in dev_perm[eff_dev:dev_needed]]

    # 2. Official train queries + streamed train positive qrels from triples.train.ids.small.tsv
    tr_src_path = Path(
        hf_hub_download(filename=f"data/google/queries/train/{hf_lang}_queries.train.tsv", **dl_kwargs)
    )
    tr_en_path = Path(
        hf_hub_download(filename="data/google/queries/train/english_queries.train.tsv", **dl_kwargs)
    )
    tr_src_map = load_tsv_id_text(tr_src_path)
    tr_en_map = load_tsv_id_text(tr_en_path)
    # Exclude ALL official dev.small query IDs from train (stronger than excluding only sampled subset)
    eligible_train_ids = set(tr_src_map.keys()).intersection(tr_en_map.keys()) - all_dev_source_ids

    triples_url = hf_hub_url(
        repo_id=hf_dataset_name,
        filename="data/triples.train.ids.small.tsv",
        repo_type="dataset",
    )
    target_pool = (
        max(int(n_train) * 2, int(n_train) + 1000) if n_train is not None else None
    )
    train_qrels_pool: dict[str, list[str]] = {}
    req = urllib.request.Request(triples_url, headers={"User-Agent": "q-sea-gpu/0.1"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            parts = raw_line.decode("utf-8", errors="ignore").strip().split("\t")
            if len(parts) < 2:
                continue
            qid, pos_pid = parts[0].strip(), parts[1].strip()
            if qid not in eligible_train_ids:
                continue
            if not tr_src_map[qid].strip() or not tr_en_map[qid].strip():
                continue
            pos_list = train_qrels_pool.setdefault(qid, [])
            if pos_pid not in pos_list:
                pos_list.append(pos_pid)
            if target_pool is not None and len(train_qrels_pool) >= target_pool:
                break

    eff_train = len(train_qrels_pool) if n_train is None else int(n_train)
    if len(train_qrels_pool) < eff_train:
        raise ValueError(
            f"Requested n_train={eff_train}, but only {len(train_qrels_pool)} eligible train queries found."
        )

    sorted_train_pool = sorted(train_qrels_pool.keys())
    train_perm = rng.permutation(len(sorted_train_pool))[:eff_train]
    train_ids = [sorted_train_pool[int(i)] for i in train_perm]
    dev_ids = [p.query_id for p in dev_sel]
    test_ids = [p.query_id for p in test_sel]
    validate_split_disjointness(train_ids, dev_ids, test_ids)

    qrels: dict[str, list[str]] = {}
    queries_src: dict[str, str] = {}
    queries_en: dict[str, str] = {}
    for qid in train_ids:
        qrels[qid] = train_qrels_pool[qid]
        queries_src[qid] = tr_src_map[qid]
        queries_en[qid] = tr_en_map[qid]
    for p in dev_sel + test_sel:
        qrels[p.query_id] = list(p.positive_doc_ids)
        queries_src[p.query_id] = p.query_src
        assert p.query_en is not None
        queries_en[p.query_id] = p.query_en

    return SplitBundle(
        lang=lang,
        backbone=backbone,
        train_ids=train_ids,
        dev_ids=dev_ids,
        test_ids=test_ids,
        qrels=qrels,
        queries_src=queries_src,
        queries_en=queries_en,
        metadata={
            "split_mode": "official_train_dev",
            "split_seed": seed,
            "n_train": eff_train,
            "n_dev": eff_dev,
            "n_test": eff_test,
        },
    )


def stream_mmarco_pilot_corpus(
    required_positive_ids: Sequence[str],
    target_corpus_size: int,
    output_tsv_path: str | Path,
    corpus_seed: int = 42,
    hf_dataset_name: str = "unicamp-dl/mmarco",
    collection_filename: str = "data/google/collections/english_collection.tsv",
    total_collection_size: int = MSMARCO_COLLECTION_SIZE,
) -> dict[str, Any]:
    """Stream real MS MARCO English passages from HF Hub without downloading all 8.8M passages.

    Guarantees:
    - Includes 100% of `required_positive_ids` referenced by train/dev/test qrels.
    - Adds uniformly sampled real MS MARCO distractor passages up to `target_corpus_size`.
    - Writes a compact local TSV (`output_tsv_path`) and returns sampling provenance metadata.
    """
    from huggingface_hub import hf_hub_url

    pos_set = {str(pid) for pid in required_positive_ids}
    if target_corpus_size < len(pos_set):
        raise ValueError(
            f"target_corpus_size ({target_corpus_size}) < number of required positive passages ({len(pos_set)})."
        )

    n_distractors = target_corpus_size - len(pos_set)
    rng = np.random.default_rng(corpus_seed)

    # Deterministically sample distractor integer IDs excluding positive IDs
    distractor_set: set[str] = set()
    while len(distractor_set) < n_distractors:
        needed = n_distractors - len(distractor_set)
        draw = rng.integers(0, total_collection_size, size=int(needed * 1.1) + 64)
        for val in draw:
            s = str(int(val))
            if s not in pos_set and s not in distractor_set:
                distractor_set.add(s)
                if len(distractor_set) >= n_distractors:
                    break

    target_set = pos_set | distractor_set
    out_path = Path(output_tsv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    url = hf_hub_url(
        repo_id=hf_dataset_name,
        filename=collection_filename,
        repo_type="dataset",
    )

    collected_pos: set[str] = set()
    collected_dist: set[str] = set()
    lines_scanned = 0

    req = urllib.request.Request(url, headers={"User-Agent": "q-sea-pilot/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(
        out_path, "w", encoding="utf-8", newline="\n"
    ) as out_f:
        pbar = tqdm(
            total=len(target_set),
            desc=f"Streaming mMARCO pilot corpus ({len(target_set):,} passages)",
            unit="doc",
        )
        for raw_line in resp:
            lines_scanned += 1
            tab_idx = raw_line.find(b"\t")
            if tab_idx <= 0:
                continue
            pid_str = raw_line[:tab_idx].decode("utf-8", errors="ignore").strip()
            if pid_str in target_set:
                text_str = raw_line[tab_idx + 1 :].decode("utf-8", errors="replace").strip()
                # Sanitize embedded newlines/tabs so TSV stays strictly 2-column
                text_str = text_str.replace("\t", " ").replace("\r", " ").replace("\n", " ")
                out_f.write(f"{pid_str}\t{text_str}\n")
                if pid_str in pos_set:
                    collected_pos.add(pid_str)
                else:
                    collected_dist.add(pid_str)
                pbar.update(1)
                if len(collected_pos) + len(collected_dist) >= len(target_set):
                    break
        pbar.close()

    missing_pos = pos_set.difference(collected_pos)
    if missing_pos:
        raise RuntimeError(
            f"Missing {len(missing_pos)} required positive passages from streamed collection: "
            f"{sorted(missing_pos)[:5]}"
        )

    return {
        "source_repo": hf_dataset_name,
        "source_file": collection_filename,
        "output_tsv_path": str(out_path),
        "corpus_seed": int(corpus_seed),
        "num_positive_passages": len(collected_pos),
        "num_distractor_passages": len(collected_dist),
        "total_passages": len(collected_pos) + len(collected_dist),
        "lines_scanned": lines_scanned,
    }


def load_mmarco_pairs(
    lang: str,
    src_queries_path: str | Path | None = None,
    en_queries_path: str | Path | None = None,
    qrels_path: str | Path | None = None,
    hf_dataset_name: str = "unicamp-dl/mmarco",
    queries_split: str = "dev.small",
    cache_dir: str | Path | None = None,
    max_queries: int | None = None,
) -> list[QueryPair]:
    """Load parallel (L, EN) mMARCO queries paired strictly by original query ID.

    Supports either local TSV files or lightweight Hugging Face Hub downloads of the exact
    mMARCO query & qrel TSVs (avoiding full 8.8M corpus downloads).
    """
    if src_queries_path is None or en_queries_path is None:
        src_queries_path, en_queries_path, dl_qrels_path = download_mmarco_queries_and_qrels(
            lang=lang,
            cache_dir=cache_dir,
            hf_dataset_name=hf_dataset_name,
            queries_split=queries_split,
        )
        if qrels_path is None:
            qrels_path = dl_qrels_path

    src_map = load_tsv_id_text(src_queries_path)
    en_map = load_tsv_id_text(en_queries_path)
    qrels = load_qrels_tsv(qrels_path) if qrels_path is not None else {}

    # Pair strictly by intersection of original query IDs (and non-empty qrels)
    common_ids = sorted(set(src_map.keys()).intersection(en_map.keys()))
    if qrels:
        common_ids = [qid for qid in common_ids if qid in qrels and len(qrels[qid]) > 0]
    if max_queries is not None:
        common_ids = common_ids[:max_queries]

    pairs: list[QueryPair] = []
    for qid in common_ids:
        src_text = src_map[qid].strip()
        en_text = en_map[qid].strip()
        if not src_text or not en_text:
            continue
        pairs.append(
            QueryPair(
                query_id=qid,
                lang=lang,
                query_src=src_text,
                query_en=en_text,
                positive_doc_ids=tuple(qrels.get(qid, ())),
            )
        )
    return pairs


def split_query_pairs_by_counts(
    pairs: Sequence[QueryPair],
    backbone: str,
    n_train: int,
    n_dev: int,
    n_test: int,
    seed: int = 42,
) -> SplitBundle:
    """Split parallel QueryPairs into exact disjoint train/dev/test counts by original query ID."""
    total_needed = int(n_train) + int(n_dev) + int(n_test)
    if len(pairs) < total_needed:
        raise ValueError(
            f"Requested n_train+n_dev+n_test={total_needed} queries, but only {len(pairs)} valid pairs available."
        )

    seen_ids: set[str] = set()
    unique_pairs: list[QueryPair] = []
    for p in pairs:
        if p.query_id in seen_ids:
            raise DataLeakageError(f"Duplicate query_id '{p.query_id}' in input QueryPairs.")
        seen_ids.add(p.query_id)
        unique_pairs.append(p)

    unique_pairs.sort(key=lambda p: p.query_id)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_pairs))[:total_needed]

    train_idx = perm[:n_train]
    dev_idx = perm[n_train : n_train + n_dev]
    test_idx = perm[n_train + n_dev : total_needed]

    train_ids = [unique_pairs[int(i)].query_id for i in train_idx]
    dev_ids = [unique_pairs[int(i)].query_id for i in dev_idx]
    test_ids = [unique_pairs[int(i)].query_id for i in test_idx]
    validate_split_disjointness(train_ids, dev_ids, test_ids)

    selected_pairs = [unique_pairs[int(i)] for i in perm]
    lang = selected_pairs[0].lang
    qrels = {p.query_id: list(p.positive_doc_ids) for p in selected_pairs if p.positive_doc_ids}
    queries_src = {p.query_id: p.query_src for p in selected_pairs}
    queries_en = {p.query_id: p.query_en for p in selected_pairs if p.query_en is not None}

    return SplitBundle(
        lang=lang,
        backbone=backbone,
        train_ids=train_ids,
        dev_ids=dev_ids,
        test_ids=test_ids,
        qrels=qrels,
        queries_src=queries_src,
        queries_en=queries_en,
        metadata={
            "split_seed": seed,
            "n_train": int(n_train),
            "n_dev": int(n_dev),
            "n_test": int(n_test),
        },
    )


def split_query_pairs_by_id(
    pairs: Sequence[QueryPair],
    backbone: str,
    train_ratio: float = 0.8,
    dev_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> SplitBundle:
    """Split parallel QueryPairs into strictly disjoint train/dev/test splits by query ID.

    Must be executed BEFORE hard negative mining and Stage A SVD fitting to guarantee zero leakage.
    """
    if not pairs:
        raise ValueError("Cannot split an empty list of QueryPairs.")
    total_ratio = train_ratio + dev_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    seen_ids: set[str] = set()
    unique_pairs: list[QueryPair] = []
    for p in pairs:
        if p.query_id in seen_ids:
            raise DataLeakageError(f"Duplicate query_id '{p.query_id}' in input QueryPairs.")
        seen_ids.add(p.query_id)
        unique_pairs.append(p)

    # Sort first so permutation is invariant to input ordering
    unique_pairs.sort(key=lambda p: p.query_id)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_pairs))

    n = len(unique_pairs)
    n_train = max(1, int(round(n * train_ratio)))
    n_dev = max(1, int(round(n * dev_ratio)))
    if n_train + n_dev >= n:
        n_train = max(1, n - 2)
        n_dev = 1
    train_idx = perm[:n_train]
    dev_idx = perm[n_train : n_train + n_dev]
    test_idx = perm[n_train + n_dev :]

    train_ids = [unique_pairs[int(i)].query_id for i in train_idx]
    dev_ids = [unique_pairs[int(i)].query_id for i in dev_idx]
    test_ids = [unique_pairs[int(i)].query_id for i in test_idx]
    validate_split_disjointness(train_ids, dev_ids, test_ids)

    lang = unique_pairs[0].lang
    qrels = {p.query_id: list(p.positive_doc_ids) for p in unique_pairs if p.positive_doc_ids}
    queries_src = {p.query_id: p.query_src for p in unique_pairs}
    queries_en = {p.query_id: p.query_en for p in unique_pairs if p.query_en is not None}

    return SplitBundle(
        lang=lang,
        backbone=backbone,
        train_ids=train_ids,
        dev_ids=dev_ids,
        test_ids=test_ids,
        qrels=qrels,
        queries_src=queries_src,
        queries_en=queries_en,
        metadata={
            "split_seed": seed,
            "train_ratio": train_ratio,
            "dev_ratio": dev_ratio,
            "test_ratio": test_ratio,
        },
    )


def save_split_bundle(bundle: SplitBundle, path: str | Path) -> Path:
    """Serialize a SplitBundle to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "lang": bundle.lang,
        "backbone": bundle.backbone,
        "train_ids": bundle.train_ids,
        "dev_ids": bundle.dev_ids,
        "test_ids": bundle.test_ids,
        "qrels": bundle.qrels,
        "queries_src": bundle.queries_src,
        "queries_en": bundle.queries_en,
        "metadata": bundle.metadata,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out


def load_split_bundle(path: str | Path) -> SplitBundle:
    """Load and validate a SplitBundle from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return SplitBundle(
        lang=str(payload["lang"]),
        backbone=str(payload["backbone"]),
        train_ids=list(payload["train_ids"]),
        dev_ids=list(payload["dev_ids"]),
        test_ids=list(payload["test_ids"]),
        qrels={str(k): list(v) for k, v in payload["qrels"].items()},
        queries_src=dict(payload.get("queries_src", {})),
        queries_en=dict(payload.get("queries_en", {})),
        metadata=dict(payload.get("metadata", {})),
    )
