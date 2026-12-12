"""XOR-Retrieve out-of-domain loader and native token-budget answer matching."""

from __future__ import annotations

import csv
import json
import re
import string
import unicodedata
from pathlib import Path
from typing import Sequence

from qsea.data.schemas import XORQuery

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_WS_RE = re.compile(r"\s+")


def normalize_answer_text(text: str) -> str:
    """Normalize text for XOR-Retrieve / DPR string containment matching."""
    text = unicodedata.normalize("NFD", text).lower()
    text = text.translate(_PUNCT_TABLE)
    text = _WS_RE.sub(" ", text).strip()
    return text


def tokenize_for_budget(text: str) -> list[str]:
    """Whitespace word tokenizer matching XOR-Retrieve token budget counting."""
    return text.strip().split()


def answer_in_token_budget(
    passages: Sequence[str],
    answers: Sequence[str],
    token_budget: int,
) -> bool:
    """Return True if any normalized ground-truth answer appears within `token_budget` tokens.

    Concatenates retrieved passages in rank order up to `token_budget` tokens.
    """
    if token_budget <= 0 or not answers or not passages:
        return False

    collected_tokens: list[str] = []
    for passage in passages:
        remaining = token_budget - len(collected_tokens)
        if remaining <= 0:
            break
        tokens = tokenize_for_budget(passage)
        collected_tokens.extend(tokens[:remaining])

    concat_norm = normalize_answer_text(" ".join(collected_tokens))
    if not concat_norm:
        return False

    for ans in answers:
        ans_norm = normalize_answer_text(ans)
        if ans_norm and ans_norm in concat_norm:
            return True
    return False


def load_xor_queries(
    path: str | Path,
    languages: Sequence[str] | None = None,
) -> list[XORQuery]:
    """Load XOR-Retrieve queries from JSONL (no parallel English query required)."""
    allowed = set(languages) if languages is not None else None
    queries: list[XORQuery] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            lang = str(row.get("lang", "")).strip()
            if allowed is not None and lang not in allowed:
                continue
            raw_answers = row.get("answers", [])
            if isinstance(raw_answers, str):
                raw_answers = [raw_answers]
            queries.append(
                XORQuery(
                    query_id=str(row["id"]),
                    lang=lang,
                    question=str(row["question"]),
                    answers=tuple(str(a) for a in raw_answers),
                )
            )
    return queries


def load_wiki_passages(
    path: str | Path,
    max_passages: int | None = None,
) -> tuple[list[str], list[str]]:
    """Load DPR/XOR English Wikipedia 100-word passages TSV (id, text, title)."""
    doc_ids: list[str] = []
    texts: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if header is not None and header[0].lower() != "id":
            doc_ids.append(str(header[0]))
            title = header[2] if len(header) > 2 else ""
            texts.append(f"{title} {header[1]}".strip())
        for row in reader:
            if len(row) < 2:
                continue
            doc_ids.append(str(row[0]))
            title = row[2] if len(row) > 2 else ""
            texts.append(f"{title} {row[1]}".strip())
            if max_passages is not None and len(doc_ids) >= max_passages:
                break
    return doc_ids, texts
