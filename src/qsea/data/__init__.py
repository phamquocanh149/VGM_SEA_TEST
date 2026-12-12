"""Data schemas, loaders, synthetic generator, and leak-free hard negative mining."""

from qsea.data.hard_negatives import mine_hard_negatives
from qsea.data.mmarco import load_mmarco_pairs, split_query_pairs_by_id
from qsea.data.schemas import (
    HardNegativeSet,
    OracleTargets,
    QueryPair,
    SplitBundle,
    XORQuery,
    validate_split_disjointness,
)
from qsea.data.synthetic import SyntheticCLIRDataset, generate_synthetic_clir_dataset
from qsea.data.xor_retrieve import (
    answer_in_token_budget,
    load_wiki_passages,
    load_xor_queries,
    normalize_answer_text,
)

__all__ = [
    "HardNegativeSet",
    "OracleTargets",
    "QueryPair",
    "SplitBundle",
    "SyntheticCLIRDataset",
    "XORQuery",
    "answer_in_token_budget",
    "generate_synthetic_clir_dataset",
    "load_mmarco_pairs",
    "load_wiki_passages",
    "load_xor_queries",
    "mine_hard_negatives",
    "normalize_answer_text",
    "split_query_pairs_by_id",
    "validate_split_disjointness",
]
