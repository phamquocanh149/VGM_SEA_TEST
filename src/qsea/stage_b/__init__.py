"""Stage B: Offline Relevance Oracle (Linear Margin, Cosine-Aware Greedy, Alignment-Only)."""

from qsea.stage_b.oracle import (
    build_oracle_targets,
    compute_alignment_only_oracle,
    compute_centroids_and_margin_direction,
    compute_cosine_greedy_oracle,
    compute_linear_margin_oracle,
)

__all__ = [
    "build_oracle_targets",
    "compute_alignment_only_oracle",
    "compute_centroids_and_margin_direction",
    "compute_cosine_greedy_oracle",
    "compute_linear_margin_oracle",
]
