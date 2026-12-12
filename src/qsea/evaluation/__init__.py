"""Evaluation metrics, statistical significance testing, and feasibility diagnostics."""

from qsea.evaluation.feasibility import (
    FeasibilityReport,
    format_feasibility_markdown,
    run_feasibility_check,
)
from qsea.evaluation.metrics import (
    EvaluationResult,
    compute_alignment_diagnostics,
    compute_mask_quality,
    compute_qsea_gate_and_mask_diagnostics,
    compute_residual_share,
    evaluate_rankings,
    evaluate_xor_retrieve,
    extract_post_threshold_gate_arrays,
    harm_rate,
    measure_inference_latency,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    recovery_rate,
    safe_pearson_corr,
    summarize_distribution,
    summarize_pooled_gate_arrays,
)
from qsea.evaluation.stats import (
    BootstrapResult,
    aggregate_multi_seed_metrics,
    holm_bonferroni_correction,
    paired_bootstrap_test,
)

__all__ = [
    "BootstrapResult",
    "EvaluationResult",
    "FeasibilityReport",
    "aggregate_multi_seed_metrics",
    "compute_alignment_diagnostics",
    "compute_mask_quality",
    "compute_qsea_gate_and_mask_diagnostics",
    "compute_residual_share",
    "evaluate_rankings",
    "evaluate_xor_retrieve",
    "format_feasibility_markdown",
    "harm_rate",
    "holm_bonferroni_correction",
    "measure_inference_latency",
    "mrr_at_k",
    "ndcg_at_k",
    "paired_bootstrap_test",
    "recall_at_k",
    "recovery_rate",
    "run_feasibility_check",
    "safe_pearson_corr",
    "summarize_distribution",
]
