"""Paired bootstrap significance tests, Holm-Bonferroni correction, and multi-seed aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    """Paired bootstrap confidence interval and two-sided p-value for (A - B)."""

    mean_a: float
    mean_b: float
    mean_delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_queries: int
    n_resamples: int


def paired_bootstrap_test(
    scores_a: Mapping[str, float] | Sequence[float] | np.ndarray,
    scores_b: Mapping[str, float] | Sequence[float] | np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Seeded paired bootstrap over query IDs producing (1 - alpha) CI and two-sided p-value."""
    if isinstance(scores_a, Mapping) and isinstance(scores_b, Mapping):
        common_ids = sorted(set(scores_a.keys()).intersection(scores_b.keys()))
        arr_a = np.array([scores_a[q] for q in common_ids], dtype=np.float64)
        arr_b = np.array([scores_b[q] for q in common_ids], dtype=np.float64)
    else:
        arr_a = np.asarray(scores_a, dtype=np.float64)
        arr_b = np.asarray(scores_b, dtype=np.float64)
        if arr_a.shape != arr_b.shape:
            raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")

    n = len(arr_a)
    if n == 0:
        raise ValueError("Cannot run paired bootstrap on empty score sets.")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive.")

    diffs = arr_a - arr_b
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    mean_delta = float(np.mean(diffs))

    if np.allclose(diffs, 0.0):
        return BootstrapResult(
            mean_a=mean_a,
            mean_b=mean_b,
            mean_delta=0.0,
            ci_low=0.0,
            ci_high=0.0,
            p_value=1.0,
            n_queries=n,
            n_resamples=n_resamples,
        )

    rng = np.random.default_rng(seed)
    # Process in chunks to keep peak memory small even for large N and 10,000 resamples
    chunk_size = min(n_resamples, 1000)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk_size):
        end = min(n_resamples, start + chunk_size)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = diffs[idx].mean(axis=1)

    ci_low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))

    # Two-sided paired bootstrap p-value with continuity correction
    n_le = int(np.sum(boot_means <= 0.0))
    n_ge = int(np.sum(boot_means >= 0.0))
    p_two_sided = min(1.0, 2.0 * (min(n_le, n_ge) + 1.0) / (n_resamples + 1.0))

    return BootstrapResult(
        mean_a=mean_a,
        mean_b=mean_b,
        mean_delta=mean_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=float(p_two_sided),
        n_queries=n,
        n_resamples=n_resamples,
    )


def holm_bonferroni_correction(
    p_values: Sequence[float],
    alpha: float = 0.05,
) -> tuple[list[float], list[bool]]:
    """Apply step-down Holm-Bonferroni multiple-testing correction.

    Returns:
        adjusted_p_values: Holm-adjusted p-values in the original input order, clamped to [0, 1].
        rejected: Boolean significance decisions at family-wise error rate `alpha`.
    """
    m = len(p_values)
    if m == 0:
        return [], []

    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted_sorted = [0.0] * m
    running_max = 0.0
    for rank, (_, p_val) in enumerate(indexed):
        factor = m - rank
        adj = min(1.0, float(p_val) * factor)
        running_max = max(running_max, adj)
        adjusted_sorted[rank] = running_max

    adjusted = [0.0] * m
    for rank, (orig_idx, _) in enumerate(indexed):
        adjusted[orig_idx] = adjusted_sorted[rank]

    rejected = [adj <= alpha for adj in adjusted]
    return adjusted, rejected


def aggregate_multi_seed_metrics(
    per_lang_seed_metrics: Mapping[str, Sequence[Mapping[str, float]]],
) -> dict[str, dict[str, dict[str, float]]]:
    """Aggregate mean and std across seeds per language and macro-average across languages.

    Input shape: `{lang: [{metric_name: value, ...}, ...]}` (one dict per seed).
    """
    per_lang_summary: dict[str, dict[str, dict[str, float]]] = {}
    all_metric_names: set[str] = set()

    for lang, seed_dicts in per_lang_seed_metrics.items():
        if not seed_dicts:
            continue
        metric_names = sorted({k for d in seed_dicts for k in d.keys()})
        all_metric_names.update(metric_names)
        per_lang_summary[lang] = {}
        for name in metric_names:
            vals = np.array([d[name] for d in seed_dicts if name in d], dtype=np.float64)
            per_lang_summary[lang][name] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
                "n_seeds": int(len(vals)),
            }

    # Macro-average across languages (first average languages per seed if aligned, else mean of lang means)
    macro_summary: dict[str, dict[str, float]] = {}
    langs = sorted(per_lang_summary.keys())
    for name in sorted(all_metric_names):
        lang_means = [
            per_lang_summary[lang][name]["mean"]
            for lang in langs
            if name in per_lang_summary[lang]
        ]
        # Compute seed-level macro std when all languages share the same seed count
        seed_counts = {
            len(per_lang_seed_metrics[lang])
            for lang in langs
            if name in per_lang_summary[lang]
        }
        if len(seed_counts) == 1 and next(iter(seed_counts)) > 1:
            n_seeds = next(iter(seed_counts))
            macro_per_seed = [
                float(np.mean([per_lang_seed_metrics[lang][s][name] for lang in langs if name in per_lang_seed_metrics[lang][s]]))
                for s in range(n_seeds)
            ]
            macro_std = float(np.std(macro_per_seed, ddof=1))
        else:
            macro_std = float(np.std(lang_means, ddof=1) if len(lang_means) > 1 else 0.0)

        macro_summary[name] = {
            "mean": float(np.mean(lang_means)) if lang_means else 0.0,
            "std": macro_std,
            "n_langs": int(len(lang_means)),
        }

    return {"per_language": per_lang_summary, "macro_average": macro_summary}
