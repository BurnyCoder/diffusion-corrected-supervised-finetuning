r"""
Global context:
Rigorous statistical analysis module built directly on `scipy.stats` and
`statsmodels.stats.contingency_tables` (zero hand-rolled p-values!), implementing
every confirmatory test pre-registered in `reports/preregistration.md` + Addendum 1.1:
1. Stratified/percentile bootstrap 95% CIs (`scipy.stats.bootstrap`, B=10,000).
2. Per-seed exact two-sided McNemar's test (`statsmodels...mcnemar(exact=True)`).
3. Multi-seed cluster-paired item-level bootstrap (avoids pseudoreplication!).
4. Holm-Bonferroni step-down family-wise error correction across variants.
5. Spearman rank correlation for the GLP-style diffusion scaling law (H5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar


@dataclass(frozen=True)
class BootstrapCI:
    """Mean estimate with 95% bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float
    n: int


@dataclass(frozen=True)
class PairedComparison:
    """Paired binary-item comparison with exact McNemar p-value and paired bootstrap CI."""

    delta_mean: float
    ci_low: float
    ci_high: float
    mcnemar_p: float
    n_items: int
    both_correct: int
    a_only_correct: int
    b_only_correct: int
    both_wrong: int


def bootstrap_mean_ci(
    values: Sequence[float | int],
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> BootstrapCI:
    """Compute mean and percentile bootstrap CI via `scipy.stats.bootstrap`."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return BootstrapCI(0.0, 0.0, 0.0, 0)
    if arr.size == 1 or np.allclose(arr, arr[0]):
        val = float(arr[0])
        return BootstrapCI(val, val, val, int(arr.size))

    # Local explanation: Percentile bootstrap avoids degenerate BCa failures on binary vectors.
    res = stats.bootstrap(
        (arr,),
        np.mean,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        method="percentile",
        random_state=np.random.default_rng(seed),
    )
    return BootstrapCI(
        mean=float(np.mean(arr)),
        ci_low=float(res.confidence_interval.low),
        ci_high=float(res.confidence_interval.high),
        n=int(arr.size),
    )


def paired_mcnemar_and_bootstrap(
    correct_a: Sequence[int],
    correct_b: Sequence[int],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> PairedComparison:
    """
    Global context: Exact two-sided McNemar test + paired bootstrap CI comparing model A
    against baseline B on the exact same `n` test items (for a single matched seed).
    """
    a = np.asarray(correct_a, dtype=np.int64)
    b = np.asarray(correct_b, dtype=np.int64)
    assert a.shape == b.shape and a.ndim == 1

    both_1 = int(np.sum((a == 1) & (b == 1)))
    a_only = int(np.sum((a == 1) & (b == 0)))
    b_only = int(np.sum((a == 0) & (b == 1)))
    both_0 = int(np.sum((a == 0) & (b == 0)))

    table = np.array([[both_1, a_only], [b_only, both_0]], dtype=np.int64)
    mc_res = mcnemar(table, exact=True)
    ci = bootstrap_mean_ci((a - b).astype(np.float64), n_resamples=n_resamples, seed=seed)
    return PairedComparison(
        delta_mean=ci.mean,
        ci_low=ci.ci_low,
        ci_high=ci.ci_high,
        mcnemar_p=float(mc_res.pvalue),
        n_items=int(a.size),
        both_correct=both_1,
        a_only_correct=a_only,
        b_only_correct=b_only,
        both_wrong=both_0,
    )


def cluster_paired_multiseed_bootstrap(
    seeds_correct_a: list[Sequence[int]],
    seeds_correct_b: list[Sequence[int]],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> BootstrapCI:
    """
    Global context: Multi-seed cluster-paired item-level bootstrap (Preregistration Addendum 1.1).
    Averages per-item correctness across seeds FIRST (`bar_a_i - bar_b_i`), then bootstraps
    over the `n` independent items so effective sample size stays strictly `n` (zero pseudoreplication).
    """
    mat_a = np.asarray(seeds_correct_a, dtype=np.float64)  # [S, N]
    mat_b = np.asarray(seeds_correct_b, dtype=np.float64)  # [S, N]
    assert mat_a.shape == mat_b.shape and mat_a.ndim == 2
    per_item_delta = mat_a.mean(axis=0) - mat_b.mean(axis=0)
    return bootstrap_mean_ci(per_item_delta, n_resamples=n_resamples, seed=seed)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """
    Global context: Step-down Holm-Bonferroni family-wise error correction across
    multiple D-SFT variants compared against `Vanilla-SFT` (`preregistration.md` Sec 4).
    """
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda idx: p_values[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, p_values[orig_idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def spearman_scaling_correlation(
    neg_nelbo: Sequence[float], downstream_metric: Sequence[float]
) -> tuple[float, float]:
    """Compute Spearman rank correlation `(rho, pvalue)` for Hypothesis H5 scaling tests."""
    res = stats.spearmanr(neg_nelbo, downstream_metric)
    return float(res.statistic), float(res.pvalue)
