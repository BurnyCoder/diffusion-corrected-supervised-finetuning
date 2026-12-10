r"""
Global context:
Publication-grade Matplotlib/Seaborn figure generator reading strictly from raw
`results/` files (no hand-typed numbers, no graph crimes: explicit sample sizes `n`,
95% bootstrap CIs, consistent non-truncated axes where appropriate, colorblind-safe palette).
Generates PNG (for README/web) and vector PDF (for `reports/paper.pdf`).
Ref: Matplotlib (https://matplotlib.org/stable/) & Seaborn (https://seaborn.pydata.org/).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# Local explanation: Configure clean publication typography and colorblind-safe Okabe-Ito palette.
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
PALETTE = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#332288",  # Indigo
]


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    """Save a figure in both high-DPI PNG and vector PDF formats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def plot_sdedit_pareto(
    projection_summaries: list[dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    r"""
    Global context: GLP-style SDEdit Pareto frontier plotting Base-Model Log-Prob Gain
    ($\Delta \bar{\ell}_{\text{base}}$) vs. Exact Answer Preservation Rate ($R_{\text{pres}}$)
    across noise levels $t_0$ and projection operators.
    """
    if not projection_summaries:
        return []
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for row in projection_summaries:
        by_mode.setdefault(str(row.get("mode", "unknown")), []).append(row)

    for idx, (mode, rows) in enumerate(sorted(by_mode.items())):
        rows_sorted = sorted(rows, key=lambda r: float(r.get("t0", 0.0)))
        xs = [float(r.get("mean_delta_logprob", 0.0)) for r in rows_sorted]
        ys = [float(r.get("proj_preservation_rate", 0.0)) * 100.0 for r in rows_sorted]
        color = PALETTE[idx % len(PALETTE)]
        ax.plot(xs, ys, marker="o", linewidth=2.2, markersize=7, color=color, label=mode)
        for r, x, y in zip(rows_sorted, xs, ys):
            t0_val = r.get("t0")
            if t0_val is not None:
                ax.annotate(
                    f"t0={t0_val:.2f}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=8,
                    color=color,
                )

    ax.axvline(0.0, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_xlabel(r"Mean Base Log-Prob Gain $\Delta \bar{\ell}_{\mathrm{base}}$ (nats / token)")
    ax.set_ylabel("Training Answer Preservation Rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Discrete SDEdit On-Manifold Projection Pareto Frontier")
    ax.legend(frameon=True, loc="lower left")
    return _save_dual(fig, out_dir, "fig_sdedit_pareto")


def plot_accuracy_bar_with_ci(
    eval_rows: list[dict[str, Any]],
    domain: str,
    out_dir: Path,
    stem: str,
) -> list[Path]:
    """Plot benchmark test accuracy with exact 95% bootstrap error bars (y-axis anchored at 0)."""
    rows = [r for r in eval_rows if r.get("domain") == domain and r.get("accuracy") is not None]
    if not rows:
        return []
    rows = sorted(rows, key=lambda r: float(r["accuracy"]))

    labels = [str(r["run_name"]) for r in rows]
    means = [float(r["accuracy"]) * 100.0 for r in rows]
    err_low = [
        max(0.0, (float(r["accuracy"]) - float(r.get("ci_low", r["accuracy"]))) * 100.0)
        for r in rows
    ]
    err_high = [
        max(0.0, (float(r.get("ci_high", r["accuracy"])) - float(r["accuracy"])) * 100.0)
        for r in rows
    ]

    fig, ax = plt.subplots(figsize=(8.0, max(3.6, 0.52 * len(rows) + 1.2)))
    y_pos = np.arange(len(labels))
    colors = [
        "#009E73" if "dsft" in lbl.lower() else ("#D55E00" if "ctrl" in lbl.lower() else "#0072B2")
        for lbl in labels
    ]
    ax.barh(y_pos, means, xerr=[err_low, err_high], color=colors, capsize=4, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Exact-Match Test Accuracy (%) with 95% Bootstrap CI")
    n_items = rows[0].get("num_items", "?")
    ax.set_title(f"{domain.upper()} Test Accuracy Comparison (n={n_items})")
    for i, m in enumerate(means):
        ax.text(min(97.0, m + err_high[i] + 1.2), i, f"{m:.1f}%", va="center", fontsize=8.5)
    return _save_dual(fig, out_dir, stem)


def plot_accuracy_vs_retention(
    joined_rows: list[dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    """
    Global context: Reproduces Fig. 1 of *Finetuning with Sampling* (arXiv:2610.02140):
    2D trade-off scatter of New-Task Accuracy (Chemistry) vs. Prior-Capability Retention.
    """
    valid = [
        r
        for r in joined_rows
        if r.get("accuracy") is not None and r.get("mean_prior_retention") is not None
    ]
    if not valid:
        return []
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    for idx, row in enumerate(valid):
        x = float(row["mean_prior_retention"]) * 100.0
        y = float(row["accuracy"]) * 100.0
        color = PALETTE[idx % len(PALETTE)]
        ax.scatter(x, y, s=95, color=color, zorder=3)
        ax.annotate(
            str(row["run_name"]),
            (x, y),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
            color=color,
        )
    ax.set_xlabel("Prior Capability Retention Mean Accuracy (%)")
    ax.set_ylabel("New-Task Accuracy — Chemistry L-3 (%)")
    ax.set_title("New-Task Learning vs. Prior-Capability Retention")
    return _save_dual(fig, out_dir, "fig_acc_vs_retention")


def plot_loss_curves(
    telemetry_by_run: dict[str, list[dict[str, Any]]],
    out_dir: Path,
) -> list[Path]:
    """Plot diffusion NELBO and SFT loss curves from live JSONL telemetry files."""
    if not telemetry_by_run:
        return []
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    plotted = 0
    for idx, (run, rows) in enumerate(sorted(telemetry_by_run.items())):
        pts = [(r.get("step", i), r["loss"]) for i, r in enumerate(rows) if "loss" in r]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, label=run, linewidth=1.8, color=PALETTE[idx % len(PALETTE)])
        plotted += 1
    if plotted == 0:
        plt.close(fig)
        return []
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Training Loss")
    ax.set_title("Diffusion & SFT Training Loss Curves")
    ax.legend(frameon=True, fontsize=8)
    return _save_dual(fig, out_dir, "fig_loss_curves")
