r"""
Global context:
SINGLE-COMMAND REPRODUCIBLE REGENERATION ENTRYPOINT (`uv run python -m dsft.analysis.regenerate_all`).
Reads ONLY raw immutable files from `results/` and `logs/telemetry/`, computes exact
bootstrap 95% CIs and paired McNemar p-values via `dsft.analysis.stats`, and regenerates:
1. `reports/generated/summary_metrics.json` — canonical computed metrics JSON.
2. `reports/generated/tables.md` — Markdown evaluation tables (zero hand-typed numbers).
3. `reports/generated/metrics.tex` — LaTeX macros imported by `reports/paper.tex`.
4. `reports/figures/*.{png,pdf}` — publication figures.
5. `docs/data/summary.json` — static JSON payload powering the interactive GitHub Pages UI.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from dsft.analysis.figures import (
    plot_accuracy_bar_with_ci,
    plot_accuracy_vs_retention,
    plot_architecture_diagram,
    plot_diffusion_convergence,
    plot_loss_curves,
    plot_neurips_poster,
    plot_sdedit_pareto,
    plot_sdedit_process_gif,
    plot_twitter_summary_card,
)
from dsft.analysis.stats import bootstrap_mean_ci, paired_mcnemar_and_bootstrap
from dsft.config import get_config
from dsft.logging_utils import load_jsonl


def _latex_macro_name(text: str) -> str:
    """Convert a run/metric identifier into a valid alphabetic LaTeX macro suffix."""
    return re.sub(r"[^A-Za-z]", "", text.title())


def _load_item_correctness(pred_jsonl: Path) -> dict[int, int]:
    """Read `{idx: is_correct}` for `sample_id == 0` from a predictions JSONL file."""
    rows = load_jsonl(pred_jsonl)
    return {
        int(r["idx"]): int(r["is_correct"])
        for r in rows
        if int(r.get("sample_id", 0)) == 0
    }


def regenerate_all(
    results_dir: Path | None = None,
    telemetry_dir: Path | None = None,
    reports_dir: Path | None = None,
    docs_dir: Path | None = None,
) -> dict[str, Any]:
    """Regenerate every table, figure, LaTeX macro, and GitHub Pages JSON from raw results."""
    cfg = get_config()
    r_dir = results_dir or cfg.paths.results_dir
    t_dir = telemetry_dir or cfg.paths.telemetry_dir
    rep_dir = reports_dir or cfg.paths.reports_dir
    d_dir = docs_dir or (cfg.paths.repo_root / "docs")

    gen_dir = rep_dir / "generated"
    fig_dir = rep_dir / "figures"
    docs_data_dir = d_dir / "data"
    for p in (gen_dir, fig_dir, docs_data_dir):
        p.mkdir(parents=True, exist_ok=True)

    eval_rows: list[dict[str, Any]] = []
    projection_rows: list[dict[str, Any]] = []
    prior_by_run: dict[str, dict[str, Any]] = {}
    diffusion_rows: list[dict[str, Any]] = []

    # Local explanation: Scan all raw JSON artifacts under `results/` without hand-coded lists.
    if r_dir.exists():
        for fp in sorted(r_dir.rglob("*.json")):
            try:
                obj = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            if "accuracy" in obj and "run_name" in obj:
                row = dict(obj)
                # Local explanation: Compute exact 95% bootstrap CI directly from raw predictions JSONL.
                pred_path = Path(str(obj.get("predictions_jsonl", "")))
                if pred_path.exists():
                    item_map = _load_item_correctness(pred_path)
                    if item_map:
                        ci = bootstrap_mean_ci(list(item_map.values()), n_resamples=2000, seed=42)
                        row["ci_low"] = round(ci.ci_low, 6)
                        row["ci_high"] = round(ci.ci_high, 6)
                eval_rows.append(row)
            elif "mean_delta_logprob" in obj and "mode" in obj:
                projection_rows.append(obj)
            elif "mean_prior_retention" in obj and "run_name" in obj:
                prior_by_run[str(obj["run_name"])] = obj
            elif "eval_metrics" in obj and "objective" in obj:
                diffusion_rows.append(obj)

    # Local explanation: Join prior-capability retention onto matching evaluation rows.
    for row in eval_rows:
        prior = prior_by_run.get(str(row["run_name"]))
        if prior is not None:
            row["mean_prior_retention"] = prior["mean_prior_retention"]
            row["prior_tasks"] = prior.get("tasks", {})

    # Local explanation: Compute paired McNemar tests vs. `vanilla` baseline per domain when present.
    paired_tests: list[dict[str, Any]] = []
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for row in eval_rows:
        by_domain.setdefault(str(row.get("domain", "unknown")), []).append(row)

    for domain, rows in by_domain.items():
        vanilla_rows = [r for r in rows if "vanilla" in str(r["run_name"]).lower()]
        if not vanilla_rows:
            continue
        ref_row = vanilla_rows[0]
        ref_pred = Path(str(ref_row.get("predictions_jsonl", "")))
        if not ref_pred.exists():
            continue
        ref_map = _load_item_correctness(ref_pred)
        for cand in rows:
            if cand["run_name"] == ref_row["run_name"]:
                continue
            cand_pred = Path(str(cand.get("predictions_jsonl", "")))
            if not cand_pred.exists():
                continue
            cand_map = _load_item_correctness(cand_pred)
            shared = sorted(set(ref_map) & set(cand_map))
            if len(shared) < 5:
                continue
            comp = paired_mcnemar_and_bootstrap(
                [cand_map[i] for i in shared],
                [ref_map[i] for i in shared],
                n_resamples=2000,
                seed=42,
            )
            paired_tests.append(
                {
                    "domain": domain,
                    "candidate": cand["run_name"],
                    "baseline": ref_row["run_name"],
                    "n_items": comp.n_items,
                    "delta_acc": round(comp.delta_mean, 6),
                    "ci_low": round(comp.ci_low, 6),
                    "ci_high": round(comp.ci_high, 6),
                    "mcnemar_p": round(comp.mcnemar_p, 6),
                }
            )

    # Local explanation: Load telemetry histories for loss curves & dashboard export.
    telemetry_by_run: dict[str, list[dict[str, Any]]] = {}
    if t_dir.exists():
        for fp in sorted(t_dir.glob("*.jsonl")):
            telemetry_by_run[fp.stem] = load_jsonl(fp)

    # Local explanation: Generate publication figures, architecture, poster, X card & animated GIF.
    generated_figs: list[str] = []
    generated_figs.extend(str(p) for p in plot_architecture_diagram(fig_dir))
    generated_figs.extend(str(p) for p in plot_sdedit_process_gif(fig_dir))
    generated_figs.extend(str(p) for p in plot_diffusion_convergence(telemetry_by_run, fig_dir))
    generated_figs.extend(str(p) for p in plot_sdedit_pareto(projection_rows, fig_dir))
    for domain in sorted(by_domain):
        generated_figs.extend(
            str(p) for p in plot_accuracy_bar_with_ci(eval_rows, domain, fig_dir, f"fig_acc_{domain}")
        )
    generated_figs.extend(str(p) for p in plot_accuracy_vs_retention(eval_rows, fig_dir))
    generated_figs.extend(str(p) for p in plot_loss_curves(telemetry_by_run, fig_dir))
    generated_figs.extend(
        str(p)
        for p in plot_twitter_summary_card(
            eval_rows, diffusion_rows, projection_rows, telemetry_by_run, fig_dir
        )
    )
    generated_figs.extend(
        str(p)
        for p in plot_neurips_poster(
            eval_rows, diffusion_rows, projection_rows, telemetry_by_run, fig_dir
        )
    )

    # Local explanation: Emit Markdown evaluation table for direct inclusion in README & reports.
    md_lines = [
        "# Auto-Generated Evaluation & Projection Tables",
        "",
        "*Generated strictly from raw files in `results/` via `uv run python -m dsft.analysis.regenerate_all`.*",
        "",
        "## Benchmark Evaluation Results",
        "",
        "| Run | Domain | n | Accuracy (%) | 95% CI (%) | Decontam Acc (%) | Prior Retention (%) | KL / tok |",
        "| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for r in sorted(eval_rows, key=lambda x: (str(x.get("domain")), str(x.get("run_name")))):
        acc = f"{float(r['accuracy']) * 100:.2f}"
        ci_str = (
            f"[{float(r['ci_low']) * 100:.2f}, {float(r['ci_high']) * 100:.2f}]"
            if "ci_low" in r
            else "—"
        )
        decontam = (
            f"{float(r['decontaminated_accuracy']) * 100:.2f}"
            if r.get("decontaminated_accuracy") is not None
            else "—"
        )
        prior = (
            f"{float(r['mean_prior_retention']) * 100:.2f}"
            if r.get("mean_prior_retention") is not None
            else "—"
        )
        kl = (
            f"{float(r['empirical_reverse_kl_per_token']):.4f}"
            if r.get("empirical_reverse_kl_per_token") is not None
            else "—"
        )
        md_lines.append(
            f"| `{r['run_name']}` | {r.get('domain', '-')} | {r.get('num_items', '-')} | "
            f"{acc} | {ci_str} | {decontam} | {prior} | {kl} |"
        )

    if diffusion_rows:
        md_lines.extend(
            [
                "",
                "## Diffusion Meta-Model Training Runs",
                "",
                "| Run | Init | Objective | Train Traces | Train Resp. Tokens | Val Traces | Final Eval Loss | Runtime (s) | Peak VRAM (GB) |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for d in sorted(diffusion_rows, key=lambda x: str(x.get("run_name", ""))):
            ds = d.get("data_stats", {})
            tm = d.get("train_metrics", {})
            em = d.get("eval_metrics", {})
            md_lines.append(
                f"| `{d.get('run_name')}` | `{d.get('init_model_name')}` | `{d.get('objective')}` | "
                f"{ds.get('train_examples', '-')} | {ds.get('train_response_tokens', '-')} | "
                f"{ds.get('val_examples', '-')} | {float(em.get('eval_loss', 0.0)):.4f} | "
                f"{float(tm.get('train_runtime', 0.0)):.1f} | {float(d.get('peak_vram_gb', 0.0)):.2f} |"
            )

    if projection_rows:
        md_lines.extend(
            [
                "",
                "## Offline Data Transformation Diagnostics",
                "",
                "| Mode | t0 | n | Orig Log-Prob | Proj Log-Prob | Delta Log-Prob | Answer Pres. (%) | Edit (%) | Runtime (s) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for p in sorted(projection_rows, key=lambda x: (str(x.get("mode")), float(x.get("t0", 0.0)))):
            md_lines.append(
                f"| `{p.get('mode')}` | {p.get('t0', '—')} | {p.get('count', '-')} | "
                f"{float(p.get('mean_orig_logprob', 0.0)):.4f} | {float(p.get('mean_proj_logprob', 0.0)):.4f} | "
                f"{float(p.get('mean_delta_logprob', 0.0)):+.4f} | "
                f"{float(p.get('proj_preservation_rate', 0.0)) * 100:.2f} | "
                f"{float(p.get('mean_edit_fraction', 0.0)) * 100:.1f} | "
                f"{float(p.get('total_runtime_sec', 0.0)):.1f} |"
            )

    (gen_dir / "tables.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Local explanation: Emit LaTeX macros so `reports/paper.tex` never hand-types a single number.
    tex_lines = ["% Auto-generated by dsft.analysis.regenerate_all — DO NOT EDIT BY HAND"]
    for r in eval_rows:
        key = _latex_macro_name(f"{r['run_name']}_{r.get('domain', '')}")
        tex_lines.append(f"\\newcommand{{\\Acc{key}}}{{{float(r['accuracy']) * 100:.2f}}}")
    (gen_dir / "metrics.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    payload = {
        "eval_results": eval_rows,
        "projection_diagnostics": projection_rows,
        "diffusion_models": diffusion_rows,
        "paired_tests": paired_tests,
        "figures": generated_figs,
    }
    (gen_dir / "summary_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (docs_data_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    summary = regenerate_all()
    print(
        f"Regenerated metrics: {len(summary['eval_results'])} evals, "
        f"{len(summary['projection_diagnostics'])} projections, "
        f"{len(summary['figures'])} figure files."
    )
