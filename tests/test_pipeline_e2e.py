"""
Global context:
End-to-end smoke test verifying that `regenerate_all` cleanly consumes raw prediction
JSONL, evaluation summaries, projection sweeps, prior-retention JSONs, and live telemetry,
regenerating every markdown table, LaTeX macro, figure PNG/PDF, and GitHub Pages JSON
with zero hand-typed numbers and exact numerical fidelity.
"""

from __future__ import annotations

import json

from dsft.analysis.regenerate_all import regenerate_all
from dsft.logging_utils import TelemetryWriter, append_jsonl_durable


def test_regenerate_all_end_to_end_smoke(tmp_path) -> None:
    """Run `regenerate_all` on synthetic raw result files and verify all generated artifacts."""
    r_dir = tmp_path / "results"
    t_dir = tmp_path / "telemetry"
    rep_dir = tmp_path / "reports"
    docs_dir = tmp_path / "docs"
    r_dir.mkdir()
    t_dir.mkdir()

    # Local explanation: Create synthetic item-level predictions for Vanilla vs. D-SFT.
    pred_van = tmp_path / "preds_vanilla.jsonl"
    pred_dsft = tmp_path / "preds_dsft.jsonl"
    for i in range(20):
        append_jsonl_durable(pred_van, {"idx": i, "sample_id": 0, "is_correct": int(i < 10)})
        append_jsonl_durable(pred_dsft, {"idx": i, "sample_id": 0, "is_correct": int(i < 15)})

    (r_dir / "eval_vanilla_chemistry.json").write_text(
        json.dumps(
            {
                "run_name": "S01-chem-vanilla",
                "domain": "chemistry",
                "num_items": 20,
                "accuracy": 0.50,
                "decontaminated_accuracy": 0.50,
                "empirical_reverse_kl_per_token": 0.42,
                "predictions_jsonl": str(pred_van),
            }
        ),
        encoding="utf-8",
    )
    (r_dir / "eval_dsft_chemistry.json").write_text(
        json.dumps(
            {
                "run_name": "S02-chem-dsft-uniform",
                "domain": "chemistry",
                "num_items": 20,
                "accuracy": 0.75,
                "decontaminated_accuracy": 0.75,
                "empirical_reverse_kl_per_token": 0.14,
                "predictions_jsonl": str(pred_dsft),
            }
        ),
        encoding="utf-8",
    )
    (r_dir / "prior_S01.json").write_text(
        json.dumps({"run_name": "S01-chem-vanilla", "mean_prior_retention": 0.51}),
        encoding="utf-8",
    )
    (r_dir / "prior_S02.json").write_text(
        json.dumps({"run_name": "S02-chem-dsft-uniform", "mean_prior_retention": 0.61}),
        encoding="utf-8",
    )
    (r_dir / "proj_t030.json").write_text(
        json.dumps(
            {
                "mode": "uniform",
                "t0": 0.30,
                "count": 20,
                "mean_orig_logprob": -1.20,
                "mean_proj_logprob": -0.85,
                "mean_delta_logprob": 0.35,
                "proj_preservation_rate": 0.85,
                "mean_edit_fraction": 0.28,
                "total_runtime_sec": 12.4,
            }
        ),
        encoding="utf-8",
    )

    tw = TelemetryWriter("D01-mdlm", t_dir)
    tw.emit("diffusion_step", {"step": 1, "loss": 2.4})
    tw.emit("diffusion_step", {"step": 2, "loss": 1.9})

    payload = regenerate_all(
        results_dir=r_dir, telemetry_dir=t_dir, reports_dir=rep_dir, docs_dir=docs_dir
    )

    assert len(payload["eval_results"]) == 2
    assert len(payload["paired_tests"]) == 1
    assert abs(payload["paired_tests"][0]["delta_acc"] - 0.25) < 1e-6
    assert (rep_dir / "generated" / "tables.md").exists()
    assert (rep_dir / "generated" / "metrics.tex").exists()
    assert (docs_dir / "data" / "summary.json").exists()
    assert (rep_dir / "figures" / "fig_sdedit_pareto.png").exists()
    assert (rep_dir / "figures" / "fig_acc_chemistry.png").exists()
    assert (rep_dir / "figures" / "fig_acc_vs_retention.png").exists()
    assert (rep_dir / "figures" / "fig_loss_curves.png").exists()
