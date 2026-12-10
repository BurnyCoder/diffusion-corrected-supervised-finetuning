r"""
Global context:
Prior-capability retention evaluator wrapping `EleutherAI/lm-evaluation-harness`
(`lm_eval.simple_evaluate`, https://github.com/EleutherAI/lm-evaluation-harness)
exactly as referenced in `external/finetuning-with-sampling/README.md:111-113`.
Measures general prior knowledge retention (`mmlu`, `gpqa_diamond_zeroshot`, `gsm8k`)
after domain-specific SFT to plot the 2D New-Task Accuracy vs. Prior-Capability
Retention Pareto frontier (reproducing Fig. 1 of arXiv:2610.02140).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch


def _extract_primary_metric(task_metrics: dict[str, Any]) -> tuple[str, float] | None:
    """Select the canonical accuracy metric key from an `lm_eval` task result dict."""
    # Local explanation: Prefer exact-match / normalized accuracy keys in standard `lm-eval` order.
    priority = (
        "acc,none",
        "acc_norm,none",
        "exact_match,strict-match",
        "exact_match,flexible-extract",
    )
    for key in priority:
        if key in task_metrics and isinstance(task_metrics[key], (int, float)):
            return key, float(task_metrics[key])
    for key, val in task_metrics.items():
        if ("acc" in key or "exact_match" in key) and "stderr" not in key and isinstance(val, (int, float)):
            return key, float(val)
    return None


def evaluate_prior_retention(
    model_path: str,
    run_name: str,
    output_json: Path,
    logger: logging.Logger,
    tasks: tuple[str, ...] = ("mmlu", "arc_challenge"),
    limit: int | None = None,
    batch_size: str | int = 16,
    mmlu_per_subject_limit: int | None = 20,
) -> dict[str, Any]:
    """
    Global context: Run `lm_eval.simple_evaluate` on open prior-capability benchmarks
    (`mmlu` stratified across all 57 subjects + full `arc_challenge`, noting GPQA is gated)
    and persist normalized scores + standard errors to `output_json` (skipping cleanly if cached).
    """
    if output_json.exists():
        logger.info("Loaded cached prior-retention results from %s", output_json)
        return json.loads(output_json.read_text(encoding="utf-8"))

    # Local explanation: Import `lm_eval` lazily so lightweight unit tests stay fast.
    import lm_eval

    parsed_tasks: dict[str, dict[str, Any]] = {}
    scores_for_mean: list[float] = []

    # Local explanation: Evaluate each benchmark with its appropriate limit (e.g., 20/subject for 57-subject MMLU = 1,140 items, full 1,172 for ARC-Challenge).
    for task_name in tasks:
        eff_limit = (
            limit
            if limit is not None
            else (mmlu_per_subject_limit if task_name == "mmlu" else None)
        )
        logger.info(
            "Running lm_eval prior-capability retention | run=%s | model=%s | task=%s | limit=%s",
            run_name,
            model_path,
            task_name,
            eff_limit,
        )
        raw = lm_eval.simple_evaluate(
            model="hf",
            model_args=f"pretrained={model_path},dtype=bfloat16,attn_implementation=sdpa",
            tasks=[task_name],
            batch_size=batch_size,
            device="cuda:0" if torch.cuda.is_available() else "cpu",
            limit=eff_limit,
            log_samples=False,
        )
        metrics = raw.get("results", {}).get(task_name, {})
        found = _extract_primary_metric(metrics)
        if found is not None:
            metric_key, val = found
            stderr_key = metric_key.replace(",", "_stderr,")
            stderr = metrics.get(stderr_key)
            parsed_tasks[task_name] = {
                "metric": metric_key,
                "score": round(val, 6),
                "stderr": round(float(stderr), 6) if isinstance(stderr, (int, float)) else None,
                "limit": eff_limit,
            }
            scores_for_mean.append(val)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "run_name": run_name,
        "model_path": model_path,
        "limit": limit,
        "tasks": parsed_tasks,
        "mean_prior_retention": round(sum(scores_for_mean) / max(1, len(scores_for_mean)), 6),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
