r"""
Global context:
Resumable benchmark evaluation engine reproducing `external/finetuning-with-sampling`
`eval_sci.py`, `eval_math.py`, and `eval_ood_math.py` (`temperature=0.6`,
`max_new_tokens=1856`, exact upstream graders), plus:
- Unbiased Pass@$k$ estimation ($1 - \binom{n-c}{k}/\binom{n}{k}$, Chen et al. 2021)
  reproducing Fig. 4 of arXiv:2610.02140.
- Empirical post-SFT KL drift $\widehat{\mathrm{KL}}(p_\theta \| p_{\text{base}})$
  evaluated on generated test responses (Shenfeld et al., 2025, arXiv:2509.04259).
- Transparent reporting of BOTH full Chemistry test (`n=600`) AND strictly
  decontaminated Chemistry test (`n=593`, excluding the 7 upstream duplicate
  train/test molecules detected by `test_contamination.py`).
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from dsft.data.contamination import ContaminationChecker
from dsft.data.datasets import BenchmarkExample
from dsft.data.rollouts import format_chat_prompt, load_causal_lm, score_sequence_logprobs
from dsft.eval.graders import grade_example_response
from dsft.logging_utils import LLMTraceLogger, TelemetryWriter, append_jsonl_durable, load_jsonl


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """
    Global context: Unbiased Pass@$k$ estimator from Codex (Chen et al., 2021) and
    *Finetuning with Sampling* (arXiv:2610.02140 Fig. 4): $1 - \binom{n-c}{k}/\binom{n}{k}$.
    """
    # Local explanation: If fewer than `k` failures remain, at least one success is guaranteed.
    if n < k or k <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


@dataclass(frozen=True)
class EvalConfig:
    """Sampling and evaluation hyperparameters matching `eval_sci.py` / `eval_math.py`."""

    run_name: str
    model_path: str
    base_model_for_kl: str | None = None
    batch_size: int = 8
    max_new_tokens: int = 1856
    temperature: float = 0.6
    num_samples_per_item: int = 1  # > 1 enables Pass@k evaluation
    seed: int = 42


def evaluate_benchmark(
    examples: list[BenchmarkExample],
    cfg: EvalConfig,
    predictions_jsonl: Path,
    summary_json: Path,
    logger: logging.Logger,
    train_examples_for_decontam: list[BenchmarkExample] | None = None,
    trace_logger: LLMTraceLogger | None = None,
    telemetry: TelemetryWriter | None = None,
) -> dict[str, Any]:
    r"""
    Global context: Resumable batched evaluation persisting every generated prediction and
    exact grade immediately to `predictions_jsonl`, then computing accuracy, Pass@k,
    subtask breakdowns, decontaminated accuracy, and empirical $\widehat{\mathrm{KL}}(p_\theta \| p_{\text{base}})$.
    """
    existing = load_jsonl(predictions_jsonl)
    done_keys = {(int(r["idx"]), int(r.get("sample_id", 0))) for r in existing}
    tasks: list[tuple[BenchmarkExample, int]] = [
        (ex, s_id)
        for ex in examples
        for s_id in range(cfg.num_samples_per_item)
        if (ex.idx, s_id) not in done_keys
    ]
    logger.info(
        "Evaluating %s | model=%s | existing=%d | pending=%d",
        cfg.run_name,
        cfg.model_path,
        len(done_keys),
        len(tasks),
    )

    if tasks:
        torch.manual_seed(cfg.seed)
        model, tokenizer = load_causal_lm(cfg.model_path)
        t_start = time.perf_counter()
        running_correct = sum(int(r["is_correct"]) for r in existing)
        running_total = len(existing)

        try:
            for start in tqdm(
                range(0, len(tasks), cfg.batch_size), desc=f"Eval ({cfg.run_name})"
            ):
                batch = tasks[start : start + cfg.batch_size]
                prompts_fmt = [format_chat_prompt(ex.prompt, tokenizer) for ex, _ in batch]
                enc = tokenizer(
                    prompts_fmt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1536,
                ).to(model.device)
                width = enc["input_ids"].shape[1]

                t0 = time.perf_counter()
                with torch.no_grad():
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=cfg.max_new_tokens,
                        do_sample=cfg.temperature > 0.0,
                        temperature=cfg.temperature if cfg.temperature > 0.0 else None,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                dt = (time.perf_counter() - t0) / len(batch)

                decoded_batch: list[str] = []
                for i in range(len(batch)):
                    toks = gen_ids[i, width:]
                    if tokenizer.eos_token_id is not None:
                        hits = (toks == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                        if len(hits) > 0:
                            toks = toks[: int(hits[0].item())]
                    decoded_batch.append(tokenizer.decode(toks, skip_special_tokens=True))

                # Local explanation: Free generation KV/token buffers before scoring log-probs on 8 GB VRAM.
                del enc, gen_ids
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Local explanation: Score each generated response under evaluated policy `p_theta`.
                policy_scores = score_sequence_logprobs(
                    model,
                    tokenizer,
                    [ex.prompt for ex, _ in batch],
                    decoded_batch,
                    batch_size=min(cfg.batch_size, 2),
                    max_length=2048,
                )

                for (ex, s_id), resp_text, (pol_lp, _, tok_ids) in zip(
                    batch, decoded_batch, policy_scores
                ):
                    grade = grade_example_response(
                        ex.domain, ex.task_type, resp_text, ex.ground_truth
                    )
                    running_correct += grade.is_correct
                    running_total += 1

                    rec = {
                        "idx": ex.idx,
                        "sample_id": s_id,
                        "domain": ex.domain,
                        "task_type": ex.task_type,
                        "prompt": ex.prompt,
                        "response": resp_text,
                        "ground_truth": grade.ground_truth,
                        "extracted_answer": grade.extracted_answer,
                        "is_correct": int(grade.is_correct),
                        "policy_avg_logprob": float(pol_lp),
                        "response_tokens": len(tok_ids),
                        "runtime_sec": round(float(dt), 4),
                    }
                    append_jsonl_durable(predictions_jsonl, rec)
                    if trace_logger is not None:
                        trace_logger.log_io(
                            phase=f"eval_{cfg.run_name}",
                            example_id=f"{ex.domain}:{ex.idx}:s{s_id}",
                            model_id=cfg.model_path,
                            prompt=ex.prompt,
                            output=resp_text,
                            meta={
                                "is_correct": rec["is_correct"],
                                "extracted_answer": rec["extracted_answer"],
                                "ground_truth": rec["ground_truth"],
                            },
                        )

                if telemetry is not None:
                    telemetry.emit(
                        "eval_progress",
                        {
                            "done": running_total,
                            "total": len(examples) * cfg.num_samples_per_item,
                            "running_accuracy": round(running_correct / max(1, running_total), 4),
                            "elapsed_sec": round(time.perf_counter() - t_start, 1),
                        },
                    )
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    all_rows = load_jsonl(predictions_jsonl)

    # Local explanation: Compute empirical reverse KL drift `E_{y~p_theta}[log p_theta - log p_base]` on sample_id==0.
    sample0 = [r for r in all_rows if int(r.get("sample_id", 0)) == 0]
    kl_mean = None
    base_lp_mean = None
    if cfg.base_model_for_kl and sample0:
        if cfg.base_model_for_kl == cfg.model_path:
            # Local explanation: Evaluating the frozen base model against itself gives exact KL = 0.0.
            plps = [float(r["policy_avg_logprob"]) for r in sample0 if math.isfinite(float(r.get("policy_avg_logprob", float("nan"))))]
            kl_mean = 0.0
            base_lp_mean = float(sum(plps) / len(plps)) if plps else None
        else:
            base_model, base_tok = load_causal_lm(cfg.base_model_for_kl)
            try:
                base_scores = score_sequence_logprobs(
                    base_model,
                    base_tok,
                    [r["prompt"] for r in sample0],
                    [r["response"] for r in sample0],
                    batch_size=2,
                    max_length=2048,
                )
                diffs = []
                blps = []
                for r, (blp, _, _) in zip(sample0, base_scores):
                    plp = float(r.get("policy_avg_logprob", float("nan")))
                    if math.isfinite(plp) and math.isfinite(blp):
                        diffs.append(plp - blp)
                        blps.append(blp)
                if diffs:
                    kl_mean = float(sum(diffs) / len(diffs))
                    base_lp_mean = float(sum(blps) / len(blps))
            finally:
                del base_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # Local explanation: Aggregate overall accuracy, per-task-type accuracy, and Pass@k curves.
    by_item: dict[int, list[int]] = {}
    by_type: dict[str, list[int]] = {}
    for r in all_rows:
        idx = int(r["idx"])
        corr = int(r["is_correct"])
        by_item.setdefault(idx, []).append(corr)
        if int(r.get("sample_id", 0)) == 0:
            by_type.setdefault(str(r["task_type"]), []).append(corr)

    pass_at_k: dict[str, float] = {}
    max_n = max((len(v) for v in by_item.values()), default=0)
    for k in (1, 2, 4, 8, 16, 32):
        if k <= max_n:
            scores_k = [unbiased_pass_at_k(len(v), sum(v), k) for v in by_item.values() if len(v) >= k]
            pass_at_k[f"pass@{k}"] = float(sum(scores_k) / max(1, len(scores_k)))

    acc_sample0 = sum(int(r["is_correct"]) for r in sample0) / max(1, len(sample0))

    # Local explanation: Compute strictly decontaminated sub-accuracy excluding any exact train/test duplicates.
    decontam_acc = None
    decontam_n = None
    if train_examples_for_decontam is not None and sample0:
        checker = ContaminationChecker(
            [ex.raw_question for ex in train_examples_for_decontam], ngram_size=10_000
        )
        ex_by_idx = {ex.idx: ex for ex in examples}
        clean_hits = []
        for r in sample0:
            ex = ex_by_idx.get(int(r["idx"]))
            if ex is not None and checker.check_texts([ex.raw_question]).exact_hits == 0:
                clean_hits.append(int(r["is_correct"]))
        decontam_n = len(clean_hits)
        decontam_acc = sum(clean_hits) / max(1, decontam_n)

    summary = {
        "run_name": cfg.run_name,
        "model_path": cfg.model_path,
        "domain": examples[0].domain if examples else "unknown",
        "num_items": len(sample0),
        "num_samples_per_item": cfg.num_samples_per_item,
        "accuracy": round(float(acc_sample0), 6),
        "decontaminated_num_items": decontam_n,
        "decontaminated_accuracy": round(float(decontam_acc), 6) if decontam_acc is not None else None,
        "accuracy_by_task_type": {
            t: {"n": len(vals), "accuracy": round(sum(vals) / max(1, len(vals)), 6)}
            for t, vals in sorted(by_type.items())
        },
        "pass_at_k": {k: round(v, 6) for k, v in pass_at_k.items()},
        "empirical_reverse_kl_per_token": round(kl_mean, 6) if kl_mean is not None else None,
        "mean_base_logprob_of_gen": round(base_lp_mean, 6) if base_lp_mean is not None else None,
        "mean_response_tokens": round(
            sum(int(r.get("response_tokens", 0)) for r in sample0) / max(1, len(sample0)), 2
        ),
        "predictions_jsonl": str(predictions_jsonl),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if telemetry is not None:
        telemetry.emit(
            "eval_summary",
            {
                "run_name": cfg.run_name,
                "accuracy": summary["accuracy"],
                "kl": summary["empirical_reverse_kl_per_token"],
            },
        )
    return summary
