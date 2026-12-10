r"""
Global context:
0th-order Prompt Rewrite baseline (`k=0`) from *Finetuning with Sampling*
(arXiv:2610.02140): conditions the frozen base model `p_base` once on `SEQ_PROMPT_SCI`
or `SEQ_PROMPT_MATH` (imported verbatim from `external/finetuning-with-sampling/constants.py`)
with an empty partial response (`RESPONSE=""`), then scores the rewritten response under
unconditioned `p_base(y | x)` and checks exact ground-truth answer preservation.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from dsft.config import REPO_ROOT
from dsft.data.datasets import BenchmarkExample
from dsft.data.rollouts import format_chat_prompt, load_causal_lm, score_sequence_logprobs
from dsft.eval.graders import grade_example_response
from dsft.logging_utils import LLMTraceLogger, TelemetryWriter, append_jsonl_durable, load_jsonl

_FWS_REPO = REPO_ROOT / "external" / "finetuning-with-sampling"
if str(_FWS_REPO) not in sys.path:
    sys.path.insert(0, str(_FWS_REPO))

import constants as _fws_constants  # noqa: E402


def build_seq_prompt(domain: str, question: str, solution: str, partial_response: str = "") -> str:
    """Format the exact conditioned rewrite template from `external/finetuning-with-sampling/constants.py`."""
    # Local explanation: Select domain-matched prompt template verbatim from upstream repo.
    template = (
        _fws_constants.SEQ_PROMPT_SCI
        if domain == "chemistry"
        else _fws_constants.SEQ_PROMPT_MATH
    )
    return template.format(PROBLEM=question, SOLUTION=solution, RESPONSE=partial_response)


def run_prompt_rewrite_baseline(
    examples: list[BenchmarkExample],
    base_model_name: str,
    output_path: Path,
    logger: logging.Logger,
    batch_size: int = 4,
    max_new_tokens: int = 1536,
    temperature: float = 0.6,
    seed: int = 42,
    trace_logger: LLMTraceLogger | None = None,
    telemetry: TelemetryWriter | None = None,
) -> dict[str, Any]:
    """
    Global context: Resumable single-pass `k=0` prompt-rewrite baseline on `base_model_name`,
    logging exact base-model log-prob shift, answer preservation, and runtime per trace.
    """
    existing = load_jsonl(output_path)
    done_idxs = {int(r["idx"]) for r in existing}
    pending = [ex for ex in examples if ex.idx not in done_idxs]
    logger.info(
        "Prompt-Rewrite (k=0) baseline | model=%s | existing=%d | pending=%d",
        base_model_name,
        len(done_idxs),
        len(pending),
    )

    if pending:
        torch.manual_seed(seed)
        model, tokenizer = load_causal_lm(base_model_name)
        try:
            # Local explanation: Score raw expert traces once for exact paired `delta_avg_logprob`.
            orig_scores = score_sequence_logprobs(
                model,
                tokenizer,
                [ex.prompt for ex in pending],
                [ex.expert_solution for ex in pending],
                batch_size=batch_size,
                max_length=2048,
            )

            generated_texts: list[tuple[str, float]] = []
            for start in tqdm(
                range(0, len(pending), batch_size), desc="Prompt-Rewrite (k=0)"
            ):
                batch = pending[start : start + batch_size]
                prompts_fmt = [
                    format_chat_prompt(
                        build_seq_prompt(ex.domain, ex.prompt, ex.expert_solution, ""),
                        tokenizer,
                    )
                    for ex in batch
                ]
                enc = tokenizer(
                    prompts_fmt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048,
                ).to(model.device)
                width = enc["input_ids"].shape[1]

                t0 = time.perf_counter()
                with torch.no_grad():
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=temperature > 0.0,
                        temperature=temperature if temperature > 0.0 else None,
                        repetition_penalty=1.05,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                dt = (time.perf_counter() - t0) / len(batch)

                for i in range(len(batch)):
                    toks = gen_ids[i, width:]
                    if tokenizer.eos_token_id is not None:
                        hits = (toks == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                        if len(hits) > 0:
                            toks = toks[: int(hits[0].item())]
                    generated_texts.append((tokenizer.decode(toks, skip_special_tokens=True), dt))

            new_scores = score_sequence_logprobs(
                model,
                tokenizer,
                [ex.prompt for ex in pending],
                [t for t, _ in generated_texts],
                batch_size=batch_size,
                max_length=2048,
            )
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for ex, (orig_lp, _, _), (rewritten, dt), (new_lp, _, _) in zip(
            pending, orig_scores, generated_texts, new_scores
        ):
            orig_g = grade_example_response(ex.domain, ex.task_type, ex.expert_solution, ex.ground_truth)
            new_g = grade_example_response(ex.domain, ex.task_type, rewritten, ex.ground_truth)
            rec = {
                "idx": ex.idx,
                "domain": ex.domain,
                "task_type": ex.task_type,
                "mode": "prompt_rewrite_k0",
                "prompt": ex.prompt,
                "expert_solution": ex.expert_solution,
                "response": rewritten,
                "ground_truth": ex.ground_truth,
                "orig_avg_logprob": float(orig_lp),
                "proj_avg_logprob": float(new_lp),
                "delta_avg_logprob": float(new_lp - orig_lp),
                "orig_is_correct": int(orig_g.is_correct),
                "proj_is_correct": int(new_g.is_correct),
                "extracted_answer": new_g.extracted_answer,
                "runtime_sec": round(float(dt), 4),
            }
            append_jsonl_durable(output_path, rec)
            if trace_logger is not None:
                trace_logger.log_io(
                    phase="prompt_rewrite_k0",
                    example_id=f"{ex.domain}:{ex.idx}",
                    model_id=base_model_name,
                    prompt=ex.prompt,
                    output=rewritten,
                    meta={"delta_logprob": rec["delta_avg_logprob"], "is_correct": rec["proj_is_correct"]},
                )
        if telemetry is not None:
            telemetry.emit("prompt_rewrite_done", {"count": len(examples)})

    all_rows = load_jsonl(output_path)
    n = max(1, len(all_rows))
    return {
        "output_path": str(output_path),
        "mode": "prompt_rewrite_k0",
        "count": len(all_rows),
        "mean_orig_logprob": sum(r["orig_avg_logprob"] for r in all_rows) / n,
        "mean_proj_logprob": sum(r["proj_avg_logprob"] for r in all_rows) / n,
        "mean_delta_logprob": sum(r["delta_avg_logprob"] for r in all_rows) / n,
        "proj_preservation_rate": sum(r["proj_is_correct"] for r in all_rows) / n,
        "total_runtime_sec": sum(r["runtime_sec"] for r in all_rows),
    }
