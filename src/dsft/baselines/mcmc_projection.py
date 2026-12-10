r"""
Global context:
Exact block-wise MCMC Projection Sampling baseline adapted verbatim from
`external/finetuning-with-sampling @ b3af6462c3d9` (`boost_sci.py:159-240` with
`block_num=58` for Chemistry; `boost_math.py` with `block_num=32` for Math;
arXiv:2610.02140 Appendix C.2).

Uses native PyTorch SDPA (`Qwen/Qwen2.5-1.5B-Instruct` in `bf16` on RTX 5070 8 GB)
with exact conditional token log-prob scoring, resumable per-example JSONL persistence,
and exact rollout/token/wall-clock cost telemetry for Hypothesis H4 efficiency analysis.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from dsft.baselines.prompt_rewrite import build_seq_prompt
from dsft.data.datasets import BenchmarkExample
from dsft.data.rollouts import format_chat_prompt, load_causal_lm, score_sequence_logprobs
from dsft.eval.graders import grade_example_response
from dsft.logging_utils import LLMTraceLogger, TelemetryWriter, append_jsonl_durable, load_jsonl


@dataclass(frozen=True)
class MCMCConfig:
    """Hyperparameters matching `boost_sci.py` (`block_num=58`) and `boost_math.py` (`block_num=32`)."""

    max_new_tokens: int = 1856
    block_num: int = 58
    mcmc_steps: int = 10
    temperature: float = 0.6
    repetition_penalty: float = 1.05
    seed: int = 42


@torch.no_grad()
def _score_token_ids(
    model: PreTrainedModel,
    context_ids: list[int],
    response_ids: list[int],
) -> float:
    r"""Compute exact mean log-probability $\frac{1}{L}\sum_i \log p_{\text{base}}(y_i \mid x, y_{<i})$."""
    # Local explanation: Single causal forward pass matching `get_logprobs_vLLM` in `boost_sci.py:55-82`.
    if not response_ids:
        return float("-inf")
    device = next(model.parameters()).device
    full = torch.tensor([context_ids + response_ids], dtype=torch.long, device=device)
    logits = model(input_ids=full).logits
    log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    c = len(context_ids)
    targets = full[:, c:]
    rel = log_probs[:, c - 1 : c - 1 + len(response_ids), :]
    gathered = torch.gather(rel, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return float(gathered.mean().item())


@torch.no_grad()
def _propose_extension(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    domain: str,
    question: str,
    solution: str,
    current_ids: list[int],
    ext_len: int,
    cfg: MCMCConfig,
) -> tuple[list[int], int]:
    """
    Global context: Mirrors `proposal_vLLM` in `boost_sci.py:84-121`: formats
    `SEQ_PROMPT(question, solution, decode(current_ids))` + `current_ids` and extends
    by `ext_len` tokens with `temperature=0.6`, `repetition_penalty=1.05`.
    """
    # Local explanation: Decode current prefix, embed in `SEQ_PROMPT`, and append raw prefix tokens.
    device = next(model.parameters()).device
    current_txt = tokenizer.decode(current_ids, skip_special_tokens=True)
    seq_prompt = build_seq_prompt(domain, question, solution, current_txt)
    formatted = format_chat_prompt(seq_prompt, tokenizer)
    ctx_ids = tokenizer.encode(formatted, add_special_tokens=False)
    prefix = torch.tensor([ctx_ids + current_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(prefix)

    out = model.generate(
        input_ids=prefix,
        attention_mask=attn,
        max_new_tokens=max(1, ext_len),
        do_sample=cfg.temperature > 0.0,
        temperature=cfg.temperature if cfg.temperature > 0.0 else None,
        repetition_penalty=cfg.repetition_penalty,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_toks = out[0, prefix.shape[1] :].cpu().tolist()
    return current_ids + new_toks, len(new_toks)


def run_mcmc_projection_single(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    ex: BenchmarkExample,
    cfg: MCMCConfig,
    rng: random.Random,
) -> dict[str, Any]:
    """
    Global context: Exact Python/PyTorch execution of `proj_samp_vLLM` (`boost_sci.py:159-240`)
    for one training example, returning boosted tokens, acceptance rate, and exact token/call counts.
    """
    # Local explanation: Pre-encode unconditioned prompt `x` once for repeated log-prob scoring.
    assert cfg.max_new_tokens % cfg.block_num == 0
    jump_size = cfg.max_new_tokens // cfg.block_num
    uncond_ctx = tokenizer.encode(format_chat_prompt(ex.prompt, tokenizer), add_special_tokens=False)

    gen: list[int] = []
    attempts = 0
    acceptances = 0
    proposal_calls = 0
    generated_tokens_total = 0
    cur_lp = float("-inf")
    eos_id = tokenizer.eos_token_id

    t0 = time.perf_counter()
    for _ in range(cfg.block_num):
        gen, n_new = _propose_extension(
            model, tokenizer, ex.domain, ex.prompt, ex.expert_solution, gen, jump_size, cfg
        )
        proposal_calls += 1
        generated_tokens_total += n_new
        cur_lp = _score_token_ids(model, uncond_ctx, gen)

        for _ in range(cfg.mcmc_steps):
            attempts += 1
            t_len = len(gen)
            if t_len == 0:
                continue
            idx = rng.randint(0, t_len - 1)
            prop, n_prop = _propose_extension(
                model,
                tokenizer,
                ex.domain,
                ex.prompt,
                ex.expert_solution,
                gen[:idx],
                t_len - idx,
                cfg,
            )
            proposal_calls += 1
            generated_tokens_total += n_prop
            prop_lp = _score_token_ids(model, uncond_ctx, prop)
            if prop_lp > cur_lp:
                acceptances += 1
                gen = prop
                cur_lp = prop_lp

        if eos_id is not None and eos_id in gen:
            gen = gen[: gen.index(eos_id) + 1]
            break

    dt = time.perf_counter() - t0
    text = tokenizer.decode(gen, skip_special_tokens=True)
    return {
        "response": text,
        "proj_avg_logprob": cur_lp,
        "runtime_sec": round(dt, 4),
        "attempts": attempts,
        "acceptances": acceptances,
        "acceptance_ratio": round(acceptances / max(1, attempts), 4),
        "proposal_calls": proposal_calls,
        "generated_tokens_total": generated_tokens_total,
    }


def run_mcmc_projection_dataset(
    examples: list[BenchmarkExample],
    base_model_name: str,
    output_path: Path,
    cfg: MCMCConfig,
    logger: logging.Logger,
    trace_logger: LLMTraceLogger | None = None,
    telemetry: TelemetryWriter | None = None,
) -> dict[str, Any]:
    """
    Global context: Resumable dataset-level MCMC projection runner persisting each
    completed example immediately with `os.fsync()` so multi-hour MCMC baselines survive restarts.
    """
    existing = load_jsonl(output_path)
    done_idxs = {int(r["idx"]) for r in existing}
    pending = [ex for ex in examples if ex.idx not in done_idxs]
    logger.info(
        "MCMC Projection baseline | model=%s | blocks=%d | steps=%d | existing=%d | pending=%d",
        base_model_name,
        cfg.block_num,
        cfg.mcmc_steps,
        len(done_idxs),
        len(pending),
    )

    if pending:
        rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        model, tokenizer = load_causal_lm(base_model_name)
        try:
            orig_scores = score_sequence_logprobs(
                model,
                tokenizer,
                [ex.prompt for ex in pending],
                [ex.expert_solution for ex in pending],
                batch_size=4,
                max_length=2048,
            )
            for idx_pos, (ex, (orig_lp, _, _)) in enumerate(
                tqdm(zip(pending, orig_scores), total=len(pending), desc="MCMC Projection")
            ):
                res = run_mcmc_projection_single(model, tokenizer, ex, cfg, rng)
                orig_g = grade_example_response(
                    ex.domain, ex.task_type, ex.expert_solution, ex.ground_truth
                )
                proj_g = grade_example_response(
                    ex.domain, ex.task_type, res["response"], ex.ground_truth
                )
                rec = {
                    "idx": ex.idx,
                    "domain": ex.domain,
                    "task_type": ex.task_type,
                    "mode": "mcmc_projection",
                    "prompt": ex.prompt,
                    "expert_solution": ex.expert_solution,
                    "response": res["response"],
                    "ground_truth": ex.ground_truth,
                    "orig_avg_logprob": float(orig_lp),
                    "proj_avg_logprob": float(res["proj_avg_logprob"]),
                    "delta_avg_logprob": float(res["proj_avg_logprob"] - orig_lp),
                    "orig_is_correct": int(orig_g.is_correct),
                    "proj_is_correct": int(proj_g.is_correct),
                    "extracted_answer": proj_g.extracted_answer,
                    "runtime_sec": res["runtime_sec"],
                    "acceptance_ratio": res["acceptance_ratio"],
                    "proposal_calls": res["proposal_calls"],
                    "generated_tokens_total": res["generated_tokens_total"],
                }
                append_jsonl_durable(output_path, rec)
                if trace_logger is not None:
                    trace_logger.log_io(
                        phase="mcmc_projection",
                        example_id=f"{ex.domain}:{ex.idx}",
                        model_id=base_model_name,
                        prompt=ex.prompt,
                        output=res["response"],
                        meta={
                            "delta_logprob": rec["delta_avg_logprob"],
                            "is_correct": rec["proj_is_correct"],
                            "proposal_calls": rec["proposal_calls"],
                        },
                    )
                if telemetry is not None and (idx_pos % 5 == 0):
                    telemetry.emit(
                        "mcmc_progress",
                        {
                            "done": len(done_idxs) + idx_pos + 1,
                            "total": len(examples),
                            "last_sec": res["runtime_sec"],
                            "last_delta_lp": round(rec["delta_avg_logprob"], 4),
                        },
                    )
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    all_rows = load_jsonl(output_path)
    n = max(1, len(all_rows))
    return {
        "output_path": str(output_path),
        "mode": "mcmc_projection",
        "count": len(all_rows),
        "mean_orig_logprob": sum(r["orig_avg_logprob"] for r in all_rows) / n,
        "mean_proj_logprob": sum(r["proj_avg_logprob"] for r in all_rows) / n,
        "mean_delta_logprob": sum(r["delta_avg_logprob"] for r in all_rows) / n,
        "proj_preservation_rate": sum(r["proj_is_correct"] for r in all_rows) / n,
        "total_runtime_sec": sum(r["runtime_sec"] for r in all_rows),
        "mean_proposal_calls": sum(r["proposal_calls"] for r in all_rows) / n,
    }
