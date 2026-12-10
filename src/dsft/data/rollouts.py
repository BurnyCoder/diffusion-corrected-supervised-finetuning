r"""
Global context:
Resumable batched GPU rollout sampler and exact base-model token log-probability
scorer for D-SFT.
1. `collect_base_rollouts`: Generates $M$ independent rollouts $y \sim p_{\text{base}}(\cdot \mid x)$
   on strictly decontaminated training/open prompts for `Qwen/Qwen2.5-1.5B-Instruct`
   (primary) and `allenai/OLMo-2-0425-1B-Instruct` (cross-model causal control),
   logging exact runtime, token counts, and untruncated prompt/output traces.
2. `score_sequence_logprobs`: Computes exact per-token conditional log-probabilities
   $\log p_{\text{base}}(y_i \mid x, y_{<i})$ and sequence mean $\bar{\ell}_{\text{base}}(y \mid x)$
   in batched single forward passes (used by `D-SFT-Surprisal`, `D-SFT-BoK`, Pareto
   diagnostics, MCMC scoring, and post-SFT KL drift).
Ref: PyTorch `torch.nn.functional.log_softmax` (https://pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html)
and `external/finetuning-with-sampling/boost_sci.py:35-82`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from dsft.data.datasets import BenchmarkExample
from dsft.logging_utils import LLMTraceLogger, TelemetryWriter, append_jsonl_durable, load_jsonl
from dsft.memory_utils import extract_backbone_and_lm_head


def format_chat_prompt(prompt: str, tokenizer: PreTrainedTokenizerBase) -> str:
    """
    Global context: Apply model chat template identically to
    `external/finetuning-with-sampling/boost_sci.py:38-40` (`model_type == "chat"`).
    """
    # Local explanation: Pass single user message with `add_generation_prompt=True`.
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def load_causal_lm(
    model_name_or_path: str,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a causal LLM and tokenizer in `bf16` with SDPA attention onto GPU."""
    # Local explanation: Use left padding for batched autoregressive `generate()`.
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def score_sequence_logprobs(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[str],
    responses: Sequence[str],
    batch_size: int = 4,
    max_length: int = 2048,
    use_chat_template: bool = True,
) -> list[tuple[float, list[float], list[int]]]:
    """
    Global context: Exact batched autoregressive log-probability computation matching
    `get_logprobs_vLLM` in `external/finetuning-with-sampling/boost_sci.py:55-82`:
    returns `(mean_logprob, per_token_logprobs, response_token_ids)` for each `(prompt, response)`.
    """
    # Local explanation: Tokenize prompts and responses separately so response start index `c` is exact.
    assert len(prompts) == len(responses)
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    results: list[tuple[float, list[float], list[int]]] = []

    for start in range(0, len(prompts), batch_size):
        batch_p = prompts[start : start + batch_size]
        batch_r = responses[start : start + batch_size]

        full_seqs: list[list[int]] = []
        resp_starts: list[int] = []
        resp_slices: list[list[int]] = []

        for p_text, r_text in zip(batch_p, batch_r):
            p_formatted = format_chat_prompt(p_text, tokenizer) if use_chat_template else p_text
            p_ids = tokenizer.encode(p_formatted, add_special_tokens=False)
            if not p_ids:
                raise ValueError("Prompt tokenized to 0 tokens; conditional log-prob requires >=1 prefix token.")
            r_ids = tokenizer.encode(r_text, add_special_tokens=False)
            # Local explanation: Preserve prompt + truncate tail only if combined length exceeds `max_length`.
            avail = max(1, max_length - len(p_ids))
            r_ids = r_ids[:avail]
            full_seqs.append(p_ids + r_ids)
            resp_starts.append(len(p_ids))
            resp_slices.append(r_ids)

        max_seq = max(len(s) for s in full_seqs)
        input_ids = torch.full((len(full_seqs), max_seq), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((len(full_seqs), max_seq), dtype=torch.long, device=device)
        for i, seq in enumerate(full_seqs):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attention_mask[i, : len(seq)] = 1

        # Local explanation: Compute exact per-token log-probs via backbone hidden states +
        # chunked `lm_head` strictly on response positions (0.2 GB vs. 5.6 GB for `[B, L, 151936]`!).
        parts = extract_backbone_and_lm_head(model)
        if parts is not None:
            backbone, lm_head = parts
            hidden = backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            for i, (c, r_ids) in enumerate(zip(resp_starts, resp_slices)):
                if not r_ids:
                    results.append((float("-inf"), [], []))
                    continue
                start_pos = max(0, c - 1)
                end_pos = start_pos + len(r_ids)
                row_h = hidden[i, start_pos:end_pos, :]  # [R, D]
                row_t = input_ids[i, c : c + len(r_ids)]  # [R]
                tok_lps: list[float] = []
                for ch_s in range(0, len(r_ids), 256):
                    ch_e = ch_s + 256
                    ch_logits = lm_head(row_h[ch_s:ch_e]).float()
                    ch_tgt = row_t[ch_s:ch_e]
                    tgt_l = torch.gather(ch_logits, dim=-1, index=ch_tgt.unsqueeze(-1)).squeeze(-1)
                    lse = torch.logsumexp(ch_logits, dim=-1)
                    tok_lps.extend((tgt_l - lse).cpu().tolist())
                mean_lp = float(sum(tok_lps) / len(tok_lps)) if tok_lps else float("-inf")
                results.append((mean_lp, tok_lps, r_ids))
            del hidden, input_ids, attention_mask
        else:
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            for i, (c, r_ids) in enumerate(zip(resp_starts, resp_slices)):
                if not r_ids:
                    results.append((float("-inf"), [], []))
                    continue
                start_pos = max(0, c - 1)
                end_pos = start_pos + len(r_ids)
                row_logits = logits[i, start_pos:end_pos, :].float()
                row_targets = input_ids[i, c : c + len(r_ids)]
                target_logits = torch.gather(row_logits, dim=-1, index=row_targets.unsqueeze(-1)).squeeze(-1)
                lse = torch.logsumexp(row_logits, dim=-1)
                tok_lps = (target_logits - lse).cpu().tolist()
                mean_lp = float(sum(tok_lps) / len(tok_lps)) if tok_lps else float("-inf")
                results.append((mean_lp, tok_lps, r_ids))
            del logits, input_ids, attention_mask

    return results


@dataclass(frozen=True)
class RolloutConfig:
    """Hyperparameters for resumable base-model output distribution sampling."""

    model_name: str
    rollouts_per_prompt: int = 4
    batch_size: int = 8
    max_new_tokens: int = 1024
    temperature: float = 0.8
    top_p: float = 0.95
    seed: int = 42


def collect_base_rollouts(
    examples: list[BenchmarkExample],
    output_path: Path,
    cfg: RolloutConfig,
    logger: logging.Logger,
    trace_logger: LLMTraceLogger | None = None,
    telemetry: TelemetryWriter | None = None,
    max_total_tokens: int | None = None,
) -> Path:
    r"""
    Global context: Resumable batched generator sampling $y \sim p_{\text{base}}(\cdot \mid x)$
    into durable JSONL (`output_path`). Supports token-budget matching (`max_total_tokens`)
    for the cross-model OLMo control (Preregistration Addendum 1.1).
    """
    # Local explanation: Scan existing JSONL records so interrupted runs resume cleanly.
    existing = load_jsonl(output_path)
    done_keys: set[tuple[str, int, int]] = {
        (str(r["domain"]), int(r["idx"]), int(r["rollout_id"])) for r in existing
    }
    total_tokens_so_far = sum(int(r.get("response_tokens", 0)) for r in existing)

    tasks: list[tuple[BenchmarkExample, int]] = []
    for ex in examples:
        for r_id in range(cfg.rollouts_per_prompt):
            key = (ex.domain, ex.idx, r_id)
            if key not in done_keys:
                tasks.append((ex, r_id))

    logger.info(
        "Rollout collection | model=%s | existing=%d (tokens=%d) | remaining=%d",
        cfg.model_name,
        len(done_keys),
        total_tokens_so_far,
        len(tasks),
    )
    if not tasks or (max_total_tokens is not None and total_tokens_so_far >= max_total_tokens):
        return output_path

    torch.manual_seed(cfg.seed)
    model, tokenizer = load_causal_lm(cfg.model_name)
    t_start = time.perf_counter()

    try:
        pbar = tqdm(range(0, len(tasks), cfg.batch_size), desc=f"Rollouts ({cfg.model_name})")
        for batch_idx, start in enumerate(pbar):
            if max_total_tokens is not None and total_tokens_so_far >= max_total_tokens:
                logger.info("Reached matched token budget %d; stopping rollouts.", max_total_tokens)
                break

            batch = tasks[start : start + cfg.batch_size]
            formatted = [format_chat_prompt(ex.prompt, tokenizer) for ex, _ in batch]
            enc = tokenizer(
                formatted,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(model.device)
            prompt_width = enc["input_ids"].shape[1]

            t0 = time.perf_counter()
            with torch.no_grad():
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=cfg.max_new_tokens,
                    do_sample=True,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            dt = time.perf_counter() - t0

            for i, (ex, r_id) in enumerate(batch):
                new_ids = gen_ids[i, prompt_width:]
                # Local explanation: Strip trailing pad tokens while preserving clean text.
                if tokenizer.eos_token_id is not None:
                    eos_hits = (new_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                    if len(eos_hits) > 0:
                        new_ids = new_ids[: int(eos_hits[0].item())]
                text = tokenizer.decode(new_ids, skip_special_tokens=True)
                n_tok = int(new_ids.numel())
                total_tokens_so_far += n_tok

                rec = {
                    "domain": ex.domain,
                    "idx": ex.idx,
                    "rollout_id": r_id,
                    "task_type": ex.task_type,
                    "model_name": cfg.model_name,
                    "prompt": ex.prompt,
                    "response": text,
                    "response_tokens": n_tok,
                    "batch_sec": round(dt / len(batch), 4),
                }
                append_jsonl_durable(output_path, rec)
                if trace_logger is not None:
                    trace_logger.log_io(
                        phase="rollout",
                        example_id=f"{ex.domain}:{ex.idx}:r{r_id}",
                        model_id=cfg.model_name,
                        prompt=ex.prompt,
                        output=text,
                        meta={"response_tokens": n_tok},
                    )

            if telemetry is not None and (batch_idx % 5 == 0):
                elapsed = max(1e-6, time.perf_counter() - t_start)
                telemetry.emit(
                    "rollout_progress",
                    {
                        "done_rollouts": len(done_keys) + start + len(batch),
                        "total_rollouts": len(done_keys) + len(tasks),
                        "total_tokens": total_tokens_so_far,
                        "tokens_per_sec": round(total_tokens_so_far / elapsed, 1),
                        "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
                        if torch.cuda.is_available()
                        else 0.0,
                    },
                )
    finally:
        # Local explanation: Explicitly release GPU memory so subsequent stages have full 8 GB VRAM.
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return output_path
