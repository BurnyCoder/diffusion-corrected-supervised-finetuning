r"""
Global context:
Discrete SDEdit on-manifold projection operators transforming off-policy expert traces
$(x, y_{\text{expert}}) \mapsto (x, \tilde{y}_{\text{diff}})$ closer to $p_{\text{base}}$:
1. `uniform` (`D-SFT-Uniform`): Randomly mask fraction $t_0$ of response tokens and
   denoise via `DreamSampler.infill()` (`external/dllm/dllm/pipelines/dream/sampler.py:246`).
2. `surprisal` (`D-SFT-Surprisal`): Mask the top-$t_0$ response tokens with largest
   base-model surprisal $-\log p_{\text{base}}(y_i \mid x, y_{<i})$ (1 batched pass) and
   denoise via `DreamSampler.infill()`.
3. `reasoning_only` (`D-SFT-ReasoningOnly`, Addendum 1.1): Freeze both prompt $x$ AND
   the final answer span (`\boxed{...}` or final balanced equation line), projecting
   only the reasoning chain.
4. `remdm` (`D-SFT-ReMDM`): Direct port of `kuleshov-group/remdm @ f830d659fb98`
   (`diffusion.py:729-782`, `remdm-conf` & `remdm-loop`, arXiv:2503.00307) applied to
   `A2DQwen2LMHeadModel` logits with prompt tokens strictly pinned unmasked.
5. `bok` (`D-SFT-BoK`): Draw $K_{\text{cand}}$ parallel SDEdit candidates, filter by
   exact training-set answer preservation, and pick highest $\bar{\ell}_{\text{base}}(\tilde{y}\mid x)$.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from dsft.data.datasets import BenchmarkExample
from dsft.data.rollouts import format_chat_prompt, load_causal_lm, score_sequence_logprobs
from dsft.diffusion.model_setup import ensure_dllm_importable, load_diffusion_model_and_tokenizer
from dsft.eval.graders import find_answer_char_span, grade_example_response
from dsft.logging_utils import LLMTraceLogger, TelemetryWriter, append_jsonl_durable, load_jsonl


SDEditMode = Literal["uniform", "surprisal", "reasoning_only", "remdm", "bok"]


def compute_protected_response_mask(
    response_text: str,
    tokenizer: PreTrainedTokenizerBase,
    domain: str,
    task_type: str,
    max_resp_tokens: int,
) -> tuple[list[int], list[bool]]:
    """
    Global context: Map `find_answer_char_span()` onto exact response token indices via
    fast-tokenizer offset mapping so `D-SFT-ReasoningOnly` freezes only the final answer span.
    """
    # Local explanation: Request character offset tuples alongside token IDs.
    enc = tokenizer(
        response_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_resp_tokens,
    )
    resp_ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = list(enc["offset_mapping"])
    span = find_answer_char_span(response_text, domain, task_type)
    if span is None:
        return resp_ids, [False] * len(resp_ids)
    a_start, a_end = span
    protected = [(end > a_start and start < a_end) for start, end in offsets]
    return resp_ids, protected


def apply_sdedit_masking(
    resp_ids: list[int],
    mask_token_id: int,
    t0: float,
    mode: Literal["uniform", "surprisal"],
    generator: torch.Generator,
    token_surprisals: list[float] | None = None,
    protected_mask: list[bool] | None = None,
) -> tuple[list[int], int]:
    """
    Global context: Corrupt a response token sequence by replacing `round(t0 * n_eligible)`
    tokens with `mask_token_id`, either uniformly at random (`uniform`) or targeting the
    highest base-surprisal positions (`surprisal`). Never masks `protected_mask` positions.
    """
    # Local explanation: Collect indices eligible for masking (excluding protected answer tokens).
    n_tok = len(resp_ids)
    if n_tok == 0 or t0 <= 0.0:
        return list(resp_ids), 0

    if protected_mask is None:
        eligible = list(range(n_tok))
    else:
        eligible = [i for i in range(n_tok) if not protected_mask[i]]
    if not eligible:
        return list(resp_ids), 0

    k_mask = min(len(eligible), max(1, int(round(t0 * len(eligible)))))
    if mode == "surprisal" and token_surprisals is not None and len(token_surprisals) >= n_tok:
        # Local explanation: Higher surprisal = more negative log-prob = more off-manifold.
        scores = torch.tensor([token_surprisals[i] for i in eligible], dtype=torch.float32)
        top_local = torch.topk(scores, k=k_mask).indices.tolist()
        chosen = [eligible[j] for j in top_local]
    else:
        perm = torch.randperm(len(eligible), generator=generator)[:k_mask].tolist()
        chosen = [eligible[j] for j in perm]

    corrupted = list(resp_ids)
    for pos in chosen:
        corrupted[pos] = mask_token_id
    return corrupted, len(chosen)


@torch.no_grad()
def infill_masked_responses(
    diffusion_model: PreTrainedModel,
    diffusion_tokenizer: PreTrainedTokenizerBase,
    prompt_ids_batch: list[list[int]],
    masked_resp_ids_batch: list[list[int]],
    steps: int = 32,
    temperature: float = 0.6,
    top_p: float = 0.95,
    alg: str = "maskgit_plus",
) -> list[list[int]]:
    """
    Global context: Directly delegates parallel reverse diffusion denoising to
    `DreamSampler.infill()` in `external/dllm/dllm/pipelines/dream/sampler.py:246-442`,
    which uses right-aligned left-EOS-padded tensors, real 1/0 `attention_mask`,
    AR-aligned `right_shift_logits=True`, and preserves all unmasked prompt & anchor tokens.
    """
    dllm = ensure_dllm_importable()
    DreamSampler = dllm.pipelines.dream.DreamSampler
    DreamSamplerConfig = dllm.pipelines.dream.DreamSamplerConfig

    sampler = DreamSampler(model=diffusion_model, tokenizer=diffusion_tokenizer)
    # Local explanation: Concatenate frozen prompt + partially masked response into 1D canvases.
    canvases = [p + r for p, r in zip(prompt_ids_batch, masked_resp_ids_batch)]
    cfg = DreamSamplerConfig(
        steps=steps,
        alg=alg,
        alg_temp=0.0,
        temperature=temperature,
        top_p=top_p,
        top_k=50,
        right_shift_logits=True,
    )
    out = sampler.infill(canvases, config=cfg, return_dict=False)
    # Local explanation: `DreamSampler.infill` right-aligns each sequence; final `len(r)` tokens are response.
    # Guard `len(r) > 0` because Python `-0:` would otherwise slice the entire prompt tensor!
    return [
        out[i, -len(r) :].cpu().tolist() if len(r) > 0 else []
        for i, r in enumerate(masked_resp_ids_batch)
    ]


@torch.no_grad()
def remdm_edit_responses(
    diffusion_model: PreTrainedModel,
    diffusion_tokenizer: PreTrainedTokenizerBase,
    prompt_ids_batch: list[list[int]],
    expert_resp_ids_batch: list[list[int]],
    steps: int = 32,
    eta: float = 0.06,
    t_start: float = 0.35,
    temperature: float = 0.6,
    top_p: float = 0.95,
    strategy: Literal["remdm-conf", "remdm-loop"] = "remdm-conf",
    seed: int = 42,
) -> list[list[int]]:
    r"""
    Global context: Direct port of ReMDM (`remdm-conf` & `remdm-loop`) from
    `kuleshov-group/remdm @ f830d659fb98` (`diffusion.py:729-782`, Wang et al.,
    ICLR 2025, arXiv:2503.00307) over `A2DQwen2LMHeadModel` logits (`right_shift_logits=True`).
    Starts from full expert traces (zero calls to `p_base`!) and lets $D_\phi$ iteratively
    remask low-confidence / off-manifold response tokens while keeping prompt tokens frozen.
    """
    device = next(diffusion_model.parameters()).device
    mask_id = int(diffusion_tokenizer.mask_token_id)
    pad_id = int(diffusion_tokenizer.eos_token_id)

    seqs = [p + r for p, r in zip(prompt_ids_batch, expert_resp_ids_batch)]
    bsz = len(seqs)
    seq_lens = [len(s) for s in seqs]
    max_t = max(seq_lens)

    # Local explanation: Right-pad with EOS and maintain explicit `attention_mask` & `response_region`.
    x = torch.full((bsz, max_t), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_t), dtype=torch.long, device=device)
    response_region = torch.zeros((bsz, max_t), dtype=torch.bool, device=device)
    for i, (p, r) in enumerate(zip(prompt_ids_batch, expert_resp_ids_batch)):
        tot = len(p) + len(r)
        x[i, :tot] = torch.tensor(p + r, dtype=torch.long, device=device)
        attention_mask[i, :tot] = 1
        response_region[i, len(p) : tot] = True

    gen = torch.Generator(device=device).manual_seed(seed)

    # Local explanation: Compute initial negative confidence `-p_x0(x_i)` from `D_phi` so
    # `remdm-conf` immediately targets tokens that look lowest-probability under `D_phi`!
    def _forward_probs(cur_x: torch.Tensor) -> torch.Tensor:
        logits = diffusion_model(input_ids=cur_x, attention_mask=attention_mask).logits
        # Local explanation: Apply Dream/DiffuLLaMA 1-token AR-aligned shift.
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1).float()
        if temperature > 0.0:
            logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        probs[..., mask_id] = 0.0  # SUBS zero-mask-prob constraint (`kuleshov-group/mdlm`)
        if top_p < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            keep = cum_p <= top_p
            keep[..., 0] = True
            filtered = sorted_p * keep
            filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, filtered)
        else:
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return probs

    def _sample_categorical(probs: torch.Tensor) -> torch.Tensor:
        # Local explanation: Gumbel-max categorical sampling matching `remdm/diffusion.py:26`.
        probs_clamped = probs.clamp_min(1e-12)
        gumbel = -torch.log(-torch.log(torch.rand(probs.shape, generator=gen, device=device).clamp_min(1e-7)))
        return (torch.log(probs_clamped) + gumbel).argmax(dim=-1)

    p_init = _forward_probs(x)
    # Local explanation: Higher `conf` = lower model probability -> higher remask chance in `remdm-conf`.
    tok_probs = torch.gather(p_init, dim=-1, index=x.unsqueeze(-1)).squeeze(-1)
    conf = torch.where(response_region, -tok_probs, torch.full_like(tok_probs, -torch.inf))

    timesteps = torch.linspace(t_start, 1e-4, steps + 1, device=device)
    for step_idx in range(steps):
        t_val = float(timesteps[step_idx].item())
        s_val = float(timesteps[step_idx + 1].item())
        alpha_t = 1.0 - t_val
        alpha_s = 1.0 - s_val

        p_x0 = _forward_probs(x)
        if strategy == "remdm-conf":
            # Local explanation: Exact `remdm-conf` kernel from `kuleshov-group/remdm/diffusion.py:729-754`.
            sigma_max = min(1.0, (1.0 - alpha_s) / max(alpha_t, 1e-6))
            remask_scores = conf.masked_fill((x == mask_id) | (~response_region), -torch.inf)
            # Local explanation: Softmax over response positions scaled by `eta * len` gives controlled remask rate.
            resp_counts = response_region.sum(dim=-1, keepdim=True).clamp_min(1).float()
            eta_pos = F.softmax(remask_scores, dim=-1) * (eta * resp_counts)
            eta_pos = eta_pos.clamp(0.0, 1.0)
            eta_pos = torch.where((x == mask_id) | (~response_region), torch.zeros_like(eta_pos), eta_pos)
            sigma = (eta_pos * sigma_max).clamp(0.0, 1.0 - 1e-6)
        else:
            # Local explanation: Exact `remdm-loop` kernel from `kuleshov-group/remdm/diffusion.py:773-781`.
            sigma_val = min(eta, (1.0 - alpha_s) / max(alpha_t, 1e-6))
            sigma = torch.where(
                response_region & (x != mask_id),
                torch.full((bsz, max_t), sigma_val, device=device),
                torch.zeros((bsz, max_t), device=device),
            )

        # Local explanation: Transition probs for currently unmasked (`q_unmasked`) vs masked (`q_masked`) tokens.
        one_minus_sig = (1.0 - sigma).unsqueeze(-1)
        q_unmasked = F.one_hot(x, num_classes=p_x0.shape[-1]).float() * one_minus_sig
        q_unmasked[..., mask_id] = sigma

        denom = max(1.0 - alpha_t, 1e-6)
        unmask_mass = ((alpha_s - (1.0 - sigma) * alpha_t) / denom).clamp(0.0, 1.0)
        stay_mask_mass = (1.0 - unmask_mass).clamp(0.0, 1.0)
        q_masked = p_x0 * unmask_mass.unsqueeze(-1)
        q_masked[..., mask_id] = stay_mask_mass

        is_unmasked = (x != mask_id).unsqueeze(-1)
        q_xs = torch.where(is_unmasked, q_unmasked, q_masked)
        xs = _sample_categorical(q_xs)

        # Local explanation: Strictly preserve prompt & padding tokens every step.
        xs = torch.where(response_region, xs, x)

        # Local explanation: Refresh `conf` on newly unmasked and newly remasked positions.
        unmasked_now = (x == mask_id) & (xs != mask_id) & response_region
        remasked_now = (x != mask_id) & (xs == mask_id) & response_region
        new_p = torch.gather(p_x0, dim=-1, index=xs.unsqueeze(-1)).squeeze(-1)
        conf = torch.where(unmasked_now, -new_p, conf)
        conf = torch.where(remasked_now, torch.full_like(conf, -torch.inf), conf)
        x = xs

    # Local explanation: Final clean unmasking pass guarantees zero `[MASK]` tokens remain.
    remaining_mask = (x == mask_id) & response_region
    if remaining_mask.any():
        p_final = _forward_probs(x)
        x = torch.where(remaining_mask, p_final.argmax(dim=-1), x)

    return [
        x[i, len(p) : len(p) + len(r)].cpu().tolist()
        for i, (p, r) in enumerate(zip(prompt_ids_batch, expert_resp_ids_batch))
    ]


@dataclass(frozen=True)
class ProjectionConfig:
    """Configuration for offline Discrete SDEdit dataset projection."""

    mode: SDEditMode = "uniform"
    t0: float = 0.30
    steps: int = 32
    temperature: float = 0.6
    top_p: float = 0.95
    batch_size: int = 4
    max_length: int = 1536
    bok_candidates: int = 4
    bok_base_mode: Literal["uniform", "surprisal"] = "surprisal"
    reasoning_base_mode: Literal["uniform", "surprisal"] = "surprisal"
    remdm_eta: float = 0.06
    remdm_strategy: Literal["remdm-conf", "remdm-loop"] = "remdm-conf"
    seed: int = 42


def project_dataset_with_diffusion(
    examples: list[BenchmarkExample],
    diffusion_model_dir: Path,
    base_model_name: str,
    output_path: Path,
    cfg: ProjectionConfig,
    logger: logging.Logger,
    trace_logger: LLMTraceLogger | None = None,
    telemetry: TelemetryWriter | None = None,
) -> dict[str, Any]:
    r"""
    Global context: Resumable offline projection pipeline transforming expert dataset
    `examples` with $D_\phi$ (`diffusion_model_dir`), scoring both original and projected
    traces under `base_model_name` ($\bar{\ell}_{\text{base}}$, $\Delta\bar{\ell}_{\text{base}}$),
    checking exact answer preservation ($R_{\text{pres}}$), and logging exact wall-clock & FLOPs.
    """
    existing = load_jsonl(output_path)
    done_idxs = {int(r["idx"]) for r in existing}
    pending = [ex for ex in examples if ex.idx not in done_idxs]
    logger.info(
        "Diffusion SDEdit projection | mode=%s | t0=%.2f | existing=%d | pending=%d",
        cfg.mode,
        cfg.t0,
        len(done_idxs),
        len(pending),
    )

    if pending:
        # Step 1: Score original expert traces under frozen `p_base` (and cache per-token surprisals).
        base_model, base_tok = load_causal_lm(base_model_name)
        orig_scores = score_sequence_logprobs(
            base_model,
            base_tok,
            [ex.prompt for ex in pending],
            [ex.expert_solution for ex in pending],
            batch_size=cfg.batch_size,
            max_length=cfg.max_length,
        )
        # Local explanation: Unload base LLM before loading diffusion model so 8 GB VRAM stays roomy.
        del base_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Step 2: Run batched diffusion projection with `D_phi`.
        diff_model, diff_tok = load_diffusion_model_and_tokenizer(diffusion_model_dir)
        diff_model.eval()
        mask_id = int(diff_tok.mask_token_id)
        gen = torch.Generator().manual_seed(cfg.seed)

        projected_candidates: list[list[tuple[str, float, float]]] = []  # per example: [(text, edit_frac, sec)]
        t_proj_start = time.perf_counter()

        try:
            n_draws = cfg.bok_candidates if cfg.mode == "bok" else 1
            for start in tqdm(
                range(0, len(pending), cfg.batch_size),
                desc=f"SDEdit({cfg.mode}, t0={cfg.t0})",
            ):
                batch_ex = pending[start : start + cfg.batch_size]
                batch_orig = orig_scores[start : start + cfg.batch_size]

                p_ids_batch: list[list[int]] = []
                r_ids_batch: list[list[int]] = []
                protected_batch: list[list[bool] | None] = []
                surprisal_batch: list[list[float]] = []

                for ex, (_, tok_lps, _) in zip(batch_ex, batch_orig):
                    p_str = format_chat_prompt(ex.prompt, diff_tok)
                    p_ids = diff_tok.encode(p_str, add_special_tokens=False)
                    avail = max(8, cfg.max_length - len(p_ids))
                    if cfg.mode == "reasoning_only":
                        r_ids, prot = compute_protected_response_mask(
                            ex.expert_solution, diff_tok, ex.domain, ex.task_type, avail
                        )
                    else:
                        r_ids = diff_tok.encode(ex.expert_solution, add_special_tokens=False)[:avail]
                        prot = None
                    p_ids_batch.append(p_ids)
                    r_ids_batch.append(r_ids)
                    protected_batch.append(prot)
                    # Local explanation: Surprisal = `-log p_base(tok)`; align length if truncated.
                    surps = [-lp for lp in tok_lps[: len(r_ids)]]
                    if len(surps) < len(r_ids):
                        surps.extend([0.0] * (len(r_ids) - len(surps)))
                    surprisal_batch.append(surps)

                batch_cands: list[list[tuple[str, float, float]]] = [[] for _ in batch_ex]
                for draw_idx in range(n_draws):
                    t0_call = time.perf_counter()
                    if cfg.mode == "remdm":
                        out_ids_batch = remdm_edit_responses(
                            diff_model,
                            diff_tok,
                            p_ids_batch,
                            r_ids_batch,
                            steps=cfg.steps,
                            eta=cfg.remdm_eta,
                            t_start=cfg.t0,
                            temperature=cfg.temperature,
                            top_p=cfg.top_p,
                            strategy=cfg.remdm_strategy,
                            seed=cfg.seed + start + draw_idx,
                        )
                    else:
                        mask_mode: Literal["uniform", "surprisal"] = "uniform"
                        if cfg.mode == "surprisal":
                            mask_mode = "surprisal"
                        elif cfg.mode == "bok":
                            mask_mode = cfg.bok_base_mode
                        elif cfg.mode == "reasoning_only":
                            mask_mode = cfg.reasoning_base_mode

                        masked_batch = [
                            apply_sdedit_masking(
                                r_ids,
                                mask_token_id=mask_id,
                                t0=cfg.t0,
                                mode=mask_mode,
                                generator=gen,
                                token_surprisals=surps,
                                protected_mask=prot,
                            )[0]
                            for r_ids, surps, prot in zip(r_ids_batch, surprisal_batch, protected_batch)
                        ]
                        out_ids_batch = infill_masked_responses(
                            diff_model,
                            diff_tok,
                            p_ids_batch,
                            masked_batch,
                            steps=cfg.steps,
                            temperature=cfg.temperature,
                            top_p=cfg.top_p,
                        )
                    dt_draw = (time.perf_counter() - t0_call) / len(batch_ex)

                    for i, (orig_ids, proj_ids) in enumerate(zip(r_ids_batch, out_ids_batch)):
                        n_changed = sum(1 for a, b in zip(orig_ids, proj_ids) if a != b)
                        edit_frac = n_changed / max(1, len(orig_ids))
                        proj_text = diff_tok.decode(proj_ids, skip_special_tokens=True)
                        batch_cands[i].append((proj_text, edit_frac, dt_draw))

                projected_candidates.extend(batch_cands)

                if telemetry is not None and ((start // cfg.batch_size) % 5 == 0):
                    telemetry.emit(
                        "projection_progress",
                        {
                            "mode": cfg.mode,
                            "t0": cfg.t0,
                            "done": len(done_idxs) + start + len(batch_ex),
                            "total": len(examples),
                            "elapsed_sec": round(time.perf_counter() - t_proj_start, 1),
                        },
                    )
        finally:
            del diff_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Step 3: Score all projected candidates under `p_base`, apply `bok` selection if enabled, and persist durably.
        base_model, base_tok = load_causal_lm(base_model_name)
        try:
            flat_prompts: list[str] = []
            flat_texts: list[str] = []
            for ex, cands in zip(pending, projected_candidates):
                for text, _, _ in cands:
                    flat_prompts.append(ex.prompt)
                    flat_texts.append(text)
            flat_scores = score_sequence_logprobs(
                base_model,
                base_tok,
                flat_prompts,
                flat_texts,
                batch_size=cfg.batch_size,
                max_length=cfg.max_length,
            )
        finally:
            del base_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        cursor = 0
        for ex, (orig_lp, _, orig_tok_ids), cands in zip(pending, orig_scores, projected_candidates):
            cand_scores = flat_scores[cursor : cursor + len(cands)]
            cursor += len(cands)

            orig_grade = grade_example_response(
                ex.domain, ex.task_type, ex.expert_solution, ex.ground_truth
            )
            fallback_used = False
            if cfg.mode == "bok":
                # Local explanation: Among candidates preserving the training ground-truth answer,
                # pick the one maximizing average base log-likelihood (`p_C` information projection).
                passing: list[tuple[float, int, str, float, Any]] = []
                total_sec = sum(c[2] for c in cands)
                for c_idx, ((text, edit_frac, _), (lp, _, _)) in enumerate(zip(cands, cand_scores)):
                    g = grade_example_response(ex.domain, ex.task_type, text, ex.ground_truth)
                    if g.is_correct:
                        passing.append((lp, c_idx, text, edit_frac, g))
                if passing:
                    best_lp, _, best_text, best_edit, best_grade = max(passing, key=lambda x: x[0])
                else:
                    fallback_used = True
                    best_lp, best_text, best_edit, best_grade = (
                        orig_lp,
                        ex.expert_solution,
                        0.0,
                        orig_grade,
                    )
                forward_passes = cfg.steps * len(cands)
            else:
                best_text, best_edit, total_sec = cands[0]
                best_lp = cand_scores[0][0]
                best_grade = grade_example_response(ex.domain, ex.task_type, best_text, ex.ground_truth)
                forward_passes = cfg.steps

            rec = {
                "idx": ex.idx,
                "domain": ex.domain,
                "task_type": ex.task_type,
                "mode": cfg.mode,
                "t0": cfg.t0,
                "prompt": ex.prompt,
                "expert_solution": ex.expert_solution,
                "response": best_text,
                "ground_truth": ex.ground_truth,
                "orig_avg_logprob": float(orig_lp),
                "proj_avg_logprob": float(best_lp),
                "delta_avg_logprob": float(best_lp - orig_lp),
                "orig_is_correct": int(orig_grade.is_correct),
                "proj_is_correct": int(best_grade.is_correct),
                "extracted_answer": best_grade.extracted_answer,
                "edit_fraction": round(float(best_edit), 4),
                "fallback_used": fallback_used,
                "orig_tokens": len(orig_tok_ids),
                "runtime_sec": round(float(total_sec), 4),
                "diffusion_forward_passes": int(forward_passes),
            }
            append_jsonl_durable(output_path, rec)
            if trace_logger is not None:
                trace_logger.log_io(
                    phase=f"sdedit_{cfg.mode}",
                    example_id=f"{ex.domain}:{ex.idx}",
                    model_id=str(diffusion_model_dir),
                    prompt=ex.prompt,
                    output=best_text,
                    meta={
                        "delta_logprob": rec["delta_avg_logprob"],
                        "proj_is_correct": rec["proj_is_correct"],
                        "edit_fraction": rec["edit_fraction"],
                    },
                )

    all_rows = load_jsonl(output_path)
    n = max(1, len(all_rows))
    summary = {
        "output_path": str(output_path),
        "mode": cfg.mode,
        "t0": cfg.t0,
        "count": len(all_rows),
        "mean_orig_logprob": sum(r["orig_avg_logprob"] for r in all_rows) / n,
        "mean_proj_logprob": sum(r["proj_avg_logprob"] for r in all_rows) / n,
        "mean_delta_logprob": sum(r["delta_avg_logprob"] for r in all_rows) / n,
        "orig_preservation_rate": sum(r["orig_is_correct"] for r in all_rows) / n,
        "proj_preservation_rate": sum(r["proj_is_correct"] for r in all_rows) / n,
        "mean_edit_fraction": sum(r["edit_fraction"] for r in all_rows) / n,
        "fallback_rate": sum(1 for r in all_rows if r.get("fallback_used")) / n,
        "total_runtime_sec": sum(r["runtime_sec"] for r in all_rows),
    }
    return summary
