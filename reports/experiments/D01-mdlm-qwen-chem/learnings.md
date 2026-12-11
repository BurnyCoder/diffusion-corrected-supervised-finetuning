# Learnings — `D01-mdlm-qwen-chem`

**Date:** 2026-12-11

1. **Caught Double-Weighting Bug in Chunked `NLLMetric`/`PPLMetric` Before Training (`PR #8`):**
   - *Issue:* Inspecting `external/dllm/dllm/core/trainers/utils/metrics.py` right before launching `D01` revealed that `NLLMetric` inherits `torchmetrics.MeanMetric` (computing `sum(value * weight) / sum(weight)`). Passing `value = loss * maskable_count` alongside `weight = maskable_count` would have multiplied by `maskable_count` twice (~1,000× inflated NLL and `ppl = inf`). Furthermore, upstream `BaseMDLMTrainer.prediction_step` hardcoded `return_outputs=True`, bypassing chunked CE during eval.
   - *Fix:* Fixed `StratifiedMDLMTrainer.compute_loss()` to pass per-token mean NLL (`value = loss.detach()`) with `weight = maskable_mask.sum()`, overrode `prediction_step` to use chunked CE under `compute_loss_context_manager()` (`bf16`), and added exact parity tests in `tests/test_mdlm_math.py`. Result: `D01` eval ran in `10.2s` at `3.02 GB` VRAM with exact `eval_ppl` logging (`16.19 → 9.38`).
2. **Always Inspect Real Qualitative Text Before Running Full Sweeps:**
   - *Issue:* Although `D01` converged smoothly in ELBO (`eval_ppl=9.38`), running a 32-example SDEdit diagnostic (`temperature=0.6`, `steps=32`, i.i.d. single-token masking) produced **negative** $\Delta\bar{\ell}_{\text{base}}$ (`-0.449` uniform, `-0.658` surprisal). Reading raw outputs revealed three actionable hypotheses:
     1. **Decoding temperature (`0.6` vs `0.0`):** `external/dllm/examples/a2d/mdlm/sample.py` defaults to `temperature=0.0` (greedy/MAP unmasking) because factorized parallel marginals inject independent noise across adjacent tokens at `temp=0.6` (`"need need"`, `"on on"`).
     2. **BPE subword splicing from i.i.d. single-token masking:** Masking `"Inter"` while pinning `"preting"` forces single-slot subword splices (`"   preting"`, `"equationting"`), heavily penalized by `Qwen2.5-1.5B-Instruct`. Contiguous span/word-aligned or suffix masking avoids mid-word fractures.
     3. **Init & training budget mismatch:** `Qwen/Qwen2.5-0.5B` (base) has a slightly different default system prompt (`"You are a helpful assistant."`) than `Qwen/Qwen2.5-1.5B-Instruct` (`"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."`), and `external/dllm/examples/a2d/README.md` trains A2D models with `lr=1e-4` for `10` epochs (vs. our 3 epochs / 480 steps at `5e-5`).
   - *Action:* Postponed full 1,800-item sweeps until the next session's 9-condition discriminating ablation cleanly separates these three factors!
3. **`HF_HOME` vs `HF_TOKEN_PATH` Authentication Fix:**
   - *Issue:* Redirecting `HF_HOME=D:/AI/hf_cache` caused `HfApi().create_repo()` to return `401 Unauthorized` because the user's cached HF token lives at `~/.cache/huggingface/token`.
   - *Fix:* Added automatic `HF_TOKEN_PATH` fallback in `src/dsft/__init__.py` when `~/.cache/huggingface/token` exists, cleanly authenticating `BurnyCoder` without moving or exposing credentials.
