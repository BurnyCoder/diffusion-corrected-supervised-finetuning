# Project Progress Log

**Last Updated:** 2026-12-11 05:24 CET  
**Current Phase:** Stage 3.3 — Launching Primary Diffusion Meta-Model Training (**`D01-mdlm-qwen-chem`**, `A2DQwen2-0.5B`) on `5,386` decontaminated base rollouts (`2,179,274` response tokens)  
**Overall Completion:** ~39% of total project (Stages 0–2 complete = 100% setup/preregistration/codebase; Stage 3 ~45% complete with `E00-base` + `R01a` + `R01b` done; ~61% remaining across `D01`, Main D-SFT, baselines, controls, Math+OOD, ablations, and final paper)

---

## Completed
- **Stage 0 (Setup & Caches — Done):** `uv` Python 3.12 `.venv` (`torch 2.11.0+cu128`, RTX 5070 Blackwell `sm_120` verified), pinned submodules (`external/dllm @ ca176752fbce`, `external/finetuning-with-sampling @ b3af6462c3d9`), public GitHub repo + GitHub Pages (`https://burnycoder.github.io/diffusion-corrected-supervised-finetuning/`), Hugging Face collection (`BurnyCoder/diffusion-corrected-supervised-finetuning-d-sft-6b1b1371b071574f0cba8752`), `D:\AI\hf_cache` & `D:\AI\diffusion-corrected-supervised-finetuning`.
- **Stage 1 (Literature, SoTA, Preregistration — Done, PR #1 & #2):** `reports/literature-review.md`, `reports/state-of-the-art-review.md`, frozen `reports/preregistration.md` + Addendum 1.1, `reports/planned-runs.md`, Adversarial Review #1.
- **Stage 2 (Modular Codebase, Dashboard, TDD & Hardware Profiling — Done, PR #3–#6):** Complete `src/dsft/` package, 22/22 passing `pytest` tests, live local dashboard (`http://127.0.0.1:8787`), static GitHub Pages explorer (`docs/index.html`), exact chunked `lm_head` CE (6.05× faster `2.75 GB` VRAM `0.5B` MDLM; `0.81s/ex` full-param `1.5B` SFT), chunked log-prob scoring fix (`0.2 GB`), exact chunked MDLM `NLLMetric`/`PPLMetric` & `prediction_step` parity fix (`PR #8`), Adversarial Review #2.
- **Stage 3.1 — `E00-base` (Non-Trained Anchor, `Qwen/Qwen2.5-1.5B-Instruct`, PR #7):**
  - Chemistry L-3 (`n=600`): **`22.00%`** (`95% CI: [18.67%, 25.50%]`; strictly decontaminated `n=593`: **`22.26%`**; MCQ `24.76%`, balancing `2.67%`; mean length `518.6` tok; KL `0.0000`).
  - Prior Retention (`n=2,312`): **`52.55%`** mean (`MMLU` stratified 1,140: **`61.67% ± 1.36%`**, `ARC-Challenge` full 1,172: **`43.43% ± 1.45%`**).
- **Stage 3.2 — Base Rollout Corpus (`R01a` + `R01b`, Complete):**
  - **`R01a-qwen-chem`:** `3,586` rollouts (`1,793` decontaminated Chemistry train prompts × 2 rollouts; 7 exact train/test duplicates excluded), **`1,806,925` response tokens** (`mean=503.9`, `max=1024`, `0` empty), wall-clock `3h 27m`.
  - **`R01b-qwen-open`:** `1,800` rollouts (`1,800` 13-gram-decontaminated GSM8K-train + Alpaca prompts × 1 rollout, `0` leaked), **`372,349` response tokens** (`mean=206.9`, `max=768`, `0` empty), wall-clock `55m`.
  - **Combined `R01` corpus:** **`5,386` traces / `2,179,274` response tokens** strictly from frozen `Qwen/Qwen2.5-1.5B-Instruct`.

## Running Now
- **Launching `D01-mdlm-qwen-chem`:** Training full-parameter `bf16` `A2DQwen2-0.5B` MDLM (`StratifiedMDLMTrainer`, antithetic timesteps, `right_shift_logits=True`, `lr=5e-5`, cosine, `eff_bs=32`, `max_len=1536`, 3 epochs, saving `10%`, `25%`, `50%`, `100%` milestones) on combined `R01a` + `R01b` (95%/5% prompt-disjoint split). ETA ~1.5–2h (`~2.75 GB` VRAM).
- **Live Dashboard Daemon (`task-512`):** Running at `http://127.0.0.1:8787`.

## Waiting Policy
- Waiting passively via system notification (30-minute heartbeat / automatic completion wakeup) once `D01-mdlm-qwen-chem` launches (~1.5–2h).

## Planned Next (Main Ours FIRST, Then Trained Baselines & Controls)
1. **Finish Stage 3 (~4.5–5h remaining):** Finish **`D01-mdlm-qwen-chem`** (~1.5–2h) + upload `D01` to HF collection → Chemistry SDEdit `t0` Pareto sweep (`T01`/`T02`, ~1h) → train & eval **Main (Ours) `S02-chem-dsft-uniform`** FIRST (~1.7h) → push GitHub & HF + Adversarial Review #3.
2. **Stage 4 (~5–6h):** Remaining Main Chemistry variants (`S03-dsft-surprisal`, `S04-dsft-remdm`, `S04b-dsft-reasoning-only`, `S05-dsft-bok`).
3. **Stage 5 (~18–24h):** Trained Baselines (`S01-vanilla`, `S06-prompt-rewrite k=0`, `S07-mcmc` with `block_num=58`, `S08-kl-sft`) + Causal Controls (`D02` on `OLMo-2-1B` → `S09-ctrl-crossmodel`, `S10-ctrl-initonly`, `S11-ctrl-random`, `S12-ctrl-lenmatched`).
4. **Stage 6 (~24–36h):** MATH L3–5 (`7,962/1,024`) + OOD (`AMC`, `GSM8K`, `MATH-TTT`) + Pass@k (`k=1..32`).
5. **Stage 7 (~20–30h):** GLP-style scaling ablations (`D01` 10/25/50/100%, `D04` 1.5B, `D03` Dream CART), `t0` SFT Pareto sweep, 3-seed & LR/epoch sensitivity.
6. **Stage 8 (~6–8h):** Single-command `regenerate_all`, `reports/paper.pdf`, X/Twitter & NeurIPS poster diagrams, final GitHub Pages polish, final audit.
