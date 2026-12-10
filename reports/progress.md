# Project Progress Log

**Last Updated:** 2026-12-11 00:48 CET  
**Current Phase:** Stage 3 — Collecting Base Rollouts (`R01a-qwen-chem`) for Main Diffusion Meta-Model (`D01`)  
**Overall Completion:** ~35% (Stages 0–2 complete; `E00-base` Chemistry + Prior Retention complete; `R01a` rollout collection active on RTX 5070)

---

## Completed
- **Stages 0–2:** Environment (`torch 2.11.0+cu128`, RTX 5070 Blackwell `sm_120`), pinned submodules (`external/dllm @ ca176752fbce`, `external/finetuning-with-sampling @ b3af6462c3d9`), literature & SoTA reviews, frozen preregistration + Addendum 1.1, full modular `src/dsft/` package with exact chunked-CE optimization (`22/22` tests passing), GitHub Pages live at `https://burnycoder.github.io/diffusion-corrected-supervised-finetuning/`, local live dashboard at `http://127.0.0.1:8787`, Adversarial Reviews #1 and #2.
- **`E00-base` (Non-Trained Base Anchor — `Qwen/Qwen2.5-1.5B-Instruct`):**
  - Chemistry L-3 (`n=600`): **`22.00%`** (`95% CI: [18.67%, 25.50%]`; strictly decontaminated `n=593`: **`22.26%`**; MCQ `24.76%`, equation balancing `2.67%`).
  - Prior-Capability Retention (`n=2,312`): **`52.55%`** mean (`mmlu` 20×57: **`61.67% ± 1.36%`**, `arc_challenge` full 1,172: **`43.43% ± 1.45%`**; `Idavidrein/gpqa` gated on Hub, documented transparently).

## Running Now
- **`R01a-qwen-chem` (`task-575`):** Collecting `3,586` strictly decontaminated Chemistry train rollouts (`1,793` prompts × `2` rollouts, `batch_size=28`, `max_new_tokens=1024`, `temp=0.8`) from `Qwen/Qwen2.5-1.5B-Instruct` (ETA ~2–3 hours; resumable JSONL).

## Planned Next (Main Ours FIRST, Then Trained Baselines)
1. Collect `R01b-qwen-open` (`2,000` 13-gram-decontaminated open auxiliary prompts × `1` rollout = `2,000` traces, ~1h) → `5,586` total diverse base rollouts.
2. Train **`D01-mdlm-qwen-chem`** (`A2DQwen2-0.5B` full-param `bf16` MDLM, `2.75 GB VRAM`, saving 10/25/50/100% milestones, ~1.5h) → push to Hugging Face collection & GitHub.
3. Run Chemistry Discrete SDEdit `t0` Pareto sweep (`T01` Uniform & `T02` Surprisal across `t0 ∈ {0.15, 0.30, 0.50, 0.70}`), select `t0*` strictly from training diagnostics.
4. Train & evaluate **Main (Ours)** `S02-chem-dsft-uniform` FIRST (~55 min train + ~45 min eval), push to GitHub & Hugging Face, run Adversarial Review #3.
5. Train & evaluate remaining Main variants (`D-SFT-Surprisal`, `D-SFT-ReMDM`, `D-SFT-ReasoningOnly`, `D-SFT-BoK`), **then** trained baselines (`Vanilla-SFT`, `Prompt-Rewrite k=0`, `MCMC-Sampling-SFT`, `KL-Regularized-SFT`) and causal controls (`CrossModel OLMo-2-1B`, `InitOnly`, `RandomMask`, `LengthMatched`), followed by Math + OOD + Pass@k and scaling/multi-seed sweeps.
