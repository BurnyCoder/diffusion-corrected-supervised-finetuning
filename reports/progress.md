# Project Progress Log

**Last Updated:** 2026-12-11 13:17 CET  
**Current Phase:** **Paused for Today (Clean Checkpoint After Stage 3.3)** — Primary Diffusion Meta-Model **`D01-mdlm-qwen-chem`** trained (`eval_ppl=9.38`, `51m 18s`), uploaded to Hugging Face ([`BurnyCoder/dsft-D01-mdlm-qwen-chem`](https://huggingface.co/BurnyCoder/dsft-D01-mdlm-qwen-chem)), preliminary `n=32` SDEdit diagnostic logged, all visuals/README/reports regenerated & pushed; remaining experiments cleanly postponed to next session.  
**Overall Completion:** ~44% of total project (Stages 0–2 = 100%; Stage 3 = 70% with `E00-base`, `R01a+R01b`, `D01`, HF upload, and pre-sweep diagnostic done; ~56% remaining across SDEdit refinement, Main D-SFT, trained baselines, causal controls, MATH+OOD, ablations, and final paper)

---

## Completed
- **Stage 0 (Setup & Caches — Done):** `uv` Python 3.12 `.venv` (`torch 2.11.0+cu128`, RTX 5070 Blackwell `sm_120` verified), pinned submodules (`external/dllm @ ca176752fbce`, `external/finetuning-with-sampling @ b3af6462c3d9`), public GitHub repo + GitHub Pages (`https://burnycoder.github.io/diffusion-corrected-supervised-finetuning/`), Hugging Face collection (`BurnyCoder/diffusion-corrected-supervised-finetuning-d-sft-6b1b1371b071574f0cba8752`), `D:\AI\hf_cache` & `D:\AI\diffusion-corrected-supervised-finetuning`.
- **Stage 1 (Literature, SoTA, Preregistration — Done, PR #1 & #2):** `reports/literature-review.md`, `reports/state-of-the-art-review.md`, frozen `reports/preregistration.md` + Addendum 1.1, `reports/planned-runs.md`, Adversarial Review #1.
- **Stage 2 (Modular Codebase, Dashboard, TDD & Hardware Profiling — Done, PR #3–#6 & #8):** Complete `src/dsft/` package, 22/22 passing `pytest` tests, live local dashboard (`http://127.0.0.1:8787`), static GitHub Pages explorer (`docs/index.html`), exact chunked `lm_head` CE (6.05× faster `2.75–3.02 GB` VRAM `0.5B` MDLM; `0.81s/ex` full-param `1.5B` SFT), chunked log-prob scoring (`0.2 GB`), exact chunked MDLM `NLLMetric`/`PPLMetric` & `prediction_step` parity (`PR #8`), Adversarial Review #2.
- **Stage 3.1 — `E00-base` (Non-Trained Anchor, `Qwen/Qwen2.5-1.5B-Instruct`, PR #7):**
  - Chemistry L-3 (`n=600`): **`22.00%`** (`95% CI: [18.67%, 25.50%]`; strictly decontaminated `n=593`: **`22.26%`**; MCQ `24.76%`, balancing `2.67%`; mean length `518.6` tok; KL `0.0000`).
  - Prior Retention (`n=2,312`): **`52.55%`** mean (`MMLU` stratified 1,140: **`61.67% ± 1.36%`**, `ARC-Challenge` full 1,172: **`43.43% ± 1.45%`**).
- **Stage 3.2 — Base Rollout Corpus (`R01a` + `R01b`, Complete):**
  - **`R01a-qwen-chem`:** `3,586` rollouts (`1,793` decontaminated Chemistry train prompts × 2; 7 exact duplicates stripped), **`1,806,925` response tokens** (`mean=503.9`, `0` empty), `3h 27m`.
  - **`R01b-qwen-open`:** `1,800` rollouts (`1,800` 13-gram-decontaminated GSM8K-train + Alpaca prompts × 1, `0` leaked), **`372,349` response tokens** (`mean=206.9`, `0` empty), `55m`.
  - **Combined `R01` corpus:** **`5,386` traces / `2,179,274` response tokens**.
- **Stage 3.3 — Primary Diffusion Meta-Model `D01-mdlm-qwen-chem` (Trained, Diagnostics Active):**
  - Trained `A2DQwen2-0.5B` (`Qwen/Qwen2.5-0.5B` init, full-param `bf16`, `StratifiedMDLMTrainer`, `lr=5e-5`, 3 epochs / 480 steps, `eff_bs=32`, `max_len=1536`, peak **`3.02 GB`** VRAM, `51m 18s`).
  - **Positive result:** Monotonic prompt-disjoint validation ELBO convergence (`eval_ppl`: `16.19` @ step 100 → `12.33` @ 200 → `10.43` @ 300 → `9.56` @ 400 → **`9.38`** @ 480; `train_nll=2.228` vs `eval_nll=2.238`, zero overfitting). Scaling milestones `pct_010`, `pct_025`, `pct_050`, `final` saved.
  - **Important negative / diagnostic finding (`n=32` pre-sweep check):** Under default `temperature=0.6`, `steps=32`, and i.i.d. single-token masking at `t0=0.30`, `D01` yielded **negative** $\Delta\bar{\ell}_{\text{base}}$ (`-0.449` uniform, `-0.658` surprisal; `R_pres = 87.5%` vs `93.8%` raw), with qualitative subword splicing (`"   preting"`) and adjacent token repetition (`"need need"`, `"on on"`).

## Running Now
- **None (all background GPU and server tasks stopped cleanly for today per user request).**

## Waiting Policy
- **Not waiting (0s)** — wrapped up cleanly for today; all subsequent runs are postponed to future sessions and resumable from disk/Hugging Face.

## Planned Next (Postponed to Future Sessions — Main Ours FIRST, Then Trained Baselines & Controls)
1. **Finish Stage 3 (~3–5h remaining):** Run 9-condition discriminating SDEdit ablation (`T=0.0` vs `0.6`, `steps=64`, `alg=entropy`, contiguous span/suffix/full masks, `ReMDM`, and if needed `D01b` initialized from `Qwen2.5-0.5B-Instruct` for 10 epochs at `lr=1e-4`) → Chemistry SDEdit `t0` Pareto sweep (`T01`/`T02`) → train & eval **Main (Ours) `S02-chem-dsft-uniform`** FIRST → push GitHub & HF + Adversarial Review #3.
2. **Stage 4 (~5–6h):** Remaining Main Chemistry variants (`S03-dsft-surprisal`, `S04-dsft-remdm`, `S04b-dsft-reasoning-only`, `S05-dsft-bok`).
3. **Stage 5 (~18–24h):** Trained Baselines (`S01-vanilla`, `S06-prompt-rewrite k=0`, `S07-mcmc` with `block_num=58`, `S08-kl-sft`) + Causal Controls (`D02` on `OLMo-2-1B` → `S09-ctrl-crossmodel`, `S10-ctrl-initonly`, `S11-ctrl-random`, `S12-ctrl-lenmatched`).
4. **Stage 6 (~24–36h):** MATH L3–5 (`7,962/1,024`) + OOD (`AMC`, `GSM8K`, `MATH-TTT`) + Pass@k (`k=1..32`).
5. **Stage 7 (~20–30h):** GLP-style scaling ablations (`D01` 10/25/50/100%, `D04` 1.5B, `D03` Dream CART), `t0` SFT Pareto sweep, 3-seed & LR/epoch sensitivity.
6. **Stage 8 (~6–8h):** Single-command `regenerate_all`, `reports/paper.pdf`, X/Twitter & NeurIPS poster diagrams, final GitHub Pages polish, final audit.
