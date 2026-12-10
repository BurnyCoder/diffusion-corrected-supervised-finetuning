# Project Progress Log

**Last Updated:** 2026-12-10 23:27 CET  
**Current Phase:** Completing Stage 2 → Entering Stage 3 (First Main Run: Non-trained `Base` eval + Diffusion Meta-Model $D_\phi^{\text{Qwen}}$ + Main `D-SFT` FIRST, before trained baselines)  
**Overall Completion:** ~30% (Stages 0, 1, and 2 complete and verified with 22/22 passing tests + RTX 5070 hardware profiling; GPU experiments starting next)

---

## Completed
- **Stage 0:** `uv` environment (`torch 2.11.0+cu128`, `transformers==4.57.0`, `trl==0.25.1`, `lm-eval==0.4.13`, `hf-xet==1.8.2`), pinned submodules (`external/dllm @ ca176752fbce`, `external/finetuning-with-sampling @ b3af6462c3d9`), GitHub repo, Hugging Face collection.
- **Stage 1:** Literature review, SoTA review, frozen pre-results preregistration + Addendum 1.1 (`PR #1`, `PR #2`), Adversarial Review #1.
- **Stage 2:** Complete modular `src/dsft/` package (`PR #3`, `PR #4`, `PR #5`), live FastAPI/Plotly training & accuracy dashboard, static GitHub Pages explorer (`docs/index.html`), documentation (`docs/{architecture,methodology}.md`), 22/22 passing TDD tests, RTX 5070 hardware profiling + **exact chunked `lm_head` CE** (`A2DQwen2-0.5B`: `2.75 GB` VRAM at `0.71s/step`; `Qwen2.5-1.5B-Instruct`: `0.81s/example`), and Adversarial Review #2.

## Next (Stage 3 — First 12h Main Run, Main Ours FIRST)
1. Evaluate non-trained `Base` (`Qwen/Qwen2.5-1.5B-Instruct`) on Chemistry test (`n=600`) + Prior-Capability Retention (`MMLU`, `GPQA-Diamond`, `GSM8K`) and push results.
2. Sample strictly decontaminated base rollouts $\mathcal{D}_{\text{base}}^{\text{Qwen}}$ (`R01`: Chemistry train 1,793 decontaminated prompts + deduplicated open auxiliary prompts).
3. Train primary compact diffusion meta-model $D_\phi^{\text{Qwen}}$ (`D01`: `A2DQwen2-0.5B` full-param `bf16` MDLM, saving 10/25/50/100% milestones) and push to GitHub + Hugging Face collection.
4. Run Chemistry Discrete SDEdit Pareto sweep ($t_0 \in \{0.15, 0.30, 0.50, 0.70\}$) for `D-SFT-Uniform` & `D-SFT-Surprisal` on training set; select $t_0^*$ strictly on training diagnostics (no test peeking!).
5. Train & evaluate **Main (Ours)** `S02-chem-dsft-uniform` (seed 42) FIRST, push checkpoints/results/reports/README to GitHub & Hugging Face collection, and run Adversarial Review #3.
6. Proceed to remaining Main variants (`S03`–`S05`), THEN trained baselines (`Vanilla-SFT`, `Prompt-Rewrite`, `MCMC`, `KL-SFT`) and causal controls (`CrossModel OLMo-2-1B`, `InitOnly`, `RandomMask`, `LengthMatched`), followed by Math + OOD + Pass@k and scaling/multi-seed sweeps.
