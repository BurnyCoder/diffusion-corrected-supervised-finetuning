# Project Progress Log

**Last Updated:** 2026-12-10 22:08 CET  
**Current Phase:** Stage 1 — Literature Review, State-of-the-Art Review, Preregistration & Run Matrix (Pre-Results)  
**Overall Completion:** ~15% (Stage 0 complete; Stage 1 in progress; 0 training/eval runs started yet — strictly observing pre-results preregistration discipline)

---

## Completed
- **Stage 0 (Repo, Environment, Submodules & Caches):**
  - Initialized `uv` project (`pyproject.toml`, `.venv`, Python `3.12.13`) with PyTorch `2.11.0+cu128`, `transformers==4.57.0`, `trl==0.25.1`, `accelerate==1.11.0`, `peft==0.17.1`, `datasets==4.2.0`, `bitsandbytes==0.50.2`, `lm-eval==0.4.13`, `scipy==1.18.1`, `statsmodels==0.15.0`, `sympy==1.14.0`, `pylatexenc==2.11`.
  - Verified native GPU compute on **NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM, Blackwell `sm_120`, `bf16` + bidirectional SDPA)**.
  - Cloned pinned git submodules: `external/dllm @ ca176752fbce` (installed editable) and `external/finetuning-with-sampling @ b3af6462c3d9`.
  - Created public GitHub repo [`BurnyCoder/diffusion-corrected-supervised-finetuning`](https://github.com/BurnyCoder/diffusion-corrected-supervised-finetuning) and pushed initial commit `4cdd833`.
  - Created Hugging Face collection [`BurnyCoder/diffusion-corrected-supervised-finetuning-d-sft`](https://huggingface.co/collections/BurnyCoder/diffusion-corrected-supervised-finetuning-d-sft-6b1b1371b071574f0cba8752).
  - Verified exact packaged dataset sizes: `sci_train=1,800` (`1,575` MCQ + `225` balancing), `sci_test=600` (`525` MCQ + `75` balancing), `math_train=7,962`, `math_test=1,024`, `AMC=83`, `GSM8K=1,320`, `MATH-TTT=500`.
  - Recorded arXiv Terms of Use compliance in `.licenses/literature_search_arxiv_LICENSE.txt`.

## In Progress Now
- Completing Stage 1 (`reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, `README.md`, `AGENTS.md`), pushing to GitHub via PR **before any experimental results exist**, and running Adversarial Review #1 (`reports/reviews/review-01-preregistration.md`).

## Planned Next
- **Stage 2 (~4–5 hrs):** Implement modular `src/dsft/` package, live training/accuracy dashboard, full TDD unit/integration test suite (`tests/`), RTX 5070 8 GB VRAM pre-flight check, E2E smoke test, code review, and Adversarial Review #2.
- **Stage 3 (~8–12 hrs, First Main Run):** Collect `Qwen2.5-1.5B-Instruct` rollouts, train primary `0.5B` MDLM $D_\phi^{\text{Qwen}}$, run Chemistry $t_0$ Pareto sweep, evaluate `Base`, train/eval `Vanilla-SFT` & `D-SFT-Uniform` (seed 42), push to GitHub & Hugging Face.
- **Stages 4–8 (~4–5 days remaining within 1-week budget):** Remaining Chemistry D-SFT variants, matched Baselines & Controls (`MCMC`, `Prompt-Rewrite`, `KL-SFT`, `CrossModel OLMo-2-1B`, `InitOnly`, `RandomNoise`, `LengthMatched`), Math + OOD + Pass@k, scaling & multi-seed sweeps, single-command figure/paper regeneration, GitHub Pages UI, and final independent audit.

## Positive & Negative Results So Far
- *None yet — intentionally awaiting frozen preregistration merge before running any model evaluation or training.*
