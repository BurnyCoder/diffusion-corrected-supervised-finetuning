# Living Research Plan: Diffusion-Corrected Supervised Finetuning (D-SFT)

**Last Updated:** 2026-12-10  
**Status:** Stage 1 (Literature Review, SoTA Review, Preregistration, Run Matrix)

---

## 1. Scientific Goal

Investigate whether replacing the expensive sequential MCMC projection sampling of *Finetuning with Sampling* ([arXiv:2610.02140](https://arxiv.org/abs/2610.02140)) with **Discrete SDEdit on-manifold projection** using a compact discrete masked diffusion meta-model trained on the base LLM's output distribution—inspired by *Generative Latent Prior* ([arXiv:2602.06964](https://arxiv.org/abs/2602.06964))—improves Supervised Finetuning (SFT) accuracy and prior-capability retention while amortizing transformation compute.

## 2. Architecture & Reuse Strategy

- **Base LLM ($p_{\text{base}}$):** `Qwen/Qwen2.5-1.5B-Instruct` (full-parameter `bf16` SFT via `trl.SFTTrainer(completion_only_loss=True)`).
- **Cross-Model Control Donor ($p_{\text{other}}$):** `allenai/OLMo-2-0425-1B-Instruct` (matched prompts, identical `0.5B` diffusion init and training budget).
- **Diffusion Meta-Model ($D_\phi$):** `Qwen/Qwen2.5-0.5B` converted via pinned `external/dllm @ ca176752fbce` (`A2DQwen2LMHeadModel`), trained with `StratifiedMDLMTrainer` (thin subclass of `dllm.core.trainers.MDLMTrainer` adding `kuleshov-group/mdlm`'s antithetic `_sample_t` and live dashboard telemetry).
- **Projection Operators:**
  1. `D-SFT-Uniform` — random masking of fraction $t_0$ of response tokens + `DreamSampler.infill()`.
  2. `D-SFT-Surprisal` — top-$t_0$ base-surprisal ($-\log p_{\text{base}}(y_i \mid x, y_{<i})$) token masking + `DreamSampler.infill()`.
  3. `D-SFT-ReMDM` — `kuleshov-group/remdm` confidence-loop remasking over `A2DQwen2` logits (zero base calls at transform time).
  4. `D-SFT-BoK` — parallel Best-of-$K$ ($K=4$) answer-verified selection maximizing $\bar{\ell}_{\text{base}}(\tilde{y} \mid x)$.
- **Benchmarks & Graders:** Cloned verbatim from pinned `external/finetuning-with-sampling @ b3af6462c3d9` (Chemistry L-3 `1,800/600`, MATH L3–5 `7,962/1,024`, OOD `AMC=83`, `GSM8K=1,320`, `MATH-TTT=500`) + `lm_eval` (`MMLU`, `GPQA-Diamond`, `GSM8K`).

## 3. Staged Milestones & Checkpoints

- [x] **Stage 0:** `uv` environment (PyTorch `2.11.0+cu128`, RTX 5070 Blackwell `sm_120` verified), pinned submodules (`external/dllm`, `external/finetuning-with-sampling`), GitHub repo, Hugging Face collection, `.licenses/literature_search_arxiv_LICENSE.txt`.
- [ ] **Stage 1:** Literature review, SoTA review, preregistration, run matrix, detailed pre-results `README.md`, pushed to GitHub BEFORE results + Adversarial Review #1.
- [ ] **Stage 2:** Modular `src/dsft/` package with manual local/global comments, live training/accuracy web dashboard, full TDD `tests/` suite, VRAM pre-flight benchmark, E2E smoke test + log inspection, code review, pushed via PR + Adversarial Review #2.
- [ ] **Stage 3:** First 12h Main Run (Chemistry): base rollouts $\mathcal{D}_{\text{base}}^{\text{Qwen}}$ (0% leakage), train $D_\phi^{\text{Qwen}}$ (`D01`), $t_0$ Pareto sweep, evaluate `Base`, train/eval `Vanilla-SFT` + Main `D-SFT-Uniform` (seed 42), push to GitHub & HF + Adversarial Review #3.
- [ ] **Stage 4:** Remaining Chemistry Main variants (`D-SFT-Surprisal`, `D-SFT-ReMDM`, `D-SFT-BoK`), push after each train & eval + Adversarial Review #4.
- [ ] **Stage 5:** Matched Chemistry Baselines (`Prompt-Rewrite k=0`, `MCMC-Sampling-SFT`, `KL-Regularized-SFT`) & Causal Controls (`CrossModel OLMo-2-1B`, `InitOnly`, `RandomMask`, `LengthMatched`), push after each train & eval + Adversarial Review #5.
- [ ] **Stage 6:** Math benchmark (`7,962/1,024`) + OOD (`AMC`, `GSM8K`, `MATH-TTT`) + Pass@k ($k=1..32$) across Base, Vanilla, Prompt-Rewrite, MCMC, top D-SFT, and Cross-Model Control, push after each run.
- [ ] **Stage 7:** GLP-style scaling ablations (10/25/50/100% checkpoints, 1.5B denoiser, Dream CART), $t_0$ SFT Pareto sweep, multi-seed ($\ge 3$ seeds) & LR/epoch sensitivity sweeps + Adversarial Review #6.
- [ ] **Stage 8:** Single-command `regenerate_all.py` (zero hand-typed numbers!), `reports/paper.pdf`, X/Twitter & NeurIPS poster diagrams, `reports/summary.md`, `reports/experiments/`, interactive GitHub Pages dashboard, final independent audit.
