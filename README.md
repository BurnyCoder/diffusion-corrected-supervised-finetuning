# Diffusion-Corrected Supervised Finetuning (D-SFT)

> **On-manifold text projection onto a base LLM's output distribution via discrete masked diffusion—replacing expensive sequential MCMC projection sampling ([Finetuning with Sampling, arXiv:2610.02140](https://arxiv.org/abs/2610.02140)) with an amortized text-diffusion meta-model inspired by activation-space SDEdit projection ([Generative Latent Prior, arXiv:2602.06964](https://arxiv.org/abs/2602.06964)).**

[![Repository](https://img.shields.io/badge/GitHub-BurnyCoder%2Fdsft-181717?logo=github)](https://github.com/BurnyCoder/diffusion-corrected-supervised-finetuning)
[![Live Dashboard](https://img.shields.io/badge/GitHub%20Pages-Interactive%20Explorer-14B8A6?logo=githubpages)](https://burnycoder.github.io/diffusion-corrected-supervised-finetuning/)
[![Hugging Face Collection](https://img.shields.io/badge/Hugging%20Face-Collection-FFD21E?logo=huggingface)](https://huggingface.co/collections/BurnyCoder/diffusion-corrected-supervised-finetuning-d-sft-6b1b1371b071574f0cba8752)
[![Preregistration](https://img.shields.io/badge/Status-Stage%203%20Running-0A7E8C)](reports/preregistration.md)

---

## 1. Plain-Language & Technical Overview

### In Plain Language (Layman Explanation)
When you fine-tune an AI model on textbook answers written by a much stronger, different AI (like GPT-5), the student model struggles because the teacher's phrasing feels completely foreign—so cramming those answers can make the student **forget general knowledge** it already knew. [*Finetuning with Sampling*](https://arxiv.org/abs/2610.02140) solved this by rewriting every training example into the student's own natural voice using a slow trial-and-error search (MCMC), requiring dozens to hundreds of re-generations per example.

Inspired by [*Generative Latent Prior (GLP)*](https://arxiv.org/abs/2602.06964), **D-SFT** tries a faster, reusable alternative:
1. First, we let the base LLM generate normal answers to practice prompts and train a small **text diffusion model** (a fill-in-the-blanks neural editor) to imitate the base model's natural writing distribution.
2. Next, we take each foreign expert training trace, **blank out** a chosen fraction ($t_0$) of its tokens, and ask the diffusion model to fill them back in—nudging the trace closer to the base model's natural voice in parallel without slow left-to-right trial-and-error.
3. Finally, we run standard **Supervised Finetuning (SFT)** on the diffusion-projected dataset and rigorously test whether this improves accuracy, preserves prior knowledge, beats mismatched-model controls, and saves compute compared to MCMC.

### In Technical Terms (Expert Summary)
Given a frozen base policy $p_{\text{base}}(y \mid x)$ (`Qwen/Qwen2.5-1.5B-Instruct`) and off-policy expert data $\{(x, y_{\text{expert}})\}$, *Finetuning with Sampling* targets Csiszár's information projection $p_{\mathcal{C}} = \arg\min_{\pi \in \mathcal{P}_{\mathcal{C}}} \mathrm{KL}(\pi \| p_{\text{base}}) \propto p_{\text{base}}(y \mid x)\mathbf{1}(y \in \mathcal{C})$ via sequential block-wise MCMC ($\mathbb{E}_{\text{cost}} \approx |\mathcal{D}|\frac{N_{\text{MCMC}} T^2}{4B}$ rollout tokens). **D-SFT** instead trains a compact conditional **Discrete Masked Diffusion Language Model** $D_\phi(y \mid x)$ (`Qwen/Qwen2.5-0.5B` adapted via `A2DQwen2LMHeadModel` from [`ZHZisZZ/dllm`](https://github.com/ZHZisZZ/dllm) with bidirectional attention, 1-token AR shift, and MDLM continuous-time $\frac{1}{t}$ ELBO + antithetic stratified timestep sampling) on strictly non-test base rollouts $y \sim p_{\text{base}}(\cdot \mid x)$. At projection time, we apply **Discrete SDEdit** (corrupting $y_{\text{expert}}$ to $t_0 \in (0,1)$ and denoising in $K$ parallel steps via `DreamSampler.infill()` or `ReMDM` remasking) across four cleanly separated operators (`D-SFT-Uniform`, `D-SFT-Surprisal`, `D-SFT-ReMDM`, `D-SFT-BoK`), then perform full-parameter `bf16` SFT via [`trl.SFTTrainer`](https://github.com/huggingface/trl).

---

## 2. Architecture & Data-Flow Diagram

```mermaid
flowchart LR
    subgraph A["Stage A: Base-Manifold Meta-Model Training (Amortized)"]
        PBase["Frozen Base LLM p_base<br/>(Qwen/Qwen2.5-1.5B-Instruct)"] -->|"Sample rollouts y ~ p_base(.|x)<br/>Train + Open Prompts<br/>(13-gram Verified 0% Test Leak)"| Corpus["Base Output Corpus D_base"]
        Corpus -->|"MDLM 1/t ELBO + AR Shift<br/>(A2DQwen2-0.5B via ZHZisZZ/dllm)"| Meta["Text Diffusion Meta-Model D_phi"]
    end

    subgraph B["Stage B: Discrete SDEdit Projection"]
        Expert["Off-Policy Expert Trace<br/>(x, y_expert)"] -->|"Mask fraction t_0 of response<br/>(Uniform / Top-t_0 Base Surprisal / ReMDM)"| Masked["Partially Masked Trace y_t0<br/>(Prompt x Strictly Frozen)"]
        Masked -->|"K-step Parallel Denoising<br/>DreamSampler.infill() / ReMDM"| Projected["Projected Trace y_diff<br/>(Higher log p_base, Preserved Meaning)"]
        Meta -.-> Projected
    end

    subgraph C["Stage C: Full-Parameter SFT & Rigorous Evaluation"]
        Projected -->|"Full-Param bf16 SFT<br/>(trl.SFTTrainer, completion_only_loss)"| Fine["Finetuned Policy p_theta"]
        Fine --> ID["In-Domain Accuracy<br/>SciKnowEval Chem L-3 (n=600)<br/>MATH L3-5 (n=1,024)"]
        Fine --> Prior["Prior Retention & OOD<br/>MMLU, GPQA-Diamond, GSM8K<br/>AMC (n=83), MATH-TTT (n=500)"]
        Fine --> Diag["Mechanistic Diagnostics<br/>Base Log-Prob, KL Drift, Pass@k<br/>t_0 Pareto, Scaling Law, FLOPs"]
    end
```

---

## 3. Highlights, Novelty & Prior Literature Built Upon

- **Novelty:** First systematic empirical & causal test of training a discrete masked diffusion meta-model directly on a frozen LLM's output distribution to perform SDEdit-style on-manifold data projection for SFT, benchmarked apples-to-apples against matched MCMC projection sampling and an identical-init cross-model diffusion control (`OLMo-2-0425-1B-Instruct`).
- **Status:** **Pre-results preregistered phase.** Hypotheses **H1–H5** and explicit falsification criteria are frozen in [reports/preregistration.md](reports/preregistration.md) before any model training or evaluation has run. Both positive and negative results will be populated strictly by script (`regenerate_all.py`) from raw `results/` files once experiments run.
- **Direct Upstream Foundations & Codebases:**
  - *Finetuning with Sampling* — [Karan, Chen, & Du (2026), arXiv:2610.02140](https://arxiv.org/abs/2610.02140) | Pinned subrepo [`aakaran/finetuning-with-sampling @ b3af6462c3d9`](https://github.com/aakaran/finetuning-with-sampling)
  - *Generative Latent Prior (GLP)* — [Luo et al. (2026), arXiv:2602.06964](https://arxiv.org/abs/2602.06964) | [`g-luo/generative_latent_prior`](https://github.com/g-luo/generative_latent_prior)
  - *dLLM Unified Framework* — Pinned subrepo [`ZHZisZZ/dllm @ ca176752fbce`](https://github.com/ZHZisZZ/dllm) (`A2DQwen2`, `MDLMTrainer`, `DreamTrainer`, `DreamSampler.infill`)
  - *MDLM* — [Sahoo et al. (NeurIPS 2024), arXiv:2406.07524](https://arxiv.org/abs/2406.07524) | [`kuleshov-group/mdlm`](https://github.com/kuleshov-group/mdlm)
  - *ReMDM* — [Wang et al. (ICLR 2025), arXiv:2503.00307](https://arxiv.org/abs/2503.00307) | [`kuleshov-group/remdm`](https://github.com/kuleshov-group/remdm)
  - *DiffuLLaMA* ([Gong et al., ICLR 2025, arXiv:2410.17891](https://arxiv.org/abs/2410.17891)), *LLaDA* ([Nie et al., 2025, arXiv:2502.09992](https://arxiv.org/abs/2502.09992)), *Dream 7B* ([Ye et al., 2025, arXiv:2508.15487](https://arxiv.org/abs/2508.15487)), *SDEdit* ([Meng et al., ICLR 2022, arXiv:2108.01073](https://arxiv.org/abs/2108.01073)), *RL's Razor* ([Shenfeld et al., 2025, arXiv:2509.04259](https://arxiv.org/abs/2509.04259)), *DFT* ([Wu et al., ICLR 2026, arXiv:2508.05629](https://arxiv.org/abs/2508.05629)), and [`EleutherAI/lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness).

---

## 4. Planned Experimental Matrix (Summary)

Full details live in [reports/planned-runs.md](reports/planned-runs.md) and [reports/preregistration.md](reports/preregistration.md).

| Category | Condition | Exact Difference | Primary Role |
| :--- | :--- | :--- | :--- |
| **Baseline** | `Base` | Frozen `Qwen/Qwen2.5-1.5B-Instruct` | Untrained reference & prior-capability ceiling |
| **Baseline** | `Vanilla-SFT` | Full-param SFT on raw off-policy expert traces | Primary off-policy SFT baseline |
| **Baseline** | `Prompt-Rewrite-SFT (k=0)` | Single-pass conditioned AR rewrite by $p_{\text{base}}$ | 0th-order rewrite baseline (`arXiv:2610.02140`) |
| **Baseline** | `MCMC-Sampling-SFT` | Matched block-wise MCMC projection on `Qwen2.5-1.5B-Instruct` | Primary SoTA projection baseline (`arXiv:2610.02140`) |
| **Baseline** | `KL-Regularized-SFT` | Raw SFT $+\,\beta\,\mathrm{KL}(p_\theta \| p_{\text{base}})$ | Tests data projection vs. loss-level KL penalty |
| **Main (Ours)** | `D-SFT-Uniform` | Uniform $t_0$ masking + `DreamSampler.infill()` ($D_\phi^{\text{Qwen}}$) | Pure discrete analogue of GLP's `sample_on_manifold` |
| **Main (Ours)** | `D-SFT-Surprisal` | Top-$t_0$ base-surprisal masking + `DreamSampler.infill()` | Targets off-manifold tokens using 1-pass $p_{\text{base}}$ |
| **Main (Ours)** | `D-SFT-ReMDM` | ReMDM confidence-loop remasking over $D_\phi^{\text{Qwen}}$ | Zero calls to $p_{\text{base}}$ at transform time |
| **Main (Ours)** | `D-SFT-BoK` | Parallel Best-of-$K$ ($K=4$) answer-verified max-$\bar{\ell}_{\text{base}}$ | Approximates exact $p_{\mathcal{C}}$; strictly separated from unfiltered |
| **Control** | `Control-CrossModel-Diff` | Identical `0.5B` init trained on `OLMo-2-0425-1B-Instruct` rollouts | Causal test of base-model specificity (**H3**) |
| **Control** | `Control-InitOnly-Diff` | 0-step untrained `A2DQwen2-0.5B` denoiser | Tests necessity of base rollout training (**H3**) |
| **Control** | `Control-RandomMask-Noise` | Random token corruption at matched edit rate | Rules out generic data-augmentation noise (**H3**) |
| **Control** | `Control-LengthMatched` | Length-matched raw trace control | Rules out trace-length confounding |
| **Ablation** | Scaling, $t_0$ & Multi-Seed | $D_\phi$ checkpoints (10/25/50/100%), 1.5B denoiser, Dream CART, $t_0 \in \{0.15..0.70\}$, 3 seeds, LR/epoch sweep | Scaling Law (**H5**), SDEdit Pareto frontier & statistical CIs |

---

## 5. Evaluation Scores Table *(Auto-Regenerated From `results/`)*

*Generated strictly from raw files in `results/` via `uv run python -m dsft.analysis.regenerate_all` ([reports/generated/tables.md](reports/generated/tables.md), interactive charts at [GitHub Pages](https://burnycoder.github.io/diffusion-corrected-supervised-finetuning/)).*

| Run | Domain | n | Accuracy (%) | 95% CI (%) | Decontam Acc (%) | Prior Retention (%) | KL / tok |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| `E00-base` | chemistry | 600 | 22.00 | [18.67, 25.50] | 22.26 | 52.55 | 0.0000 |

*(Main D-SFT models are currently training first per our Stage 3 execution order, followed by trained baselines and causal controls.)*

---

## 6. Features & Technologies

- **Core Stack:** Python 3.12 (`uv` + local `.venv`), PyTorch `2.11.0+cu128` (Blackwell `sm_120` `bf16` + SDPA), `transformers==4.57.0`, `trl==0.25.1`, `accelerate==1.11.0`, `peft==0.17.1`, `bitsandbytes==0.50.2`, `lm-eval==0.4.13`, `scipy`, `statsmodels`, `sympy`, `pylatexenc`.
- **Pinned Upstream Submodules:** `external/dllm @ ca176752fbce` and `external/finetuning-with-sampling @ b3af6462c3d9`.
- **Reproducibility & Monitoring:** Automated 13-gram train/test decontamination checks, resumable training/rollout/MCMC checkpoints, untruncated real-time timestamped logging (`logs/`), live FastAPI training & accuracy dashboard, static interactive Plotly.js GitHub Pages explorer (`docs/index.html`), and single-command regeneration of all tables, figures, and paper macros.

---

## 7. Installation & Setup

```bash
# 1. Clone with pinned submodules
git clone --recursive https://github.com/BurnyCoder/diffusion-corrected-supervised-finetuning.git
cd diffusion-corrected-supervised-finetuning

# 2. Configure local cache & data paths (edit paths if not on Windows D:\AI)
cp .env.example .env

# 3. Install dependencies with uv into local .venv (CUDA 12.8 PyTorch + scientific stack)
uv sync
uv pip install -e external/dllm --no-deps

# 4. Run full test suite (available after Stage 2 merge)
uv run pytest
```

---

## 8. Reports & Documentation Index

- [Literature Review](reports/literature-review.md) — Comprehensive survey with verified citations, equations, and layman/expert glossary.
- [State-of-the-Art Review](reports/state-of-the-art-review.md) — Empirical & codebase comparison of text diffusion and on-policy SFT methods.
- [Preregistration](reports/preregistration.md) — Frozen hypotheses **H1–H5**, metrics, statistical tests, and explicit falsification criteria.
- [Planned Runs Matrix](reports/planned-runs.md) — Complete matrix of rollout, diffusion, projection, SFT, control, and ablation runs.
- [Living Plan](reports/plan.md) & [Progress Log](reports/progress.md) — Current status, timings, and roadmap.
- [Adversarial Reviews](reports/reviews/) — Independent NeurIPS-style self-reviews at each project milestone.

---

## 9. Roadmap / To-Do

- [x] Stage 0: Environment (`uv`, PyTorch CUDA 12.8 Blackwell `sm_120`), pinned submodules, GitHub repo & Hugging Face collection.
- [x] Stage 1: Literature review, SoTA review, preregistration, and run matrix pushed pre-results.
- [ ] Stage 1b: Adversarial Review #1 (`reports/reviews/review-01-preregistration.md`) & pre-code audit.
- [ ] Stage 2: Modular `src/dsft/` implementation, live dashboard, TDD tests, VRAM pre-flight check, E2E smoke test & Adversarial Review #2.
- [ ] Stage 3: First 12h Main Chemistry run (`Base`, `Vanilla-SFT`, $D_\phi^{\text{Qwen}}$, `D-SFT-Uniform`), GitHub/HF push & Adversarial Review #3.
- [ ] Stage 4–5: Chemistry variants (`Surprisal`, `ReMDM`, `BoK`), matched baselines (`Prompt-Rewrite`, `MCMC`, `KL-SFT`), and causal controls (`CrossModel OLMo-2-1B`, `InitOnly`, `RandomMask`, `LengthMatched`).
- [ ] Stage 6: MATH L3–5 + OOD (`AMC`, `GSM8K`, `MATH-TTT`) + Pass@k curves.
- [ ] Stage 7: GLP-style scaling ablations, $t_0$ Pareto sweep, multi-seed ($\ge 3$) & hyperparameter sensitivity sweeps.
- [ ] Stage 8: Single-command `regenerate_all.py`, `reports/paper.pdf`, X/Twitter & NeurIPS poster diagrams, interactive GitHub Pages dashboard, and final audit.
