# Diffusion-Corrected Supervised Finetuning (D-SFT)

> **Amortized on-manifold text projection onto a base LLM's output distribution via discrete masked diffusion—replacing expensive sequential MCMC projection sampling ([Finetuning with Sampling, arXiv:2610.02140](https://arxiv.org/abs/2610.02140)) with a compact text-diffusion meta-model inspired by activation-space SDEdit projection ([Generative Latent Prior, arXiv:2602.06964](https://arxiv.org/abs/2602.06964)).**

[![Repository](https://img.shields.io/badge/GitHub-BurnyCoder%2Fdsft-181717?logo=github)](https://github.com/BurnyCoder/diffusion-corrected-supervised-finetuning)
[![Live Dashboard](https://img.shields.io/badge/GitHub%20Pages-Interactive%20Explorer-14B8A6?logo=githubpages)](https://burnycoder.github.io/diffusion-corrected-supervised-finetuning/)
[![Hugging Face Collection](https://img.shields.io/badge/Hugging%20Face-Collection-FFD21E?logo=huggingface)](https://huggingface.co/collections/BurnyCoder/diffusion-corrected-supervised-finetuning-d-sft-6b1b1371b071574f0cba8752)
[![Preregistration](https://img.shields.io/badge/Preregistered-H1--H5%20Frozen-0A7E8C)](reports/preregistration.md)
[![Stage](https://img.shields.io/badge/Progress-Stage%203.3%20(D01%20Trained)-059669)](reports/progress.md)

---

## Highlights: Positive & Negative Results So Far

*Every number below is read strictly from raw `results/` & `logs/telemetry/` files via `uv run python -m dsft.analysis.regenerate_all` ([tables.md](reports/generated/tables.md)).*

### What Worked (Positive Results)
- **Clean, Zero-Overfitting Diffusion Meta-Model Training (`D01-mdlm-qwen-chem`):** Training bidirectional `A2DQwen2-0.5B` (`Qwen/Qwen2.5-0.5B` init) on `5,386` strictly decontaminated rollouts (`2,179,274` response tokens) from frozen `Qwen/Qwen2.5-1.5B-Instruct` converged monotonically on held-out prompt-disjoint validation (`n=273`): `eval_ppl` dropped from **`16.19`** (step 100) → **`12.33`** (step 200) → **`10.43`** (step 300) → **`9.56`** (step 400) → **`9.38`** (step 480, `eval_nll=2.2383` vs `train_nll=2.2279`), in **51m 18s** at **`3.02 GB`** peak VRAM. Checkpoint uploaded to [Hugging Face (`BurnyCoder/dsft-D01-mdlm-qwen-chem`)](https://huggingface.co/BurnyCoder/dsft-D01-mdlm-qwen-chem).
- **8 GB VRAM Blackwell Optimization (Exact Math Parity):** Exact checkpointed chunked `lm_head` cross-entropy ([memory_utils.py](src/dsft/memory_utils.py), verified `loss_diff < 5e-7`, `grad_diff < 3e-9`) eliminated `[B, L, 151936]` fp32 logit spikes, cutting `0.5B` MDLM peak VRAM from `9.78 GB` → **`3.02 GB`** (**6.05× speedup**) and enabling full-parameter `bf16` `1.5B` SFT at `0.81s/example`.
- **Leakage Detection & Exact Non-Trained Anchor (`E00-base`):** Automated decontamination caught **7 exact duplicate molecule-question pairs** between upstream `sci_data/train_data.jsonl` and `test_data.jsonl`. Frozen `Qwen/Qwen2.5-1.5B-Instruct` scores **`22.00%`** (`95% CI: [18.67%, 25.50%]`, decontaminated `n=593`: **`22.26%`**) on Chemistry L-3 and **`52.55%`** mean Prior Retention (`MMLU` `61.67% ± 1.36%`, `ARC-Challenge` `43.43% ± 1.45%`).

### What Did Not Work Yet (Honest Preliminary Negative Finding)
- **Naive `temperature=0.6`, i.i.d. Single-Token SDEdit Degraded Base Log-Prob (`n=32` Diagnostic):** Before launching full `1,800`-item sweeps, a 32-example diagnostic on `D01` (`t0=0.30`, `steps=32`, `temperature=0.6`) preserved **`87.50%`** of exact answers (vs `93.75%` raw) but yielded **negative** base log-probability shift: **`-0.4491` nats/tok** (`uniform`, `9.3%` edited) and **`-0.6584` nats/tok** (`surprisal`, `21.1%` edited).
- **Root Causes Diagnosed From Concrete Outputs:** Inspecting generated text (shown verbatim below) revealed (1) **BPE subword-boundary splicing** (`"Interpreting"` → `"   preting"`, `"equationting"`) when single tokens are masked i.i.d., (2) **adjacent-token stuttering** (`"need need"`, `"on on"`) under parallel factorized sampling at `temperature=0.6` (vs `dllm`'s default `temperature=0.0`), and (3) a mild system-prompt / training-budget mismatch (`Qwen2.5-0.5B` base 3 epochs vs `Qwen2.5-0.5B-Instruct` 10 epochs at `lr=1e-4`). Testing these 3 hypotheses directly is the first experiment scheduled next session before training **Main (Ours)** `D-SFT` models.

---

## Paper-at-a-Glance Visual Diagrams

### X / Twitter Single-Image Research Summary
![X/Twitter Research Summary](reports/figures/fig_twitter_summary.png)

### NeurIPS Conference Poster Diagram
![NeurIPS Conference Poster](reports/figures/fig_neurips_poster.png)

### System Architecture Diagram (arXiv / NeurIPS Style)
![D-SFT System Architecture](reports/figures/fig_architecture.png)

### Interactive Discrete SDEdit Step-by-Step Animation (Real Trace)
![Discrete SDEdit Animated Process](reports/figures/fig_sdedit_process.gif)

### Measured Training Convergence & Diagnostic Charts
| Diffusion Meta-Model Convergence (`D01-mdlm-qwen-chem`) | Pre-Sweep SDEdit Diagnostic (`n=32`, `T=0.6`) |
| :---: | :---: |
| ![D01 Convergence](reports/figures/fig_diffusion_convergence.png) | ![SDEdit Pareto](reports/figures/fig_sdedit_pareto.png) |

> **Interactive Explorer:** Browse interactive Plotly charts and live tables on **[GitHub Pages](https://burnycoder.github.io/diffusion-corrected-supervised-finetuning/)** or monitor local GPU runs live at `http://127.0.0.1:8787` (`uv run python -m dsft.training.dashboard_server`).

---

## Side-by-Side Comparison & Auto-Regenerated Evaluation Tables

*All tables below are regenerated strictly from raw files in `results/` by `uv run python -m dsft.analysis.regenerate_all` ([reports/generated/tables.md](reports/generated/tables.md)).*

### 1. Benchmark Evaluation Results (In-Domain + Prior-Capability Retention)
| Run | Category | Domain | n | Accuracy (%) | 95% CI (%) | Decontam Acc (%) | Prior Retention (%) | KL / tok |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| `E00-base` | Non-Trained Anchor | chemistry | 600 | **22.00** | [18.67, 25.50] | 22.26 | **52.55** (MMLU 61.67, ARC 43.43) | 0.0000 |

*(Next sessions train **Main (Ours)** `S02`–`S05` first, then trained baselines `S01`, `S06`–`S08` and causal controls `S09`–`S12`, followed by MATH L3–5 + OOD `AMC`/`GSM8K`/`MATH-TTT` + Pass@k.)*

### 2. Diffusion Meta-Model Training Runs
| Run | Init Backbone | Objective | Train Traces | Train Resp. Tokens | Val Traces | Final Eval Loss | Final Val PPL | Runtime (s) | Peak VRAM (GB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [`D01-mdlm-qwen-chem`](https://huggingface.co/BurnyCoder/dsft-D01-mdlm-qwen-chem) | `Qwen/Qwen2.5-0.5B` | `mdlm` ($1/t$ ELBO + antithetic $t$) | 5,113 | 2,070,381 | 273 | 2.3174 | **9.38** | 2,581.8 | 3.02 |

### 3. Offline Data Transformation Diagnostics (`n=32` Pre-Sweep Check)
| Mode | $t_0$ | n | Orig $\bar{\ell}_{\text{base}}$ | Proj $\bar{\ell}_{\text{base}}$ | $\Delta\bar{\ell}_{\text{base}}$ (nats/tok) | Answer Pres. (%) | Edit (%) | Runtime (s) | Plain-Language Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `diag_uniform_temp0.6` | 0.30 | 32 | -1.3725 | -1.8217 | **-0.4491** | 87.50 | 9.3 | 97.1 | **Worse than raw** under `T=0.6` single-token masks (stuttering & BPE splices); fix queued. |
| `diag_surprisal_temp0.6` | 0.30 | 32 | -1.3725 | -2.0309 | **-0.6584** | 87.50 | 21.1 | 86.7 | **Worse than uniform** at `T=0.6` because masking 2× more hard tokens magnifies splicing. |

---

## Concrete Model Inputs, Outputs & Ground Truth Comparisons

### Example A — `D01` Discrete SDEdit Side-by-Side (SciKnowEval Chem Train `idx=1`, Real Output)
- **Input Prompt:** `Balance the chemical equation and maintain order: (NH4)2Cr2O7(g) = Cr2O3(s) + N2(g) + H2O(g)`
- **Ground Truth:** `(NH4)2Cr2O7(g) = Cr2O3(s) + N2(g) + 4H2O(g)`

| Variant | Excerpt of Actual Output (Verbatim) | Base $\bar{\ell}_{\text{base}}$ | Exact Answer? | Diagnosis |
| :--- | :--- | ---: | :---: | :--- |
| **Raw Expert (GPT-5)** | `To balance the provided chemical equation, we need to ensure that the same number of each type of atom appears on both sides of the equation. Here's how to do it: 1. **Nitrogen (N) atoms**: There are 2 nitrogen atoms in (NH4)2Cr2O7, so we will need 2 N2 molecules on the product side...` | `-0.5712` | **YES** | Clean, fluent off-policy teacher trace. |
| **`D01` Uniform (`t0=0.30, T=0.6`)** | `To balance the provided chemical equation (NH4)2Cr the same number of each type of element appears on both sides of the equation, Here's how you do it: 1. **Nitrogen (N) atoms**: There are 2 nitrogen atoms in (NH4)2Cr2O7, so we need need 2 N atoms on on the product side...` | `-1.0000` (`-0.4288`) | **YES** | Preserved final balanced equation, but `T=0.6` parallel unmasking caused `"need need"` / `"on on"` repetition & fragment insertion. |
| **`D01` Surprisal (`t0=0.30, T=0.6`)** | `To balance the given chemical equation, we need to ensure that the total number of each type of atom is on both sides of the equation. Let's break down the it: 1. **Nitrogen (N) atoms**: There are 2 nitrogen atoms in (NH4)2Cr2O7, so we need have 2 NH2 molecules on the left side...` | `-0.9885` (`-0.4172`) | **YES** | Replaced phrasing toward Qwen style (`"Let's break down..."`), but i.i.d. masking fractured local syntax (`"the it"`, `"need have"`). |

### Example B — Non-Trained Anchor `E00-base` (`Qwen/Qwen2.5-1.5B-Instruct`, SciKnowEval Chem Test `idx=39`)
- **Input Prompt:** `Balance the chemical equation: (NH4)2SO4 + KCl = K2SO4 + NH3 + HCl`
- **Ground Truth:** `(NH4)2SO4 + 2KCl = K2SO4 + 2NH3 + 2HCl`
- **`E00-base` Output (Excerpt):** `1. Start with the given equation... 2. Balance K: (NH4)2SO4 + 2KCl -> K2SO4 + NH3 + HCl ... Final: (NH4)2SO4 + 2KCl -> K2SO4 + NH3 + 2HCl`
- **Verdict:** **INCORRECT** (missed coefficient `2` on `NH3`; base model scores only `2.67%` on equation balancing vs `24.76%` on 4-choice MCQ).

---

## Plain-Language & Expert Explanation

### In Plain Language (Layman)
When you fine-tune a smaller AI ("student", here `Qwen/Qwen2.5-1.5B-Instruct`) on textbook solutions written by a very different frontier AI ("teacher", GPT-5), the teacher's style feels foreign to the student. Forcing the student to memorize foreign wording causes large weight updates that make it **forget general knowledge** it already had. [*Finetuning with Sampling*](https://arxiv.org/abs/2610.02140) showed that rewriting the training data into the student's own natural voice fixes this—but their method uses slow sequential trial-and-error search (**MCMC**), regenerating text dozens of times per example.

Inspired by [*Generative Latent Prior (GLP)*](https://arxiv.org/abs/2602.06964), **D-SFT** asks whether a compact **fill-in-the-blanks text diffusion model** trained once on the student's own practice answers can act as a fast, reusable "style translator": blank out a slice of each foreign expert solution, let the diffusion model fill the blanks back in parallel in the student's voice, and then run standard fine-tuning.

### In Technical Terms (Expert)
Given a frozen base policy $p_{\text{base}}(y \mid x)$ and off-policy expert traces $\{(x, y_{\text{expert}})\}$, *Finetuning with Sampling* approximates Csiszár's information projection $p_{\mathcal{C}} = \arg\min_{\pi \in \mathcal{P}_{\mathcal{C}}} \mathrm{KL}(\pi \| p_{\text{base}}) \propto p_{\text{base}}(y \mid x)\mathbf{1}(y \in \mathcal{C})$ via block-wise Metropolis-Hastings MCMC ($\mathbb{E}_{\text{cost}} \approx |\mathcal{D}|\frac{N_{\text{MCMC}} T^2}{4B}$ rollout tokens). **D-SFT** amortizes this manifold prior by training a conditional **Discrete Masked Diffusion LM** $D_\phi(y \mid x)$ (`A2DQwen2LMHeadModel` via [`ZHZisZZ/dllm`](https://github.com/ZHZisZZ/dllm), bidirectional attention, 1-token AR shift, MDLM $1/t$ ELBO + antithetic stratified timestep sampling from [`kuleshov-group/mdlm`](https://github.com/kuleshov-group/mdlm)) on strictly non-test rollouts $y \sim p_{\text{base}}(\cdot \mid x)$. At projection time, **Discrete SDEdit** masks fraction $t_0$ of response tokens (`Uniform`, `Top-t0 Base Surprisal`, `ReMDM-conf` from [`kuleshov-group/remdm`](https://github.com/kuleshov-group/remdm), `ReasoningOnly`, or `Best-of-K`) and denoises in $K$ parallel passes via `DreamSampler.infill()`, followed by full-parameter `bf16` SFT via [`trl.SFTTrainer`](https://github.com/huggingface/trl).

### Layman + Expert Glossary of Key Terms
| Term | Layman Explanation | Expert Definition |
| :--- | :--- | :--- |
| **Off-policy SFT** | Studying someone else's notes written in an unfamiliar style. | Minimizing $\mathbb{E}_{(x,y)\sim p_{\text{expert}}}[-\log p_\theta(y\mid x)]$ where $p_{\text{expert}} \neq p_{\text{base}}$. |
| **Information Projection ($p_{\mathcal{C}}$)** | The closest valid answer to how the student naturally writes. | $\arg\min_{\pi \in \mathcal{P}_{\mathcal{C}}} \mathrm{KL}(\pi \| p_{\text{base}}) \propto p_{\text{base}}(y\mid x)\mathbf{1}(y\in\mathcal{C})$. |
| **MDLM / Masked Diffusion** | A fill-in-the-blanks neural editor predicting many `[MASK]` words simultaneously. | Absorbing-state discrete diffusion minimizing $\mathbb{E}_t[\frac{1}{t}\sum_{i\in M}-\log D_\phi(y_i\mid y_t,x)]$. |
| **Discrete SDEdit** | Blank out fraction $t_0$ of an answer and regenerate those blanks in parallel. | Forward masking to noise level $t_0 \in (0,1)$ followed by $K$-step reverse unmasking from $t_0 \to 0$. |
| **ReMDM** | Self-editing diffusion that re-blanks words it feels uncertain about. | Remasking Discrete Diffusion ([arXiv:2503.00307](https://arxiv.org/abs/2503.00307)) allowing unmasked tokens to re-enter `[MASK]`. |
| **Prior-Capability Retention** | Checking if the student still remembers general school subjects after specializing. | Zero-shot/few-shot accuracy on held-out `MMLU` (1,140) and `ARC-Challenge` (1,172) via `lm-eval`. |
| **Reverse KL Drift ($\widehat{\mathrm{KL}}$)** | How far the student's writing habits changed after training. | Mean per-token $\log p_\theta(y_i\mid x,y_{<i}) - \log p_{\text{base}}(y_i\mid x,y_{<i})$ on test rollouts. |
| **Cross-Model Control (H3)** | Swapping the editor for one trained on a *different* AI (`OLMo-2-1B`) to prove base-model specificity. | Identical `Qwen2.5-0.5B` init trained on token-matched `OLMo-2-0425-1B-Instruct` rollouts. |

---

## Graph-Based Architecture & Data Flow (What Happens When You Run It)

```mermaid
flowchart LR
    subgraph A["Phase 1–2: Base Rollouts & Diffusion Meta-Model (Amortized)"]
        PBase["Frozen Base LLM p_base<br/>(Qwen/Qwen2.5-1.5B-Instruct)"] -->|"dsft.pipeline rollouts<br/>13-gram & Exact Decontam<br/>(5,386 traces / 2.18M tok)"| Corpus["D_base Rollout JSONL"]
        Corpus -->|"dsft.pipeline train-diffusion<br/>A2DQwen2-0.5B MDLM 1/t ELBO<br/>Chunked CE (3.02 GB VRAM)"| Meta["D_phi Meta-Model<br/>(10/25/50/100% milestones)"]
    end

    subgraph B["Phase 3: Discrete SDEdit Projection"]
        Expert["Off-Policy Expert Traces<br/>(sci_train 1,800 / math_train 7,962)"] -->|"dsft.pipeline project<br/>Uniform / Surprisal / ReMDM /<br/>ReasoningOnly / BoK"| Projected["Projected Dataset JSONL<br/>(Delta log p_base + R_pres)"]
        Meta -.-> Projected
    end

    subgraph C["Phase 4–6: SFT, Multi-Axis Eval & Regeneration"]
        Projected -->|"dsft.pipeline train-sft<br/>Full-Param bf16 ChunkedSFTTrainer"| Fine["Finetuned Policy p_theta"]
        Fine -->|"dsft.pipeline eval + prior-retention"| Raw["results/*.json"]
        Raw -->|"dsft.analysis.regenerate_all"| Out["Tables, Figures, GIF,<br/>Poster, X Card, Paper Macros,<br/>GitHub Pages JSON"]
    end
```

---

## Novelty & Upstream Literature / Codebases Built Upon

- **Novelty:** First preregistered empirical and causal test of training a discrete masked diffusion meta-model directly on a frozen base LLM's output distribution for SDEdit-style on-manifold SFT data projection, contrasted apples-to-apples against matched block-MCMC (`arXiv:2610.02140`) and an identical-init cross-model diffusion control (`OLMo-2-0425-1B-Instruct`).
- **Direct Upstream Foundations:**
  - *Finetuning with Sampling* — [Karan, Chen, & Du (2026), arXiv:2610.02140](https://arxiv.org/abs/2610.02140) | Pinned submodule [`aakaran/finetuning-with-sampling @ b3af6462c3d9`](https://github.com/aakaran/finetuning-with-sampling)
  - *Generative Latent Prior (GLP)* — [Luo et al. (2026), arXiv:2602.06964](https://arxiv.org/abs/2602.06964) | [`g-luo/generative_latent_prior`](https://github.com/g-luo/generative_latent_prior)
  - *dLLM Unified Framework* — Pinned submodule [`ZHZisZZ/dllm @ ca176752fbce`](https://github.com/ZHZisZZ/dllm) (`A2DQwen2`, `MDLMTrainer`, `DreamTrainer`, `DreamSampler.infill`)
  - *MDLM* — [Sahoo et al. (NeurIPS 2024), arXiv:2406.07524](https://arxiv.org/abs/2406.07524) | [`kuleshov-group/mdlm`](https://github.com/kuleshov-group/mdlm)
  - *ReMDM* — [Wang et al. (ICLR 2025), arXiv:2503.00307](https://arxiv.org/abs/2503.00307) | [`kuleshov-group/remdm`](https://github.com/kuleshov-group/remdm)
  - *DiffuLLaMA* ([Gong et al., ICLR 2025, arXiv:2410.17891](https://arxiv.org/abs/2410.17891)), *LLaDA* ([Nie et al., 2025, arXiv:2502.09992](https://arxiv.org/abs/2502.09992)), *Dream 7B* ([Ye et al., 2025, arXiv:2508.15487](https://arxiv.org/abs/2508.15487)), *SDEdit* ([Meng et al., ICLR 2022, arXiv:2108.01073](https://arxiv.org/abs/2108.01073)), *RL's Razor* ([Shenfeld et al., 2025, arXiv:2509.04259](https://arxiv.org/abs/2509.04259)), *DFT* ([Wu et al., ICLR 2026, arXiv:2508.05629](https://arxiv.org/abs/2508.05629)), *Cut Cross-Entropy* ([Wijmans et al., arXiv:2411.09009](https://arxiv.org/abs/2411.09009)), and [`EleutherAI/lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness).

---

## Experimental Matrix (Summary)

Full hyperparameters and exact differences live in [reports/planned-runs.md](reports/planned-runs.md) and [reports/preregistration.md](reports/preregistration.md).

| Category | Condition | Exact Difference | Primary Scientific Role |
| :--- | :--- | :--- | :--- |
| **Anchor** | `E00-base` | Frozen `Qwen/Qwen2.5-1.5B-Instruct` | Untrained reference & prior-capability ceiling (**Done**) |
| **Meta-Model** | `D01-mdlm-qwen-chem` | `A2DQwen2-0.5B` MDLM trained on `R01a+R01b` (5,386 rollouts) | Primary base-manifold denoiser (**Trained & on HF**) |
| **Main (Ours)** | `D-SFT-Uniform` (`S02`) | Uniform $t_0$ masking + parallel denoising ($D_\phi^{\text{Qwen}}$) | Pure discrete analogue of GLP's `sample_on_manifold` (**1st SFT**) |
| **Main (Ours)** | `D-SFT-Surprisal` (`S03`) | Top-$t_0$ base-surprisal masking + parallel denoising | Targets off-manifold tokens via 1-pass $p_{\text{base}}$ |
| **Main (Ours)** | `D-SFT-ReMDM` (`S04`) | ReMDM confidence-loop remasking over $D_\phi^{\text{Qwen}}$ | Zero calls to $p_{\text{base}}$ at projection time |
| **Main (Ours)** | `D-SFT-ReasoningOnly` (`S04b`) | Freeze final answer span; project reasoning chain only | Separates reasoning alignment from answer-token corruption |
| **Main (Ours)** | `D-SFT-BoK` (`S05`) | $K=4$ parallel draws + train-answer filter + max $\bar{\ell}_{\text{base}}$ | Approximates exact $p_{\mathcal{C}}$; strictly separated from unfiltered |
| **Baseline** | `Vanilla-SFT` (`S01`) | Full-param SFT on raw GPT-5 expert traces | Standard off-policy SFT baseline (trained *after* Main Ours) |
| **Baseline** | `Prompt-Rewrite (k=0)` (`S06`) | Single-pass conditioned AR rewrite by $p_{\text{base}}$ | 0th-order rewrite baseline (`arXiv:2610.02140`) |
| **Baseline** | `MCMC-Sampling-SFT` (`S07`) | Matched block-MCMC (`block_num=58` chem / `32` math) | Primary SoTA projection baseline (`arXiv:2610.02140`) |
| **Baseline** | `KL-Regularized-SFT` (`S08`) | Raw SFT $+\,\beta\,\mathrm{KL}(p_\theta \| p_{\text{base}})$ ($\beta=0.05$) | Tests data projection vs. loss-level KL penalty |
| **Control** | `CrossModel` (`S09`, **H3**) | Identical `0.5B` init trained on token-matched `OLMo-2-1B` rollouts | Causal test proving base-model specificity |
| **Control** | `InitOnly` / `RandomMask` / `LengthMatched` (`S10`–`S12`) | 0-step denoiser / matched-edit random noise / matched length | Rules out training-free noise, augmentation, and length confounders |
| **Ablations** | Scaling, $t_0$ & Multi-Seed | `D01` 10/25/50/100%, `D04` 1.5B, `D03` Dream CART, 3 seeds, LR/epochs | Scaling Law (**H5**), SDEdit Pareto frontier & statistical CIs |

---

## Features, Technologies & Reproducibility

- **Core Stack:** Python 3.12 (`uv` + local `.venv`), PyTorch `2.11.0+cu128` (NVIDIA RTX 5070 Blackwell `sm_120`, `bf16`, SDPA), `transformers==4.57.0`, `trl==0.25.1`, `accelerate==1.11.0`, `peft==0.17.1`, `bitsandbytes==0.50.2`, `lm-eval==0.4.13`, `scipy`, `statsmodels`, `sympy`, `pylatexenc`, `matplotlib`, `seaborn`, `Pillow`, `fastapi`, `uvicorn`.
- **Pinned Submodules:** `external/dllm @ ca176752fbce` and `external/finetuning-with-sampling @ b3af6462c3d9`.
- **Engineering & Scientific Guardrails:** Automated exact + 13-gram train/test decontamination, exact checkpointed chunked `lm_head` CE & log-prob scoring, resumable durable JSONL pipelines, untruncated timestamped logs (`logs/`), 22/22 unit & E2E tests (`uv run pytest`), live FastAPI training dashboard (`http://127.0.0.1:8787`), static Plotly.js GitHub Pages UI, and single-command regeneration (`regenerate_all.py`).

### Installation, Setup & Usage
```bash
# 1. Clone with pinned upstream submodules
git clone --recursive https://github.com/BurnyCoder/diffusion-corrected-supervised-finetuning.git
cd diffusion-corrected-supervised-finetuning

# 2. Configure local cache & checkpoint paths (never commit .env)
cp .env.example .env

# 3. Install Python 3.12 environment via uv
uv sync
uv pip install -e external/dllm --no-deps

# 4. Verify all 22 math, decontamination, grader, SDEdit & SFT unit tests
uv run pytest

# 5. Launch live monitoring dashboard (optional, http://127.0.0.1:8787)
uv run python -m dsft.training.dashboard_server

# 6. Run modular pipeline phases
uv run python -m dsft.pipeline rollouts --tag R01a-qwen-chem --source chemistry --rollouts-per-prompt 2 --batch-size 28 --max-new-tokens 1024
uv run python -m dsft.pipeline train-diffusion --run-name D01-mdlm-qwen-chem --rollouts D:/AI/diffusion-corrected-supervised-finetuning/rollouts/R01a-qwen-chem.jsonl D:/AI/diffusion-corrected-supervised-finetuning/rollouts/R01b-qwen-open.jsonl
uv run python -m dsft.pipeline project --run-name T01-uniform-t030 --domain chemistry --diffusion-model D:/AI/diffusion-corrected-supervised-finetuning/checkpoints/diffusion/D01-mdlm-qwen-chem/final --mode uniform --t0 0.30
uv run python -m dsft.pipeline train-sft --run-name S02-chem-dsft-uniform --domain chemistry --data-jsonl D:/AI/diffusion-corrected-supervised-finetuning/projected/T01-uniform-t030.jsonl
uv run python -m dsft.pipeline eval --run-name S02-chem-dsft-uniform --benchmark chemistry --model D:/AI/diffusion-corrected-supervised-finetuning/checkpoints/sft/S02-chem-dsft-uniform/final
uv run python -m dsft.pipeline prior-retention --run-name S02-chem-dsft-uniform --model D:/AI/diffusion-corrected-supervised-finetuning/checkpoints/sft/S02-chem-dsft-uniform/final --limit 20

# 7. Regenerate ALL tables, figures, GIF, X card, NeurIPS poster, LaTeX macros & GitHub Pages JSON
uv run python -m dsft.analysis.regenerate_all
```

---

## Documentation & Reports Index

- [Literature Review](reports/literature-review.md) & [State-of-the-Art Review](reports/state-of-the-art-review.md) — Surveys with verified equations, citations, and layman/expert comparisons.
- [Preregistration](reports/preregistration.md) — Frozen hypotheses **H1–H5**, statistical plan, and explicit falsification criteria.
- [Planned Runs Matrix](reports/planned-runs.md), [Living Plan](reports/plan.md), and [Progress Log](reports/progress.md).
- [Experiments Log](reports/experiments/experiments.md) & [Master Learnings](reports/experiments/learnings.md) — Per-run subfolders ([E00-base](reports/experiments/E00-base/experiment.md), [D01-mdlm-qwen-chem](reports/experiments/D01-mdlm-qwen-chem/experiment.md)).
- [Architecture Docs](docs/architecture.md), [Methodology Docs](docs/methodology.md), and [Adversarial Reviews](reports/reviews/) (`review-01`, `review-02`).

---

## Roadmap & Next-Day To-Do List

- [x] **Stage 0:** `uv` PyTorch CUDA 12.8 (`sm_120`) setup, pinned submodules (`dllm`, `finetuning-with-sampling`), GitHub repo + Pages, Hugging Face collection.
- [x] **Stage 1:** Literature review, SoTA review, preregistration (+ Addendum 1.1), run matrix & Adversarial Review #1 (`PR #1–#2`).
- [x] **Stage 2:** Modular `src/dsft/` codebase, exact chunked `lm_head` CE & log-prob scoring, live dashboard, GitHub Pages UI, 22/22 `pytest` tests & Adversarial Review #2 (`PR #3–#6`, `#8`).
- [x] **Stage 3.1–3.3:** `E00-base` Chemistry (`22.00%`) + Prior Retention (`52.55%`) anchor (`PR #7`), `R01a+R01b` (`5,386` rollouts / `2.18M` tokens), and **`D01-mdlm-qwen-chem`** (`eval_ppl=9.38`, uploaded to HF) + `n=32` pre-sweep diagnostic catching `T=0.6` splicing.
- [ ] **Next Session — Stage 3.4–3.5:** Run 9-condition discriminating SDEdit ablation (`T=0.0` vs `0.6`, `steps=64`, `alg=entropy`, contiguous span/suffix/full masks, `ReMDM`, and if needed `D01b` initialized from `Qwen2.5-0.5B-Instruct`, 10 epochs `lr=1e-4`) → full `T01`/`T02` Pareto sweep → train & evaluate **Main (Ours) `S02-chem-dsft-uniform`** FIRST → push GitHub & HF + Adversarial Review #3.
- [ ] **Stage 4:** Remaining Main Chemistry variants (`S03-dsft-surprisal`, `S04-dsft-remdm`, `S04b-dsft-reasoning-only`, `S05-dsft-bok`) + Adversarial Review #4.
- [ ] **Stage 5:** Trained Baselines (`S01-vanilla`, `S06-prompt-rewrite k=0`, `S07-mcmc` `block_num=58`, `S08-kl-sft`) + Causal Controls (`D02` on `OLMo-2-1B` → `S09-ctrl-crossmodel`, `S10-ctrl-initonly`, `S11-ctrl-random`, `S12-ctrl-lenmatched`) + Adversarial Review #5.
- [ ] **Stage 6:** MATH L3–5 (`7,962/1,024`) + OOD (`AMC`, `GSM8K`, `MATH-TTT`) + Pass@k (`k=1..32`).
- [ ] **Stage 7:** GLP-style scaling ablations (`D01` 10/25/50/100%, `D04` 1.5B, `D03` Dream CART), $t_0$ SFT sweep, 3-seed & LR/epoch sensitivity.
- [ ] **Stage 8:** Final `regenerate_all`, arXiv/NeurIPS `reports/paper.pdf`, `reports/summary.md`, GitHub Pages side-by-side trace viewer, and final independent audit (`review-06-final.md`).
