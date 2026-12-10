# Preregistration: Diffusion-Corrected Supervised Finetuning (D-SFT)

**Preregistration Date:** 2026-12-10  
**Author:** Libor “Burny” Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Repository:** [BurnyCoder/diffusion-corrected-supervised-finetuning](https://github.com/BurnyCoder/diffusion-corrected-supervised-finetuning)  
**Status:** **FROZEN PRE-RESULTS** — Committed and pushed to GitHub before any rollout generation, diffusion model training, SFT run, or benchmark evaluation has been executed.

---

## 1. Study Domain & Core Research Question

**Domain:** Post-training of Large Language Models via Supervised Finetuning (SFT) on off-policy expert reasoning traces.

**Primary Question:** Can a compact discrete masked diffusion meta-model $D_\phi(y \mid x)$, trained purely on the output distribution $y \sim p_{\text{base}}(\cdot \mid x)$ of a frozen base LLM, transform off-policy expert traces $(x, y_{\text{expert}})$ via **Discrete SDEdit** (partial token corruption to noise level $t_0$ followed by reverse denoising) so that SFT on the transformed data:
1. Moves training trajectories closer to $p_{\text{base}}$'s native manifold while preserving expert correctness,
2. Improves the **New-Task Accuracy vs. Prior-Capability Retention** Pareto frontier over Vanilla SFT (and causally outperforms mismatched-model / untrained diffusion controls), and
3. Approaches or matches sequential **MCMC Projection Sampling** ([arXiv:2610.02140](https://arxiv.org/abs/2610.02140)) at dramatically lower amortized transformation compute?

---

## 2. Frozen Models, Datasets & Contamination Safeguards

### 2.1 Models
- **Target Base LLM ($p_{\text{base}}$):** `Qwen/Qwen2.5-1.5B-Instruct` (full-parameter `bf16` SFT).
- **Primary Diffusion Meta-Model ($D_\phi^{\text{Qwen}}$):** `Qwen/Qwen2.5-0.5B` adapted via `A2DQwen2LMHeadModel` (`external/dllm @ ca176752fbce`), full-parameter `bf16` MDLM/Dream training on `Qwen2.5-1.5B-Instruct` rollouts.
- **Cross-Model Control Donor LLM ($p_{\text{other}}$):** `allenai/OLMo-2-0425-1B-Instruct` (Apache-2.0). Rollouts sampled on the **exact same prompts** as $p_{\text{base}}$ train an identically initialized `Qwen/Qwen2.5-0.5B` diffusion model ($D_\phi^{\text{OLMo}}$) with identical token budget, batch size, and optimizer steps.
- **Capacity Scaling Ablation Model:** `Qwen/Qwen2.5-1.5B` adapted via `A2DQwen2LMHeadModel` (trained on the same `Qwen2.5-1.5B-Instruct` rollouts).

### 2.2 Benchmarks (Verified Exact Counts From `external/finetuning-with-sampling @ b3af6462c3d9`)
1. **Primary Benchmark — SciKnowEval Chemistry L-3 (`sci_data/`):**
   - Train: $n = 1{,}800$ GPT-5 expert traces (`1,575` MCQ 4-choice + `225` chemical equation balancing).
   - Test: $n = 600$ (`525` MCQ + `75` equation balancing).
   - Exact deterministic grader: `external/finetuning-with-sampling/grader_utils/sci_grader.py` (`parse_answer_gpqa` + `grade_answer` for MCQ; `same_balanced_equation_olmo` for balancing, matching `eval_sci.py` line 190 verbatim).
   - **Prior-Capability Retention Suite (reproducing Fig. 1 of [arXiv:2610.02140](https://arxiv.org/abs/2610.02140)):** `lm_eval.simple_evaluate` on **MMLU** (5-shot), **GPQA-Diamond** (0-shot), and **GSM8K** (0-shot/5-shot standardized across all checkpoints).
2. **Co-Primary Benchmark — MATH Levels 3–5 + OOD (`math_data/` + `ood_data/`):**
   - Train: $n = 7{,}962$ expert traces (`math_data/train.parquet`).
   - In-Domain Test: $n = 1{,}024$ (`math_data/test.parquet`).
   - OOD Generalization: **AMC** ($n = 83$), **GSM8K** ($n = 1{,}320$), **MATH-TTT** ($n = 500$).
   - Exact deterministic grader: `external/finetuning-with-sampling/grader_utils/{math_grader,math_normalize,math_parse_utils}.py`.
   - **Pass@k Evaluation (reproducing Fig. 4 of [arXiv:2610.02140](https://arxiv.org/abs/2610.02140)):** Unbiased Pass@$k$ for $k \in \{1, 2, 4, 8, 16, 32\}$ over $n=32$ independent samples per problem (`temperature=0.6`).
3. **Scope Exclusion (Declared Upfront):** HuatuoGPT-o1 Medical is omitted because it is not packaged in `aakaran/finetuning-with-sampling` and requires a proprietary `gpt-5-mini` judge.

### 2.3 Zero-Leakage & Decontamination Protocol
- Base-model rollouts $\mathcal{D}_{\text{base}}$ are generated **strictly** from training prompts (`sci_data/train_data.jsonl`, `math_data/train.parquet`) and open training-only auxiliary prompts (e.g., GSM8K `train` split, Open-Platypus / UltraChat train subset) **never** from any test or OOD prompt.
- Every prompt in $\mathcal{D}_{\text{base}}$ is passed through `src/dsft/data/contamination.py` enforcing **zero exact string overlap AND zero 13-gram normalized substring overlap** against ALL evaluation benchmarks (`sci_test`, `math_test`, `AMC`, `GSM8K test`, `MATH-TTT`, `MMLU`, `GPQA`).
- Validation of $D_\phi$ uses a **5% prompt-disjoint** held-out split of $\mathcal{D}_{\text{base}}$.

---

## 3. Pre-Registered Hypotheses, Metrics & Falsification Criteria

### Primary Metrics
1. **Base-Model Average Log-Likelihood Shift ($\Delta \bar{\ell}_{\text{base}}$):**
   $$\bar{\ell}_{\text{base}}(y \mid x) = \frac{1}{|y|}\sum_{i=1}^{|y|} \log p_{\text{base}}(y_i \mid x, y_{<i}), \qquad \Delta \bar{\ell}_{\text{base}} = \mathbb{E}[\bar{\ell}_{\text{base}}(\tilde{y} \mid x) - \bar{\ell}_{\text{base}}(y_{\text{expert}} \mid x)].$$
2. **Information / Answer Preservation Rate ($R_{\text{pres}}$):** Fraction of transformed training traces $\tilde{y}$ whose extracted final answer matches the ground-truth training label using the exact task grader (reproducing Appendix C.1 of [arXiv:2610.02140](https://arxiv.org/abs/2610.02140)).
3. **In-Domain Test Accuracy ($\text{Acc}_{\text{ID}}$):** Exact-match accuracy on Chemistry test ($n=600$) and MATH test ($n=1{,}024$) at `temperature=0.6`, `max_tokens=1856` (matching `eval_sci.py` / `eval_math.py`), averaged across $\ge 3$ random seeds (`42, 1337, 2026`).
4. **Prior-Capability Retention ($\text{Acc}_{\text{prior}}$) & OOD Accuracy ($\text{Acc}_{\text{OOD}}$):** Mean accuracy across MMLU, GPQA-Diamond, and GSM8K for Chemistry SFT models; mean accuracy across AMC, GSM8K, and MATH-TTT for Math SFT models.
5. **Post-SFT Distributional Drift ($\widehat{\mathrm{KL}}(p_\theta \| p_{\text{base}})$):** Empirical sequence-averaged reverse KL proxy $\frac{1}{|y|}\sum_i (\log p_\theta(y_i \mid x, y_{<i}) - \log p_{\text{base}}(y_i \mid x, y_{<i}))$ evaluated on held-out test rollouts $y \sim p_\theta(\cdot \mid x)$ ([Shenfeld et al., 2025](https://arxiv.org/abs/2509.04259)).
6. **Amortized Compute & Wall-Clock Cost:** Exact GPU-seconds, forward-pass counts, and token FLOPs for rollout collection, diffusion training, per-example projection, and MCMC projection, plus exact break-even dataset size $N^*$ where $\text{Cost}_{\text{rollout+train}}(D_\phi) + N^* \cdot c_{\text{diff}} = N^* \cdot c_{\text{MCMC}}$.

### Pre-Registered Hypotheses & Explicit Falsification Rules

| ID | Pre-Registered Hypothesis | Confirmatory Test | Explicit Falsification Criterion |
| :--- | :--- | :--- | :--- |
| **H1 (Manifold Projection)** | Discrete SDEdit with $D_\phi^{\text{Qwen}}$ ($t_0 \in \{0.15, 0.30, 0.50\}$) increases $\bar{\ell}_{\text{base}}(\tilde{y} \mid x)$ over raw $y_{\text{expert}}$ while preserving task correctness, and `D-SFT-Surprisal` dominates `D-SFT-Uniform` on the $(\Delta\bar{\ell}_{\text{base}}, R_{\text{pres}})$ Pareto frontier. | Paired bootstrap 95% CI on $\Delta \bar{\ell}_{\text{base}}$ and $R_{\text{pres}}$ across $n=1{,}800$ Chemistry & $n=7{,}962$ Math traces; Pareto AUC comparison. | **Falsified** if $\Delta \bar{\ell}_{\text{base}} \le 0$ for all $t_0 \in \{0.15, 0.30, 0.50\}$, OR if $R_{\text{pres}} < 0.50$ at the smallest $t_0$ producing $\Delta \bar{\ell}_{\text{base}} > 0.05$ nats/token. |
| **H2 (SFT Accuracy & Prior Retention)** | Full-parameter SFT on D-SFT projected traces outperforms `Vanilla-SFT` on $\text{Acc}_{\text{ID}}$ and/or $\text{Acc}_{\text{prior}}$ / $\text{Acc}_{\text{OOD}}$ while yielding strictly lower post-SFT $\widehat{\mathrm{KL}}(p_\theta \| p_{\text{base}})$. | Multi-seed ($\ge 3$ seeds) mean $\pm$ 95% stratified bootstrap CI; item-level paired McNemar exact test ($p < 0.05$ after Holm-Bonferroni correction across the 4 D-SFT variants). | **Falsified** if the pre-selected primary D-SFT variant fails to beat `Vanilla-SFT` on **both** $\text{Acc}_{\text{ID}}$ and $\text{Acc}_{\text{prior}}$ (95% CI overlaps or falls below 0 on both axes). |
| **H3 (Causal Model-Specificity)** | Gains specifically require learning *$p_{\text{base}}$'s own output distribution*: $D_\phi^{\text{Qwen}}$ beats `Control-CrossModel-Diff` ($D_\phi^{\text{OLMo}}$ trained on `OLMo-2-0425-1B-Instruct` rollouts from identical prompts/init), `Control-InitOnly-Diff` (0 training steps), and `Control-RandomMask-Noise`. | Paired difference $\Delta \bar{\ell}_{\text{base}}(D_\phi^{\text{Qwen}} - D_\phi^{\text{OLMo}})$ and paired McNemar / bootstrap test on Chemistry $\text{Acc}_{\text{ID}}$ & $\text{Acc}_{\text{prior}}$. | **Falsified** if $D_\phi^{\text{Qwen}}$ does not outperform $D_\phi^{\text{OLMo}}$ and $D_\phi^{\text{init}}$ on both $\bar{\ell}_{\text{base}}$ and downstream SFT accuracy/retention (indicating generic smoothing rather than base-manifold matching). |
| **H4 (Efficiency vs. MCMC)** | D-SFT achieves $\ge 5\times$ faster per-example transformation speed than matched `MCMC-Sampling-SFT` on `Qwen2.5-1.5B-Instruct`, reaches a finite amortized break-even size $N^* < 10{,}000$, and stays within $2.0$ pp of `MCMC-Sampling-SFT` (at least with `D-SFT-BoK`). | Measured wall-clock/FLOP ratio, break-even $N^*$ calculation, and paired accuracy difference vs. `MCMC-Sampling-SFT`. | **Falsified** if D-SFT trails `MCMC-Sampling-SFT` by $> 5.0$ pp on both Chemistry and Math despite `D-SFT-BoK`, OR if amortized break-even $N^* \ge 10{,}000$. |
| **H5 (GLP-Style Meta-Model Scaling)** | Lower validation MDLM NELBO of $D_\phi^{\text{Qwen}}$ across training checkpoints (10%, 25%, 50%, 100%) and capacity (0.5B vs. 1.5B) monotonically predicts larger $\Delta \bar{\ell}_{\text{base}}$ and stronger downstream SFT utility. | Spearman rank correlation $\rho$ (with exact $p$-value) between $-\text{NELBO}_{\text{val}}(D_\phi)$ and downstream SFT $\text{Acc}_{\text{ID}}$ / $\text{Acc}_{\text{prior}}$. | **Falsified** if Spearman $\rho \le 0$ across checkpoints/scales. |

---

## 4. Statistical Analysis Plan & Pre/Post-Hoc Discipline

1. **Confidence Intervals:** All accuracy and log-likelihood estimates report **95% percentile/BCa bootstrap confidence intervals** via `scipy.stats.bootstrap` ($B = 10{,}000$ resamples, stratified by subtask type `mcq` vs. `filling` on Chemistry and by difficulty level on MATH).
2. **Paired Hypothesis Tests:** For comparing two models on the exact same test items, use **exact two-sided McNemar's test** (`statsmodels.stats.contingency_tables.mcnemar(exact=True)`) on binary item correctness and **paired bootstrap** ($B = 10{,}000$) on continuous metrics ($\bar{\ell}_{\text{base}}$, KL).
3. **Multiple Comparisons:** Apply **Holm-Bonferroni step-down correction** across the 4 D-SFT variants (`Uniform`, `Surprisal`, `ReMDM`, `BoK`) relative to `Vanilla-SFT` so family-wise error rate stays $\alpha = 0.05$.
4. **Selection Discipline (No Test-Set Peeking):** The SDEdit noise level $t_0^*$ for multi-seed confirmatory runs is selected **strictly on training-set transformation diagnostics** (highest $\Delta\bar{\ell}_{\text{base}}$ subject to $R_{\text{pres}} \ge 0.80$, or top Pareto knee if all fall below $0.80$) — **NEVER** by peeking at test-set accuracy! Full $t_0$ sweeps on SFT are reported separately as sensitivity ablations.
5. **Confounder Controls Explicitly Tracked:**
   - **Verifier / Rejection Filtering Separation:** Pure unfiltered diffusion (`D-SFT-Uniform`, `D-SFT-Surprisal`, `D-SFT-ReMDM`) is ALWAYS separated from answer-verified Best-of-$K$ (`D-SFT-BoK`), and `Vanilla-SFT` vs. `MCMC-Sampling-SFT` answer-retention rates are reported side by side.
   - **Trace Length Confounder:** Token-length distributions of raw expert traces, base rollouts, MCMC traces, and D-SFT traces are logged; `Control-LengthMatched` tests whether truncation/length shifts alone explain any retention differences.
   - **Seed & Hyperparameter Sensitivity:** Primary SFT methods are run across 3 seeds (`42, 1337, 2026`), plus LR sweep `{5e-6, 1e-5, 5e-5}` and epoch sweep `{1, 2}` (matching [arXiv:2610.02140](https://arxiv.org/abs/2610.02140)).
6. **Pre-Registered vs. Exploratory Tagging:** Every result in `reports/experiments/` and `reports/paper.pdf` is explicitly tagged `[PRE-REGISTERED]` or `[EXPLORATORY / POST-HOC]`. Any exploratory follow-up (such as `EditFlow` variable-length ablation if fixed-length masking fails) is explicitly labeled post-hoc.

---

## 5. Pre-Results Addendum 1.1 (From Adversarial Review #1, Still Pre-Results)

*Added 2026-12-10 prior to any model execution or data generation, resolving four findings from [reports/reviews/review-01-preregistration.md](reviews/review-01-preregistration.md):*

1. **No Multi-Seed McNemar Pseudoreplication:** Exact two-sided McNemar's test is computed strictly **per matched random seed** on the $n$ independent test items (`n=600` Chemistry, `n=1,024` MATH). For multi-seed ($\ge 3$ seeds) aggregate inference, we use a **cluster-paired item-level bootstrap** ($B=10{,}000$) over per-item cross-seed mean differences $\Delta_i = \bar{a}_{A,i} - \bar{a}_{B,i}$ ($i=1,\dots,n$), keeping effective sample size strictly at $n$ items.
2. **Matched Token Budget for Cross-Model Control (`D02`):** In addition to matching prompt lists, initialization (`Qwen/Qwen2.5-0.5B`), and optimizer steps, `D02` ($D_\phi^{\text{OLMo}}$) must match `D01` ($D_\phi^{\text{Qwen}}$) within $\pm 2\%$ on **total response training tokens**, with rollout length and `\boxed{}` formatting distributions logged explicitly for both `R01` and `R02`.
3. **Answer-Span-Protected Reasoning Ablation (`D-SFT-ReasoningOnly`):** To separate *reasoning-chain manifold projection* from *mechanical corruption of the final answer token* under uniform/surprisal masking, we pre-register `D-SFT-ReasoningOnly` (freezing only the extracted final `\boxed{...}` / final balanced equation line while applying discrete SDEdit to the reasoning trace), always reported distinctly from pure unfiltered `D-SFT-Uniform`/`D-SFT-Surprisal` and rejection-filtered `D-SFT-BoK`.
4. **Exact MCMC Block Parity:** Chemistry MCMC (`T06-chem-mcmc`) uses `block_num=58` (`jump_size=32`, matching `external/finetuning-with-sampling/boost_sci.py:278` & `scripts/boost_sci.sh`); Math MCMC uses `block_num=32` (`jump_size=58`, matching `boost_math.py:284` & `scripts/boost_math.sh`).

