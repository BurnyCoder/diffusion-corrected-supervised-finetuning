# Experimental Run Matrix (`planned-runs.md`)

**Date:** 2026-12-10  
**Hardware:** 1× NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM, Blackwell `sm_120`, `bf16`), 32 GB System RAM, `D:\AI\diffusion-corrected-supervised-finetuning` checkpoint storage.  
**Execution Order:** Strictly follows `02-order-of-work.md` & user direction: (1) Non-trained `Base` eval + Rollouts & Diffusion Meta-Model ($D_\phi^{\text{Qwen}}$) → (2) **Main (Ours)** single-seed SFT (`D-SFT-Uniform`, then `D-SFT-Surprisal`, `D-SFT-ReMDM`, `D-SFT-ReasoningOnly`, `D-SFT-BoK`) → (3) Trained Baselines (`Vanilla-SFT`, `Prompt-Rewrite k=0`, `MCMC-Sampling-SFT`, `KL-Regularized-SFT`) & Causal Controls (`CrossModel OLMo-2-1B`, `InitOnly`, `RandomMask`, `LengthMatched`) → (4) Math + OOD + Pass@k → (5) Ablations, Scaling & Multi-Seed / Hyperparameter Sensitivity. Every model is pushed to GitHub & Hugging Face collection after training and after evaluation.

---

## Table 1: Base-Model Rollout Collection Runs (Zero Test Leakage)

| Run ID | Generator LLM | Prompts Used | Rollouts / Prompt | Decoding | Total Target Traces | Purpose & Difference |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `R01-qwen-chem-open` | `Qwen/Qwen2.5-1.5B-Instruct` | `sci_train` (1,800) + deduplicated open train prompts (GSM8K-train + UltraChat/Platypus subset, ~4,200) | 4 per prompt (chem), 2 per prompt (open) | `temp=0.8`, `top_p=0.95`, `max_new_tokens=1536` | ~15,600 (5% prompt-disjoint val) | Learns $p_{\text{base}}$'s Chemistry + general output distribution for $D_\phi^{\text{Qwen}}$. |
| `R02-olmo-chem-open` | `allenai/OLMo-2-0425-1B-Instruct` | **Exact same prompt list** as `R01-qwen-chem-open` | Exact same count | `temp=0.8`, `top_p=0.95`, `max_new_tokens=1536` | ~15,600 (5% prompt-disjoint val) | Matched cross-model donor distribution for **Causal Control H3** ($D_\phi^{\text{OLMo}}$). |
| `R03-qwen-math` | `Qwen/Qwen2.5-1.5B-Instruct` | `math_train` (7,962) | 2 per prompt | `temp=0.8`, `top_p=0.95`, `max_new_tokens=1536` | ~15,924 (5% prompt-disjoint val) | Extends $\mathcal{D}_{\text{base}}^{\text{Qwen}}$ with MATH L3–5 reasoning outputs (zero overlap with MATH test / AMC / GSM8K test / MATH-TTT). |
| `R04-olmo-math` | `allenai/OLMo-2-0425-1B-Instruct` | **Exact same prompt list** as `R03-qwen-math` (subset/full matched) | Exact same count | `temp=0.8`, `top_p=0.95`, `max_new_tokens=1536` | Matched to `R03` | Cross-model Math control donor. |

---

## Table 2: Diffusion Meta-Model Training Runs ($D_\phi$)

| Run ID | Backbone Init | Architecture & Objective | Training Data | Key Hyperparams | Checkpoints Saved | Exact Difference From Primary (`D01`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `D01-mdlm-qwen-chem` | `Qwen/Qwen2.5-0.5B` | `A2DQwen2LMHeadModel` (`dllm`), MDLM `LinearAlphaScheduler` ($w(t)=1/t$), `right_shift_logits=True`, stratified `_sample_t`, real `attention_mask` | `R01-qwen-chem-open` (95% train / 5% val) | Full-param `bf16`, `paged_adamw_8bit`, `lr=5e-5`, cosine, `eff_bs=32`, `max_len=1536`, 3 epochs | 10%, 25%, 50%, 100% | **Primary Chemistry+General Diffusion Meta-Model ($D_\phi^{\text{Qwen}}$).** |
| `D02-mdlm-olmo-chem` | **Same `Qwen/Qwen2.5-0.5B`** | **Exact same** as `D01` | `R02-olmo-chem-open` (re-tokenized to Qwen2.5 vocab, **matched total response tokens $\pm 2\%$**) | **Exact same** optimizer, tokens, steps as `D01` | 100% | **Causal Cross-Model Control ($D_\phi^{\text{OLMo}}$):** ONLY the training rollout generator differs! |
| `D03-dream-cart-qwen` | `Qwen/Qwen2.5-0.5B` | `DreamTrainer` (`cart[geo_p:0.3]`), `right_shift_logits=True` | `R01-qwen-chem-open` | Same as `D01` | 100% | **Objective Ablation:** Tests Dream CART context-adaptive loss vs. exact MDLM $1/t$ ELBO. |
| `D04-mdlm-qwen-1.5b` | `Qwen/Qwen2.5-1.5B` | `A2DQwen2LMHeadModel`, MDLM (LoRA r=64 all linear or full ZeRO-2) | `R01-qwen-chem-open` | `lr=3e-5`, matched steps | 100% | **Capacity Scaling Ablation (H5):** 3× larger diffusion meta-model (1.5B vs. 0.5B). |
| `D05-mdlm-qwen-math` | `D01` (continued) or fresh `Qwen/Qwen2.5-0.5B` | Same as `D01` | `R01` + `R03-qwen-math` | Full-param `bf16`, `lr=5e-5`, 3 epochs | 25%, 50%, 100% | **Math + Chemistry Diffusion Meta-Model** covering both domains. |
| `D06-mdlm-olmo-math` | `D02` (continued) or fresh `Qwen/Qwen2.5-0.5B` | Same as `D02` | `R02` + `R04-olmo-math` | Matched to `D05` | 100% | **Cross-Model Math Control.** |

---

## Table 3: Data Transformation / Projection Runs (Offline Dataset Creation)

| Run ID | Input Dataset | Transformation Operator | Diffusion / Generator Model | Noise / Steps Sweep | Logged Diagnostics |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T01-chem-uniform-sweep` | `sci_train` (1,800) | `D-SFT-Uniform` (`DreamSampler.infill`) | `D01` | $t_0 \in \{0.15, 0.30, 0.50, 0.70\}$, $K=32$ | $\bar{\ell}_{\text{base}}$, $\Delta\bar{\ell}_{\text{base}}$, $R_{\text{pres}}$, token edit %, length, wall-clock/FLOPs |
| `T02-chem-surprisal-sweep` | `sci_train` (1,800) | `D-SFT-Surprisal` (top-$t_0$ $-\log p_{\text{base}}$ + `infill`) | `D01` + 1-pass $p_{\text{base}}$ | $t_0 \in \{0.15, 0.30, 0.50, 0.70\}$, $K=32$ | Same + Pareto comparison vs. `T01` |
| `T03-chem-remdm` | `sci_train` (1,800) | `D-SFT-ReMDM` (`remdm-conf` / `remdm-loop` port) | `D01` (zero calls to $p_{\text{base}}$) | $K=32$, $\eta \in \{0.04, 0.08\}$ | Same (pure self-directed remasking) |
| `T04-chem-bok` | `sci_train` (1,800) | `D-SFT-BoK` ($K_{\text{cand}}=4$ parallel draws + train answer filter + max $\bar{\ell}_{\text{base}}$) | `D01` (best pre-registered mode at $t_0^*$) | $K_{\text{cand}}=4$, fallback to original if 0/4 pass | Same + pass-rate & fallback % |
| `T04b-chem-reasoning-only` | `sci_train` (1,800) | `D-SFT-ReasoningOnly` (freeze final `\boxed{}` / equation line; SDEdit reasoning body only) | `D01` | $t_0 \in \{0.15, 0.30, 0.50\}$, $K=32$ | Isolates reasoning-chain projection from mechanical answer-token corruption |
| `T05-chem-prompt-rewrite` | `sci_train` (1,800) | 0th-Order Prompt Rewrite (`k=0`, `SEQ_PROMPT_SCI`) | `Qwen/Qwen2.5-1.5B-Instruct` | 1 AR pass, `temp=0.6` | Same (baseline from `2610.02140`) |
| `T06-chem-mcmc` | `sci_train` (1,800) | Block-wise MCMC Projection (`boost_sci.py`) | `Qwen/Qwen2.5-1.5B-Instruct` | `max_tokens=1856`, **`block_num=58`** (`jump_size=32`), `mcmc_steps=10` | Same + exact rollout count, wall-clock & FLOPs (Math uses `block_num=32`, matching `boost_math.py`) |
| `T07-chem-ctrl-crossmodel` | `sci_train` (1,800) | Same operator & $t_0^*$ as primary D-SFT | **`D02` ($D_\phi^{\text{OLMo}}$)** | Matched to primary | Tests causal model-specificity (H3) |
| `T08-chem-ctrl-initonly` | `sci_train` (1,800) | Same operator & $t_0^*$ as primary D-SFT | **Untrained `A2DQwen2-0.5B` (0 steps)** | Matched to primary | Tests whether rollout training is necessary (H3) |
| `T09-chem-ctrl-randomnoise` | `sci_train` (1,800) | Random vocabulary/synonym noise at matched token-edit rate | None | Matched edit % to primary | Rules out generic data-augmentation noise (H3) |
| `T10-chem-ctrl-lenmatched` | `sci_train` (1,800) | Length-matched expert/prefix control | None | Matched token length distribution | Rules out sequence-length confounder |
| `T11-math-suite` | `math_train` (7,962) | Top D-SFT variants (`Uniform`, `Surprisal`, `BoK`) + `Prompt-Rewrite` + `MCMC` + `CrossModel` | `D05`, `D06`, `Qwen2.5-1.5B-Instruct` | Selected $t_0^*$ (zero test peeking) | Full Math transformation diagnostics & cost |

---

## Table 4: SFT Training & Evaluation Runs (All on `Qwen/Qwen2.5-1.5B-Instruct`)

Standard SFT hyperparameters (matching `external/finetuning-with-sampling/scripts/train_sft.sh`): Full-parameter `bf16` via `trl.SFTTrainer(completion_only_loss=True)`, `paged_adamw_8bit` (verified VRAM $\le 7.2$ GB), `lr=5e-5`, `epochs=2`, `effective_batch_size=16`, `max_length=2048`, `warmup_steps=10`, cosine schedule, `max_grad_norm=1.0`.

| Run ID | Stage | Training Data | Seeds | SFT Variant | Evaluations Executed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `E00-base` | Stage 3 (first) | None (frozen `Qwen2.5-1.5B-Instruct`, non-trained) | — | Base model | Chem test (600), MATH test (1,024), OOD (`AMC`, `GSM8K`, `MATH-TTT`), Prior Retention (`MMLU`, `GPQA`, `GSM8K`), Pass@k |
| `S02-chem-dsft-uniform` | Stage 3 (1st trained!) | `T01` at $t_0^*$ | `42` (+ `1337, 2026` in Stage 7) | Standard SFT | Chem test (600) + Prior Retention (`MMLU`, `GPQA`, `GSM8K`) + $\widehat{\mathrm{KL}}$ (**First Trained Model — Main Ours!**) |
| `S03-chem-dsft-surprisal` | Stage 4 (Main) | `T02` at $t_0^*$ | `42` (+ `1337, 2026` in Stage 7) | Standard SFT | Same |
| `S04-chem-dsft-remdm` | Stage 4 (Main) | `T03` | `42` (+ `1337, 2026` in Stage 7) | Standard SFT | Same |
| `S05-chem-dsft-bok` | Stage 4 (Main) | `T04` | `42` (+ `1337, 2026` in Stage 7) | Standard SFT | Same |
| `S01-chem-vanilla` | Stage 5 (Baselines) | Raw `sci_train` (1,800) | `42` (+ `1337, 2026` in Stage 7) | Standard SFT | Same (Trained AFTER Main Ours) |
| `S06-chem-prompt-rewrite` | Stage 5 | `T05` (`k=0`) | `42` (+ `1337, 2026` in Stage 7) | Standard SFT | Same |
| `S07-chem-mcmc` | Stage 5 | `T06` (MCMC) | `42` (+ `1337, 2026` in Stage 7) | Standard SFT | Same |
| `S08-chem-kl-sft` | Stage 5 | Raw `sci_train` | `42` | SFT + $\beta\,\mathrm{KL}(p_\theta \| p_{\text{base}})$ ($\beta=0.05$) | Same (tests data projection vs. loss-level KL penalty) |
| `S09-chem-ctrl-crossmodel` | Stage 5 | `T07` ($D_\phi^{\text{OLMo}}$) | `42` (+ `1337, 2026` in Stage 7) | Standard SFT | Same (**Causal Control H3**) |
| `S10-chem-ctrl-initonly` | Stage 5 | `T08` (0-step $D_\phi$) | `42` | Standard SFT | Same (**Causal Control H3**) |
| `S11-chem-ctrl-random` | Stage 5 | `T09` (Random noise) | `42` | Standard SFT | Same (**Causal Control H3**) |
| `S12-chem-ctrl-lenmatched` | Stage 5 | `T10` (Length-matched) | `42` | Standard SFT | Same (**Confounder Check**) |
| `S13-math-suite` | Stage 6 | `math_train` raw / `Prompt-Rewrite` / `MCMC` / top `D-SFT` / `CrossModel` | `42` (+ multi-seed for top 3) | Standard SFT | MATH test (1,024) + OOD (`AMC`, `GSM8K`, `MATH-TTT`) + Pass@k ($k=1..32$) + $\widehat{\mathrm{KL}}$ |
| `A01-scaling-ckpts` | Stage 7 | `D01` checkpoints (10/25/50/100%) & `D04` (1.5B) & `D03` (CART) | `42` | Standard SFT | Chem test + Prior Retention (**Scaling Law H5**) |
| `A02-t0-sweep-sft` | Stage 7 | `T02` across $t_0 \in \{0.15, 0.30, 0.50, 0.70\}$ | `42` | Standard SFT | Chem test + Prior Retention (Full SDEdit Pareto Frontier) |
| `A03-hparam-sensitivity` | Stage 7 | Raw vs. top `D-SFT` across LR `{5e-6, 1e-5, 5e-5}` & epochs `{1, 2}` | `42` | Standard SFT | Chem test + Prior Retention (Hyperparameter Sensitivity) |
