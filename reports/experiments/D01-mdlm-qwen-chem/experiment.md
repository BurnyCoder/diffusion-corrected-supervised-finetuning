# Experiment `D01-mdlm-qwen-chem` — Primary Discrete Masked Diffusion Meta-Model

**Date:** 2026-12-11  
**Role:** Primary Base-Manifold Diffusion Meta-Model ($D_\phi^{\text{Qwen}}$) for Chemistry + General output distribution  
**Status:** Trained (3 epochs, 480 steps), uploaded to Hugging Face (`BurnyCoder/dsft-D01-mdlm-qwen-chem`); preliminary `n=32` SDEdit diagnostic completed and surfaced a critical decoding/masking issue to resolve in the next session before full sweeps.

---

## 1. Plain-Language & Technical Summary
- **Layman:** We collected 5,386 natural example answers written by our frozen student model (`Qwen/Qwen2.5-1.5B-Instruct`) on practice chemistry and general questions (strictly excluding every test question), then trained a compact 0.5B-parameter fill-in-the-blanks neural editor (`D01`) to predict blanked-out words in the student's natural writing style.
- **Expert:** Full-parameter `bf16` training of `A2DQwen2LMHeadModel` (initialized from `Qwen/Qwen2.5-0.5B` via `external/dllm @ ca176752fbce`, bidirectional self-attention, 1-token AR-aligned `right_shift_logits=True`, `<|mask|>` token ID `151665` initialized to active embedding mean) under `StratifiedMDLMTrainer` (MDLM $w(t)=1/t$ continuous-time ELBO + antithetic stratified timestep sampling from `kuleshov-group/mdlm`, real 1/0 `attention_mask`, exact checkpointed chunked `lm_head` cross-entropy).

---

## 2. Corpus & Hyperparameter Choices
- **Rollout Corpus (`R01a + R01b`, 0% Test Leakage):**
  - `R01a-qwen-chem`: `3,586` rollouts (`1,793` decontaminated Chemistry train prompts × 2; 7 exact train/test molecule duplicates removed), `1,806,925` response tokens (`mean=503.9`, `0` empty), runtime `3h 27m`.
  - `R01b-qwen-open`: `1,800` rollouts (`1,800` 13-gram-decontaminated GSM8K-train + Alpaca prompts × 1, `0` leaked), `372,349` response tokens (`mean=206.9`, `0` empty), runtime `55m`.
  - **Prompt-Disjoint Split (95% / 5%, seed 42):** `5,113` train examples (`2,070,381` train response tokens) / `273` held-out validation examples (`111,691` val response tokens across `180` unique held-out prompts).
- **Hyperparameters & Rationale:** `lr=5e-5` (cosine decay, 5% warmup), `num_train_epochs=3.0` (`480` optimizer steps), `micro_bs=2`, `grad_accum=16` (`eff_bs=32`), `max_length=1536`, `paged_adamw_8bit`, `group_by_length=True`, `max_grad_norm=1.0`, `seed=42`. Chosen to fit safely inside 8 GB VRAM (`3.02 GB` allocated peak!) while saving fractional scaling milestones (`pct_010`, `pct_025`, `pct_050`, `final`) for Hypothesis **H5**.

---

## 3. Empirical Results (Auto-Read From `results/diff_D01-mdlm-qwen-chem.json` & Telemetry)

### Positive Result — Clean Monotonic MDLM Convergence (Zero Overfitting)
| Optimizer Step | Epoch | Train NLL | Train PPL | Held-Out Val NLL (`n=273`) | Held-Out Val PPL | Peak VRAM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.63 | 4.9022 | 134.59 | 2.7842 | 16.19 | 3.02 GB |
| 200 | 1.25 | 2.7161 | 15.12 | 2.5123 | 12.33 | 3.02 GB |
| 300 | 1.88 | 2.3829 | 10.84 | 2.3443 | 10.43 | 3.02 GB |
| 400 | 2.50 | 2.3451 | 10.43 | 2.2575 | 9.56 | 3.02 GB |
| **480 (final)** | **3.00** | **2.2279** | **9.28** | **2.2383** | **9.38** | **3.02 GB** |

- Total training runtime: `2,581.8s` (`43m 02s` train; `51m 18s` wall-clock including tokenization & milestone saves). Final `eval_loss = 2.3174`.

### Honest Preliminary Negative Diagnostic (`n=32`, `t0=0.30`, `steps=32`, `temperature=0.6`)
Before launching full `1,800`-item sweeps, a 32-example pre-sweep diagnostic (`results/diag_D01_{uniform,surprisal}_t030_n32.json`) measured:
- **`diag_uniform_temp0.6` (`t0=0.30`):** `orig_lp = -1.3725` → `proj_lp = -1.8217` (**`delta = -0.4491` nats/tok**), `orig_pres = 93.75%` → `proj_pres = 87.50%`, `mean_edit = 9.3%`.
- **`diag_surprisal_temp0.6` (`t0=0.30`):** `orig_lp = -1.3725` → `proj_lp = -2.0309` (**`delta = -0.6584` nats/tok**), `orig_pres = 93.75%` → `proj_pres = 87.50%`, `mean_edit = 21.1%`.
- **Qualitative Inspection:** Outputs exhibited BPE subword-boundary splicing (`"Interpreting"` → `"   preting"`, `"equationting"`) and parallel adjacent-token repetition (`"need need"`, `"on on"`).

---

## 4. Artifacts & Next Steps
- **Local Checkpoints:** `D:\AI\diffusion-corrected-supervised-finetuning\checkpoints\diffusion\D01-mdlm-qwen-chem\{final,milestones/pct_010,pct_025,pct_050}`
- **Hugging Face Repo:** `https://huggingface.co/BurnyCoder/dsft-D01-mdlm-qwen-chem` (inside collection `BurnyCoder/diffusion-corrected-supervised-finetuning-d-sft-6b1b1371b071574f0cba8752`)
- **Next Session Priority:** Run the 9-condition discriminating SDEdit ablation (`temperature=0.0` vs `0.6`, `steps=64`, `alg=entropy`, contiguous span/suffix/full `t0=1.0` masking, `ReMDM`), and if needed train a converged `D01b` initialized from `Qwen/Qwen2.5-0.5B-Instruct` matching `dllm`'s 10-epoch `lr=1e-4` recipe and exact `1.5B-Instruct` chat template before full `T01`/`T02` sweeps and **Main (Ours)** `S02-chem-dsft-uniform`.
