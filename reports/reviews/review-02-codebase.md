# Adversarial NeurIPS-Style Review #2: Codebase, Math & Hardware Pre-Flight Audit

**Date:** 2026-12-10  
**Scope Audited:** Complete `src/dsft/` package, `scripts/check_vram.py`, `tests/` (22 tests), `docs/`, and pinned submodules (`external/dllm @ ca176752fbce`, `external/finetuning-with-sampling @ b3af6462c3d9`) **strictly prior to starting any model training or benchmark evaluation**.  
**Audit Independence:** Fresh line-by-line review verifying mathematical correspondence to upstream papers/repos, absence of reward hacking or data leakage, Windows/8 GB VRAM reliability, and code security/maintainability.

---

## Overall Verdict
**Strong Accept (Ready for Stage 3 GPU Runs).**  
Every mathematical claim in `reports/preregistration.md` maps directly to tested, pinned upstream implementations (`dllm`, `finetuning-with-sampling`, `trl`, `lm_eval`, `scipy`, `statsmodels`) with minimal, verified wrappers and **22/22 passing pytest checks**. Five real bugs/risks were caught during Stage 2 TDD & hardware pre-flight profiling and fixed before any experiment ran.

---

## Issues Caught & Fixed During Stage 2 Audit

### 1. Upstream Data Leakage Discovery in `sci_data` (Data Integrity — High Impact)
- **Finding:** `tests/test_contamination.py` discovered **7 exact duplicate molecule questions** between upstream `external/finetuning-with-sampling/sci_data/train_data.jsonl` and `test_data.jsonl` (identical SMILES & chemical property question, differing only in shuffled MCQ distractors), plus 1,386 13-gram template hits from shared SciKnowEval phrasing.
- **Resolution:**
  - `cmd_rollouts()` strips all exact test/OOD matches from `sci_train` / `math_train` and strips all exact + 13-gram test/OOD matches from auxiliary open prompts before sampling $\mathcal{D}_{\text{base}}$.
  - `evaluate_benchmark()` transparently computes and persists **both** full Chemistry accuracy (`n=600`, exact parity with `arXiv:2610.02140`) AND strictly decontaminated accuracy (`n=593`, excluding the 7 upstream duplicates).

### 2. Multi-Gigabyte Qwen2.5 Logits Bottleneck on 8 GB VRAM (Performance & Reliability — Critical)
- **Finding:** `scripts/check_vram.py` revealed that standard `lm_head` cross-entropy materializes `[B, L, 151936]` fp32 logits (~2.5–4.8 GB), pushing both `A2DQwen2-0.5B` (`9.78 GB` reserved) and `Qwen2.5-1.5B-Instruct` (`11.43 GB` reserved) into Windows WDDM shared-memory PCIe thrashing (`4.3s–25.8s/step`).
- **Resolution:** Implemented shared `src/dsft/memory_utils.py:chunked_lm_head_cross_entropy` computing exact gradient-checkpointed `lm_head` cross-entropy strictly on active tokens (`masked_mask` in MDLM; completion `labels != -100` in SFT) in 256-token chunks.
  - Verified mathematical & gradient equivalence: `loss_diff = 4.77e-7`, `grad_diff = 2.79e-9` (covered by `test_chunked_lm_head_ce_matches_full_cross_entropy`).
  - `A2DQwen2-0.5B` (`bs=2, seq_len=1536`) dropped from **`9.78 GB` → `2.75 GB`** reserved VRAM and accelerated **6.05× (`4.31s` → `0.71s/step`)**.
  - `Qwen2.5-1.5B-Instruct` full-parameter `bf16` SFT (`seq_len=640`) dropped to **`0.136s fwd + 0.674s bwd = 0.81s/example`** (~50–55 min for a full 2-epoch Chemistry SFT run).

### 3. Early `HF_HOME` Import Ordering Bug (Environment Hygiene — Major)
- **Finding:** Importing `transformers` before `load_dotenv()` caused `huggingface_hub` to freeze `HF_HUB_CACHE` to `C:\Users\Happy\.cache\huggingface\hub` instead of `D:\AI\hf_cache`.
- **Resolution:** Added immediate `.env` loading inside `src/dsft/__init__.py` and moved cached Qwen2.5 weights to `D:\AI\hf_cache\hub` + added `hf-xet` for fast Xet Hub transfers.

### 4. Edge-Case Guards in Discrete SDEdit & Log-Prob Scoring (Correctness — Moderate)
- **Finding 1:** `out[i, -len(r):]` in `infill_masked_responses` would slice the entire prompt tensor if `len(r) == 0` (`-0:` in Python). Fixed with explicit `if len(r) > 0 else []` guard.
- **Finding 2:** `score_sequence_logprobs` requires `len(p_ids) >= 1` for exact `c - 1` logit alignment; added explicit assertion guarding against empty prompts.
- **Finding 3:** Verified `trl==0.25.1` `SFTTrainer(completion_only_loss=True)` actually masks prompt tokens to `-100` and cleanly resumes checkpoints (`test_trl_sft_completion_only_loss_and_resume`).

---

## Independent Verification Checklist (Zero Reward Hacking / Zero Misuse)
- [x] **No test-set peeking:** `project_dataset_with_diffusion` operates strictly on training splits; $t_0^*$ selection uses training-set $(\Delta\bar{\ell}_{\text{base}}, R_{\text{pres}})$ diagnostics only.
- [x] **No silent answer leakage:** `D-SFT-Uniform`, `D-SFT-Surprisal`, and `D-SFT-ReMDM` never inspect ground-truth answers; `D-SFT-BoK` and `D-SFT-ReasoningOnly` are cleanly isolated in separate modes and JSON records.
- [x] **Exact upstream math correspondence:**
  - `A2DQwen2LMHeadModel` bidirectionality verified (`diff_pos0 > 1e-5` in `test_a2d_qwen2_is_truly_bidirectional`).
  - MDLM `1/t` weight and antithetic stratification verified (`test_antithetic_timestep_stratification_and_mdlm_weight`).
  - ReMDM Eq. (3) unmasked carry-over + confidence-weighted remasking verified (`test_remdm_edit_responses_conf_and_loop`).
  - Chemistry & Math graders match `external/finetuning-with-sampling` verbatim (real GPT-5 expert traces score `94/100` Chemistry, `100/100` MATH).
- [x] **Security & Credentials:** `.env` gitignored and never staged; zero hardcoded tokens or `trust_remote_code=True` calls anywhere in `src/dsft/`.
- [x] **Single-Command Regeneration:** `test_regenerate_all_end_to_end_smoke` confirms `dsft.analysis.regenerate_all` reproduces tables, LaTeX macros, PNG/PDF figures, and `docs/data/summary.json` solely from raw files.
