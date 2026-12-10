# Adversarial NeurIPS-Style Review #1: Literature, Preregistration & Run Matrix

**Date:** 2026-12-10  
**Scope Audited:** `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, `README.md` (at commit `f0e95bf`, strictly **pre-results**).  
**Reviewer Persona:** Skeptical NeurIPS Area Chair / Methodology Reviewer (focusing on statistical validity, confounders, mathematical fidelity to upstream papers/code, and citation accuracy).

---

## Overall Verdict (Pre-Results Audit)
**Borderline Accept → Strong Accept after 4 Pre-Results Fixes.**  
The core hypothesis (replacing sequential MCMC projection sampling with an amortized discrete masked diffusion meta-model trained on $p_{\text{base}}$ rollouts) is scientifically clear, well-motivated, and grounded in verified upstream codebases (`ZHZisZZ/dllm`, `aakaran/finetuning-with-sampling`, `kuleshov-group/mdlm`, `kuleshov-group/remdm`). The pre-results preregistration with explicit falsification rules and the identical-init `OLMo-2-0425-1B-Instruct` cross-model causal control are major strengths. However, **four substantive methodological/technical flaws** were identified before coding and must be corrected immediately.

---

## Major Issues Found & Required Fixes

### Issue 1 (Statistical Rigor — Critical): Multi-Seed Pseudoreplication Risk in McNemar's Test
- **Location:** `reports/preregistration.md`, Section 3 (`H2`) & Section 4.
- **Critique:** The preregistration proposes *"exact two-sided McNemar's test on binary item correctness... across $\ge 3$ random seeds"*. Pooling 3 seeds of the same $n=600$ test items into $1{,}800$ pairs violates McNemar's independence assumption (pseudoreplication, [Lones, 2021](https://arxiv.org/abs/2108.02497)) and artificially deflates $p$-values.
- **Required Fix:** Use exact McNemar's test strictly **per matched seed** on the $n$ independent test items; for multi-seed aggregate inference, use a **cluster-paired item-level bootstrap** ($B=10{,}000$) over per-item mean differences $\Delta_i = \bar{a}_{A,i} - \bar{a}_{B,i}$ ($i = 1, \dots, n$), keeping the effective sample size strictly at $n$ items!

### Issue 2 (Methodological Fidelity — Major): Exact `block_num` Mismatch vs. `boost_sci.py`
- **Location:** `reports/planned-runs.md`, Table 3 (`T06-chem-mcmc`).
- **Critique:** `planned-runs.md` specified `block_num=32` for Chemistry MCMC (`T06-chem-mcmc`). Direct audit of `external/finetuning-with-sampling/scripts/boost_sci.sh` and `boost_sci.py:278` shows that the official Chemistry script runs `--block_num 58` (`jump_size = 1856 // 58 = 32` tokens/block), whereas `boost_math.py:284` uses `--block_num 32` (`jump_size = 58`). Silently changing `block_num` for Chemistry would weaken apples-to-apples fidelity to the paper.
- **Required Fix:** Update `T06-chem-mcmc` to match `boost_sci.py` (`block_num=58`, `mcmc_steps=10`, `max_new_tokens=1856`), while logging exact runtime & acceptance statistics (and documenting transparently if any compute-matched budget subset is also compared on Math).

### Issue 3 (Confounder Control — Major): Cross-Model Control (`D02-mdlm-olmo`) Token-Budget & Formatting Confound
- **Location:** `reports/preregistration.md` Section 2.1 & `reports/planned-runs.md` Table 2 (`D02-mdlm-olmo-chem`).
- **Critique:** Matching only the *number of rollouts* between `Qwen2.5-1.5B-Instruct` (`R01`) and `OLMo-2-0425-1B-Instruct` (`R02`) does not guarantee equal *training tokens* if OLMo generates systematically shorter or longer responses. A difference in total training tokens seen by $D_\phi^{\text{OLMo}}$ vs. $D_\phi^{\text{Qwen}}$ would confound the causal claim in **H3**.
- **Required Fix:** Enforce **matched total response tokens AND matched optimizer steps** between `D01` and `D02` (by packing/truncating or sampling extra rollouts if needed so both see the same token budget within $\pm 2\%$), and explicitly report rollout length & `\boxed{}` format rates of `R01` vs. `R02`.

### Issue 4 (Experimental Discriminating Power — Moderate): Answer-Token Corruption Under Unfiltered Uniform Masking
- **Location:** `reports/preregistration.md` Section 3 (`H1`) & `reports/planned-runs.md` Table 3.
- **Critique:** Under `D-SFT-Uniform` at $t_0 \in \{0.30, 0.50\}$, the single answer token inside `\boxed{A}` (or final balanced equation) is masked with probability $t_0$. Since $D_\phi^{\text{Qwen}}$ is trained purely on $p_{\text{base}}$ rollouts (without knowing the ground-truth answer to hard Chemistry problems), masking the final answer token causes mechanical answer flips that conflate *reasoning-manifold projection* with *corrupting the target label*.
- **Required Fix:** Keep pure unfiltered `D-SFT-Uniform` unchanged (so H1 honestly tests raw unfiltered discrete SDEdit), AND pre-register a clean **Answer-Span-Protected ablation (`D-SFT-ReasoningOnly`)** that freezes only the final extracted answer line/span while applying discrete SDEdit to the reasoning chain—strictly separated from both pure unfiltered `D-SFT-Uniform` and rejection-filtered `D-SFT-BoK`.

---

## Minor Checks & Citation / Fact-Check Audit
- **Verified Exact Dataset Counts:** `sci_train=1,800` (`1,575` MCQ + `225` filling), `sci_test=600` (`525` MCQ + `75` filling), `math_train=7,962`, `math_test=1,024`, `AMC=83`, `GSM8K=1,320`, `MATH-TTT=500`. Matches local submodule files verbatim.
- **Verified arXiv Citations & Equations:**
  - Checked `arXiv:2610.02140` (I-projection formula, Appendix B `61.8%` vs `57.33%`, Appendix C.1 `~94-96%`, Appendix C.2 cost formula $\frac{N_{\text{MCMC}} T^2}{4B}$). All accurate.
  - Checked `arXiv:2602.06964` (rectified flow $z_t = (1-t)z_0 + t\epsilon$, velocity $u = \epsilon - z_0$, `sample_on_manifold` SDEdit $u=0.5$, 20 steps). Accurate.
  - Checked `arXiv:2406.07524` (MDLM weight $-\alpha'_t / (1 - \alpha_t) = 1/t$ for linear schedule $\alpha_t = 1 - t$; verified against `external/dllm/dllm/core/schedulers/alpha.py:88`). Accurate.
  - Checked `arXiv:2508.15487` (Dream 7B Qwen2.5 init + 1-token shift + CART geometric weight), `arXiv:2503.00307` (ReMDM), `arXiv:2509.04259` (RL's Razor), `arXiv:2508.05629` (DFT), `arXiv:2509.23753` (ASFT), `arXiv:2505.16984` (UFT), `arXiv:2601.18734` (OPSD), `arXiv:2506.09018` (Edit Flows), `arXiv:2502.19765` (EdiText), `arXiv:2407.15595` (Discrete Flow Matching). All verified!
- **One Minor Math Notation Clarification:** In `literature-review.md` Section 4, clarify that `MDLM` defines $\alpha_t$ as the *unmasked/survival probability* ($\alpha_0 = 1, \alpha_1 = 0$, so $1 - \alpha_t = t$ is the mask probability, $\alpha'_t = -1$, giving $w(t) = -\alpha'_t/(1-\alpha_t) = 1/t > 0$)—already mathematically consistent, worth verifying in code tests (`test_mdlm_math.py`)!

---

## Resolution Checklist (Applied Pre-Results)
- [x] Fix Issue 1: Update `reports/preregistration.md` Section 4 with per-seed exact McNemar + cluster-paired item-level bootstrap (Addendum 1.1, strictly pre-results).
- [x] Fix Issue 2: Update `reports/planned-runs.md` `T06-chem-mcmc` to `block_num=58` (matching `boost_sci.py`) and note `block_num=32` for Math (matching `boost_math.py`).
- [x] Fix Issue 3: Require matched total response tokens ($\pm 2\%$) and identical optimizer steps for `D01` vs. `D02` in `reports/preregistration.md` & `reports/planned-runs.md`.
- [x] Fix Issue 4: Add `D-SFT-ReasoningOnly` (answer-span frozen during SDEdit) cleanly as a distinct pre-registered ablation in `reports/preregistration.md` & `reports/planned-runs.md`.
