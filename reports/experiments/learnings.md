# Master Learnings Log (`learnings.md`)

**Last Updated:** 2026-12-10  
Tracks every scientific, mathematical, data-integrity, and engineering insight learned from literature review, code audits, bugs, fixes, and experiments.

---

## 1. Learnings From Literature & Upstream Codebase Audit
1. **Discrete Masked Diffusion dominates Continuous Text Diffusion for symbolic reasoning:** Continuous embedding diffusion (Diffusion-LM, EdiText) suffers rounding collapse on exact LaTeX/chemical tokens (`\boxed{C}`, `Fe2O3`), whereas discrete absorbing masked diffusion (**MDLM** [arXiv:2406.07524](https://arxiv.org/abs/2406.07524), **DiffuLLaMA** [arXiv:2410.17891](https://arxiv.org/abs/2410.17891), **Dream 7B** [arXiv:2508.15487](https://arxiv.org/abs/2508.15487), **ReMDM** [arXiv:2503.00307](https://arxiv.org/abs/2503.00307)) operates directly in token space.
2. **Direct Upstream Reuse via `ZHZisZZ/dllm @ ca176752fbce`:** Auditing `ZHZisZZ/dllm` revealed that `A2DQwen2LMHeadModel` (defaulting literally to `Qwen/Qwen2.5-0.5B`), `MDLMTrainer`, `DreamTrainer`, and **`DreamSampler.infill()`** are already cleanly implemented under Apache-2.0. Cloning `external/dllm` and `external/finetuning-with-sampling` as pinned git submodules eliminated thousands of lines of error-prone custom code.
3. **Architecture Choice Trap Avoided (`Qwen2.5` vs. `Qwen3.5`):** Although `Qwen3.5-0.8B` / `2B` were pre-cached on disk, Qwen3.5 uses hybrid Gated DeltaNet recurrent layers that cannot be trivially converted to bidirectional masked diffusion, whereas `Qwen2.5` uses standard GQA Transformer attention proven in Dream 7B and `dllm/pipelines/a2d`.

## 2. Data Integrity & Statistical Methodology Discoveries
1. **Upstream `sci_data` Train/Test Molecule Duplicates:** TDD testing (`tests/test_contamination.py`) caught **7 exact duplicate molecule-question pairs** between upstream `sci_data/train_data.jsonl` and `test_data.jsonl` (differing only in shuffled MCQ distractors), plus 1,386 13-gram hits from SciKnowEval's shared question templates. **Fix:** Strip exact test matches from base rollout prompts and report both full (`n=600`) and strictly decontaminated (`n=593`) Chemistry accuracy.
2. **Exact Dataset Size Verification:** Measured `math_data/train.parquet` directly (`7,962` rows vs. prose mentions elsewhere) and verified Chemistry `1,800/600`, `AMC=83`, `GSM8K=1,320`, `MATH-TTT=500`.
3. **Eliminating Multi-Seed Pseudoreplication:** Adversarial Review #1 caught that pooling 3 seeds inside McNemar's test violates item independence. **Fix:** Per-seed exact McNemar + multi-seed cluster-paired item-level bootstrap (`cluster_paired_multiseed_bootstrap`).
4. **Gated `Idavidrein/gpqa` Transparency:** Checking Hub access before running `lm_eval` caught that `Idavidrein/gpqa` is gated; substituting open `allenai/ai2_arc` (`arc_challenge`, `n=1,172`) alongside stratified `cais/mmlu` (`20 × 57 = 1,140`) keeps all prior-retention evals 100% open and reproducible.

## 3. RTX 5070 (8 GB VRAM, Windows) Engineering Breakthroughs
1. **Exact Chunked `lm_head` Cross-Entropy (6.05× Speedup, 3.6× Lower VRAM):** Qwen2.5's `151,936`-token vocabulary caused standard `F.cross_entropy(logits)` to materialize `[B, L, 151936]` fp32 tensors (~2.5–4.8 GB), pushing training into slow Windows WDDM PCIe paging (`4.3s–25.8s/step`). Implementing exact gradient-checkpointed `chunked_lm_head_cross_entropy` (`src/dsft/memory_utils.py`, verified `loss_diff=4.8e-7`, `grad_diff=2.8e-9`) slashed `A2DQwen2-0.5B` peak reserved VRAM from **`9.78 GB` → `2.75 GB`** (`0.71s/step`) and brought full-parameter `bf16` `Qwen2.5-1.5B-Instruct` SFT to **`0.81s/example`** (~50–55 min for 2 epochs).
2. **Eliminating Log-Prob Scoring OOM (20× Lower VRAM):** `score_sequence_logprobs` initially OOM'd at `batch_size=16` by computing batched fp32 `log_softmax` (`3.7 GB`). Switching to `backbone` hidden states + per-row 256-token chunked `lm_head` `logsumexp` cut scoring VRAM to `0.2 GB`, unlocking `batch_size=24–32` generation at **`380.2 tok/s`** (`3.96 GB` VRAM).
3. **Early `.env` Loading Before `transformers` Import:** `huggingface_hub` binds `HF_HOME` at import time; moving `load_dotenv()` into `src/dsft/__init__.py` guarantees all models and datasets cache strictly under `D:\AI\hf_cache`.
4. **Windows POSIX `resource` Shim:** `external/dllm`'s unused GRPO code-reward module imports Unix-only `resource` at top-level import; injecting a 2-line Windows stub in `model_setup.py` keeps the pinned `external/dllm` submodule completely unmodified.
