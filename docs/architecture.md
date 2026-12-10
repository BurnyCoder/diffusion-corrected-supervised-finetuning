# Architecture Documentation (`dsft`)

## High-Level Data Flow

```mermaid
flowchart TD
    ENV[".env + DSFTConfig<br/>(src/dsft/config.py)"] --> DATA["Benchmark Loaders + 13-gram Decontamination<br/>(src/dsft/data/{datasets,contamination}.py)"]
    DATA --> ROLL["Resumable Base Rollout Sampler<br/>(src/dsft/data/rollouts.py)"]
    ROLL --> DIFF["A2DQwen2 + StratifiedMDLMTrainer / DreamTrainer<br/>(src/dsft/diffusion/{model_setup,train_diffusion}.py)<br/>imports external/dllm @ ca176752fbce"]
    DIFF --> PROJ["Discrete SDEdit Projection Operators<br/>Uniform | Surprisal | ReasoningOnly | ReMDM | BoK<br/>(src/dsft/diffusion/sdedit_project.py)"]
    DATA --> BASE["Baselines & Causal Controls<br/>Prompt-Rewrite (k=0) | Matched MCMC | RandomNoise | LengthMatched<br/>(src/dsft/baselines/)"]
    PROJ --> SFT["Full-Param bf16 SFT & KL-Reg SFT<br/>(src/dsft/training/sft_trainer.py)<br/>imports trl.SFTTrainer"]
    BASE --> SFT
    SFT --> EVAL["Benchmark Eval + Pass@k + KL Drift + Prior Retention<br/>(src/dsft/eval/{graders,evaluate,prior_retention}.py)<br/>imports external/finetuning-with-sampling & lm_eval"]
    EVAL --> REGEN["Single-Command Regeneration<br/>(src/dsft/analysis/regenerate_all.py)"]
    REGEN --> OUT["reports/generated/{tables.md,metrics.tex}<br/>reports/figures/*.{png,pdf}<br/>docs/data/summary.json"]
```

## Module Responsibilities

- **`src/dsft/pipeline.py`:** Thin CLI orchestrator dispatching modular phases (`rollouts`, `train-diffusion`, `project`, `prompt-rewrite`, `mcmc`, `train-sft`, `eval`, `prior-retention`, `regenerate`).
- **`src/dsft/diffusion/model_setup.py`:** Windows-compatible import guard for `external/dllm @ ca176752fbce`, programmatic `Qwen2.5` → `A2DQwen2LMHeadModel` conversion, and safe `<|mask|>` embedding initialization inside Qwen2.5's padded `151936` vocabulary table.
- **`src/dsft/diffusion/train_diffusion.py`:** `StratifiedMDLMTrainer` & `StratifiedDreamTrainer` subclassing `dllm.MDLMTrainer` / `dllm.DreamTrainer` with MDLM antithetic stratified timestep sampling (`kuleshov-group/mdlm`), real `attention_mask` collator (`label_pad_token_id=-100`), fractional scaling checkpoints (10/25/50/100%), and live JSONL telemetry.
- **`src/dsft/diffusion/sdedit_project.py`:** Wraps `DreamSampler.infill()` for `Uniform`, `Surprisal`, `ReasoningOnly`, and `BoK` discrete SDEdit, and directly ports `kuleshov-group/remdm`'s `remdm-conf` & `remdm-loop` transition kernels onto `A2DQwen2` logits.
- **`src/dsft/training/sft_trainer.py` & `dashboard_server.py`:** Full-parameter `bf16` SFT via `trl.SFTTrainer(completion_only_loss=True)`, 4-bit-reference `KLRegularizedSFTTrainer`, Hugging Face collection upload helper, and live auto-refreshing FastAPI/Plotly monitoring UI.
- **`src/dsft/analysis/{stats,figures,regenerate_all}.py`:** Strict single-source regeneration using `scipy.stats.bootstrap`, `statsmodels` exact McNemar, cluster-paired multi-seed bootstrap, Holm-Bonferroni correction, and Matplotlib/Seaborn vector plots.
