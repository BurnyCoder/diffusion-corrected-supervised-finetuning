# Auto-Generated Evaluation & Projection Tables

*Generated strictly from raw files in `results/` via `uv run python -m dsft.analysis.regenerate_all`.*

## Benchmark Evaluation Results

| Run | Domain | n | Accuracy (%) | 95% CI (%) | Decontam Acc (%) | Prior Retention (%) | KL / tok |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| `E00-base` | chemistry | 600 | 22.00 | [18.67, 25.50] | 22.26 | 52.55 | 0.0000 |

## Diffusion Meta-Model Training Runs

| Run | Init | Objective | Train Traces | Train Resp. Tokens | Val Traces | Final Eval Loss | Runtime (s) | Peak VRAM (GB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `D01-mdlm-qwen-chem` | `Qwen/Qwen2.5-0.5B` | `mdlm` | 5113 | 2070381 | 273 | 2.3174 | 2581.8 | 3.02 |

## Offline Data Transformation Diagnostics

| Mode | t0 | n | Orig Log-Prob | Proj Log-Prob | Delta Log-Prob | Answer Pres. (%) | Edit (%) | Runtime (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `diag_surprisal_temp0.6` | 0.3 | 32 | -1.3725 | -2.0309 | -0.6584 | 87.50 | 21.1 | 86.7 |
| `diag_uniform_temp0.6` | 0.3 | 32 | -1.3725 | -1.8217 | -0.4491 | 87.50 | 9.3 | 97.1 |
