# Experiment `E00-base`: Frozen Base Model Anchor (`Qwen/Qwen2.5-1.5B-Instruct`)

**Date:** 2026-12-10  
**Tag:** `[PRE-REGISTERED]`  
**Model:** `Qwen/Qwen2.5-1.5B-Instruct` (frozen, zero finetuning)  
**Raw Files:** `results/eval_E00-base_chemistry.json`, `results/prior_E00-base.json`

## Configuration
- **Chemistry L-3 Eval:** `n=600` (`525` 4-choice MCQ + `75` chemical equation balancing), `temperature=0.6`, `max_new_tokens=1536`, `batch_size=24`, `seed=42`, exact upstream graders (`parse_answer_gpqa` + `grade_answer`, `same_balanced_equation_olmo`).
- **Prior-Capability Retention (`lm_eval`):** Stratified `mmlu` (`20` items × `57` subjects = `1,140` items) + full `arc_challenge` (`n=1,172`).

## Results (Auto-Regenerated From `results/`)
- **Chemistry L-3 Accuracy (`n=600`):** **`22.00%`** (`95% CI: [18.67%, 25.50%]`)
- **Strictly Decontaminated Chemistry (`n=593`):** **`22.26%`**
- **Subtask Breakdown:**
  - `mcq-4-choices` (`n=525`): **`24.76%`** (near 25% chance on graduate-level SMILES/logD/solubility tasks)
  - `filling` (equation balancing, `n=75`): **`2.67%`** (`2/75`)
- **Prior-Capability Retention Mean:** **`52.55%`**
  - `mmlu`: **`61.67% ± 1.36%`**
  - `arc_challenge`: **`43.43% ± 1.45%`**
- **Generation Diagnostics:** Mean response length `518.55` tokens, mean self log-prob `-0.5086` nats/token, empirical reverse KL `0.0000`.
- **Wall-Clock:** Chemistry `n=600` in `49m 16s`; Prior Retention `n=2,312` in `10m 48s` (first-time MMLU download; `31s` for all 1,172 ARC items once cached).

## Scientific Interpretation
`Qwen/Qwen2.5-1.5B-Instruct` exhibits strong general prior knowledge (`61.67%` MMLU, `43.43%` ARC-Challenge) while struggling dramatically on SciKnowEval Chemistry L-3 (`22.00%` overall, `2.67%` equation balancing). This establishes an ideal high-contrast regime for testing whether **D-SFT (Ours)** learns new Chemistry reasoning while preserving general MMLU/ARC capabilities better than off-policy `Vanilla-SFT`.
