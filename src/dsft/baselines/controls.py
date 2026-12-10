r"""
Global context:
Causal and confounder control dataset generators specified in `reports/preregistration.md`:
1. `Control-RandomMask-Noise`: Corrupts the same token edit fraction as D-SFT by
   replacing randomly selected response tokens with random in-corpus vocabulary tokens
   (no diffusion prior $D_\phi$), ruling out generic noise/augmentation regularization (H3).
2. `Control-LengthMatched`: Truncates/aligns raw expert responses to match the empirical
   token-length distribution of projected traces (preserving the final answer line when
   possible), ruling out trace-length confounding.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from dsft.data.datasets import BenchmarkExample
from dsft.eval.graders import grade_example_response
from dsft.logging_utils import append_jsonl_durable, load_jsonl


def build_random_noise_control(
    examples: list[BenchmarkExample],
    tokenizer_name: str,
    target_edit_fraction: float,
    output_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Global context: Generates `Control-RandomMask-Noise` by swapping `target_edit_fraction`
    of tokens in each expert trace with tokens sampled uniformly from the empirical
    response-token pool (same vocabulary, zero learned base-manifold prior).
    """
    # Local explanation: Build empirical response token pool from the training traces themselves.
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    rng = random.Random(seed)

    encoded = [tokenizer.encode(ex.expert_solution, add_special_tokens=False) for ex in examples]
    token_pool = [tok for seq in encoded for tok in seq]
    if not token_pool:
        raise ValueError("Empty token pool in `build_random_noise_control`.")

    if output_path.exists():
        output_path.unlink()

    for ex, seq in zip(examples, encoded):
        corrupted = list(seq)
        k = max(1, int(round(target_edit_fraction * len(corrupted)))) if corrupted else 0
        positions = rng.sample(range(len(corrupted)), k=min(k, len(corrupted))) if k else []
        for pos in positions:
            corrupted[pos] = rng.choice(token_pool)
        text = tokenizer.decode(corrupted, skip_special_tokens=True)
        grade = grade_example_response(ex.domain, ex.task_type, text, ex.ground_truth)
        append_jsonl_durable(
            output_path,
            {
                "idx": ex.idx,
                "domain": ex.domain,
                "task_type": ex.task_type,
                "mode": "control_random_noise",
                "prompt": ex.prompt,
                "expert_solution": ex.expert_solution,
                "response": text,
                "ground_truth": ex.ground_truth,
                "edit_fraction": round(len(positions) / max(1, len(corrupted)), 4),
                "proj_is_correct": int(grade.is_correct),
            },
        )

    rows = load_jsonl(output_path)
    return {
        "output_path": str(output_path),
        "mode": "control_random_noise",
        "count": len(rows),
        "target_edit_fraction": target_edit_fraction,
        "proj_preservation_rate": sum(r["proj_is_correct"] for r in rows) / max(1, len(rows)),
    }


def build_length_matched_control(
    examples: list[BenchmarkExample],
    reference_jsonl: Path,
    tokenizer_name: str,
    output_path: Path,
) -> dict[str, Any]:
    """
    Global context: Generates `Control-LengthMatched` by matching each raw expert trace's
    token length to the corresponding trace in `reference_jsonl` (keeping the tail answer
    line intact when truncating) to isolate sequence-length confounders.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    ref_rows = {int(r["idx"]): str(r["response"]) for r in load_jsonl(reference_jsonl)}
    if output_path.exists():
        output_path.unlink()

    for ex in examples:
        raw_ids = tokenizer.encode(ex.expert_solution, add_special_tokens=False)
        ref_text = ref_rows.get(ex.idx, ex.expert_solution)
        target_len = max(16, len(tokenizer.encode(ref_text, add_special_tokens=False)))

        if len(raw_ids) <= target_len:
            matched_ids = raw_ids
        else:
            # Local explanation: Keep first `(target_len - 24)` reasoning tokens + final 24 answer tokens.
            tail_keep = min(24, target_len // 2)
            head_keep = target_len - tail_keep
            matched_ids = raw_ids[:head_keep] + raw_ids[-tail_keep:]

        text = tokenizer.decode(matched_ids, skip_special_tokens=True)
        grade = grade_example_response(ex.domain, ex.task_type, text, ex.ground_truth)
        append_jsonl_durable(
            output_path,
            {
                "idx": ex.idx,
                "domain": ex.domain,
                "task_type": ex.task_type,
                "mode": "control_length_matched",
                "prompt": ex.prompt,
                "expert_solution": ex.expert_solution,
                "response": text,
                "ground_truth": ex.ground_truth,
                "matched_tokens": len(matched_ids),
                "proj_is_correct": int(grade.is_correct),
            },
        )

    rows = load_jsonl(output_path)
    return {
        "output_path": str(output_path),
        "mode": "control_length_matched",
        "count": len(rows),
        "proj_preservation_rate": sum(r["proj_is_correct"] for r in rows) / max(1, len(rows)),
    }
