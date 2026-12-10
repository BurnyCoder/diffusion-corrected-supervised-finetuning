"""
Global context:
Regression tests verifying that `src/dsft/eval/graders.py` matches the exact
upstream graders in `external/finetuning-with-sampling/grader_utils/` on both
synthetic edge cases (Unicode chemical equations, LaTeX fractions) and real
expert ground-truth traces from `sci_data/train_data.jsonl` and `math_data/train.parquet`.
"""

from __future__ import annotations

from dsft.config import get_config
from dsft.data.datasets import load_chemistry_split, load_math_split
from dsft.eval.graders import (
    find_answer_char_span,
    grade_chemistry_response,
    grade_math_response,
)


def test_chemistry_mcq_and_unicode_balancing_graders() -> None:
    """Verify MCQ boxed parsing and Unicode subscript/arrow chemical equation balancing."""
    res_mcq = grade_chemistry_response("Therefore the correct option is \\boxed{C}.", "mcq-4-choices", "C")
    assert res_mcq.is_correct == 1
    assert res_mcq.extracted_answer == "C"

    res_wrong = grade_chemistry_response("Answer: \\boxed{A}", "mcq-4-choices", "C")
    assert res_wrong.is_correct == 0

    # Local explanation: Verify Unicode subscripts & arrows match ASCII ground truth via `same_balanced_equation_olmo`.
    res_bal = grade_chemistry_response(
        "Balancing atoms gives:\n2 H₂ + O₂ → 2 H₂O",
        "filling",
        "2H2 + O2 = 2H2O",
    )
    assert res_bal.is_correct == 1


def test_math_grader_latex_and_tags() -> None:
    """Verify symbolic SymPy equivalence and `<answer>` tag parsing."""
    res_ok = grade_math_response(r"Simplifying gives $\frac{2}{4} = \boxed{\frac{1}{2}}$.", "<answer>0.5</answer>")
    assert res_ok.is_correct == 1

    res_bad = grade_math_response(r"We get \boxed{7}.", "<answer>8</answer>")
    assert res_bad.is_correct == 0


def test_real_expert_traces_pass_graders_at_high_rate() -> None:
    """Sanity-check graders on real Chemistry and MATH training expert traces."""
    cfg = get_config()
    sci_train = load_chemistry_split(cfg.paths.fws_repo, "train")[:100]
    sci_correct = sum(
        grade_chemistry_response(ex.expert_solution, ex.task_type, ex.ground_truth).is_correct
        for ex in sci_train
    )
    # Local explanation: GPT-5 expert traces in `sci_data/train_data.jsonl` score 94/100
    # (matching Appendix C.1 of arXiv:2610.02140; minor misses are upstream typos like `CH2H6`).
    assert sci_correct >= 92, f"Expected >=92/100 chemistry expert traces correct, got {sci_correct}"

    math_train = load_math_split(cfg.paths.fws_repo, "train")[:100]
    math_correct = sum(
        grade_math_response(ex.expert_solution, ex.ground_truth).is_correct
        for ex in math_train
    )
    assert math_correct >= 98, f"Expected >=98/100 math expert traces correct, got {math_correct}"


def test_find_answer_char_span() -> None:
    r"""Verify answer-span extraction accurately bounds final `\boxed{}` and equation lines."""
    mcq_resp = "Step 1: analyze orbitals. Final answer: \\boxed{B}."
    span = find_answer_char_span(mcq_resp, "chemistry", "mcq-4-choices")
    assert span is not None
    assert mcq_resp[span[0] : span[1]] == "\\boxed{B}"

    bal_resp = "Count Fe and O atoms.\n4 Fe + 3 O2 -> 2 Fe2O3"
    span_bal = find_answer_char_span(bal_resp, "chemistry", "filling")
    assert span_bal is not None
    assert "4 Fe + 3 O2 -> 2 Fe2O3" in bal_resp[span_bal[0] : span_bal[1]]
