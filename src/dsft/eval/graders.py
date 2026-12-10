r"""
Global context:
Direct verified wrapper around the exact task graders in pinned submodule
`external/finetuning-with-sampling @ b3af6462c3d9`:
- Chemistry MCQ: `grader_utils.sci_grader.parse_answer_gpqa` + `grade_answer`
- Chemistry equation balancing: `grader_utils.sci_grader.same_balanced_equation_olmo`
  (matching `eval_sci.py:190` verbatim; Unicode-normalizing superset of `same_balanced_equation`)
- Math & OOD Math: `grader_utils.math_parse_utils.{parse_answer,parse_answer_from_tag}`
  + `grader_utils.math_grader.grade_answer`
Also provides `find_answer_char_span()` used strictly by the pre-registered
`D-SFT-ReasoningOnly` ablation (Addendum 1.1) to freeze only the final answer span.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from dsft.config import REPO_ROOT


# Local explanation: Add pinned `external/finetuning-with-sampling` to `sys.path` once so its
# `grader_utils` package imports cleanly without copying or modifying upstream grader code.
_FWS_REPO = REPO_ROOT / "external" / "finetuning-with-sampling"
if str(_FWS_REPO) not in sys.path:
    sys.path.insert(0, str(_FWS_REPO))

from grader_utils import math_grader as _fws_math_grader  # noqa: E402
from grader_utils import math_parse_utils as _fws_math_parse  # noqa: E402
from grader_utils import sci_grader as _fws_sci_grader  # noqa: E402


@dataclass(frozen=True)
class GradeResult:
    """Standardized grading output across Chemistry, MATH, and OOD benchmarks."""

    extracted_answer: str | None
    ground_truth: str | None
    is_correct: int


def grade_chemistry_response(
    response: str, task_type: str, ground_truth: str
) -> GradeResult:
    """
    Global context: Grades one Chemistry L-3 response using the exact logic in
    `external/finetuning-with-sampling/eval_sci.py:185-193`.
    """
    # Local explanation: Branch identically on MCQ vs. chemical equation balancing (`filling`).
    if task_type.startswith("mcq"):
        extracted = _fws_sci_grader.parse_answer_gpqa(response)
        try:
            correct = int(bool(_fws_sci_grader.grade_answer(extracted, ground_truth)))
        except Exception:
            correct = 0
        return GradeResult(
            extracted_answer=extracted, ground_truth=ground_truth, is_correct=correct
        )

    # Local explanation: Use `same_balanced_equation_olmo` matching `eval_sci.py:190` verbatim.
    try:
        out = _fws_sci_grader.same_balanced_equation_olmo(response, ground_truth)
        return GradeResult(
            extracted_answer=out.get("equation_1"),
            ground_truth=ground_truth,
            is_correct=int(bool(out.get("same", False))),
        )
    except Exception:
        return GradeResult(
            extracted_answer=None, ground_truth=ground_truth, is_correct=0
        )


def grade_math_response(response: str, ground_truth_field: str) -> GradeResult:
    """
    Global context: Grades one MATH / AMC / GSM8K / MATH-TTT response using the exact
    logic in `eval_math.py:158-162` and `boost_math.py:341-343`.
    """
    # Local explanation: Extract predicted `\boxed{...}` and ground-truth `<answer>` or `\boxed{}`.
    extracted = _fws_math_parse.parse_answer(response)
    golden = _fws_math_parse.parse_answer_from_tag(ground_truth_field)
    try:
        correct = int(bool(_fws_math_grader.grade_answer(extracted, golden)))
    except Exception:
        correct = 0
    return GradeResult(
        extracted_answer=extracted, ground_truth=golden, is_correct=correct
    )


def grade_example_response(
    domain: str, task_type: str, response: str, ground_truth: str
) -> GradeResult:
    """Unified dispatcher grading any Chemistry, MATH, or OOD response."""
    # Local explanation: Route Chemistry vs. Math/OOD to their exact upstream graders.
    if domain == "chemistry":
        return grade_chemistry_response(response, task_type, ground_truth)
    return grade_math_response(response, ground_truth)


def find_answer_char_span(response: str, domain: str, task_type: str) -> tuple[int, int] | None:
    r"""
    Global context: Locate the character `(start, end)` span of the final answer
    (`\boxed{...}` or final equation line) so the pre-registered `D-SFT-ReasoningOnly`
    ablation can freeze only the final answer span while projecting the reasoning trace.
    """
    # Local explanation: For MCQ and Math, freeze the final `\boxed{...}` expression.
    if domain != "chemistry" or task_type.startswith("mcq"):
        boxed = _fws_math_parse.last_boxed_only_string(response)
        if boxed:
            start = response.rfind(boxed)
            if start >= 0:
                return (start, start + len(boxed))
        return None

    # Local explanation: For chemical equation balancing, freeze the final non-empty equation line.
    lines = list(re.finditer(r"[^\r\n]+", response))
    for match in reversed(lines):
        if ("=" in match.group(0)) or ("->" in match.group(0)) or ("→" in match.group(0)):
            return (match.start(), match.end())
    return None
