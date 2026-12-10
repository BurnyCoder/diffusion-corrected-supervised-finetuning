"""
Global context:
TDD verification of exact benchmark dataset loading and zero train/test contamination
using `src/dsft/data/datasets.py` and `src/dsft/data/contamination.py`.
Ensures:
1. Exact verified dataset counts (Chemistry 1,800/600; MATH 7,962/1,024; OOD 83/1,320/500).
2. Zero synthetic leakage slips past exact or 13-gram detection.
3. Contamination report between real train and test splits is inspected cleanly.
"""

from __future__ import annotations

from dsft.config import get_config
from dsft.data.contamination import ContaminationChecker, extract_ngrams, normalize_for_decontamination
from dsft.data.datasets import (
    BenchmarkExample,
    load_chemistry_split,
    load_math_split,
    load_ood_math,
)


def test_dataset_exact_counts() -> None:
    """Verify packaged benchmark splits match our measured Stage 0/1 ground-truth counts."""
    cfg = get_config()
    fws = cfg.paths.fws_repo

    sci_train = load_chemistry_split(fws, "train")
    sci_test = load_chemistry_split(fws, "test")
    math_train = load_math_split(fws, "train")
    math_test = load_math_split(fws, "test")
    amc = load_ood_math(fws, "AMC")
    gsm8k = load_ood_math(fws, "GSM8K")
    math_ttt = load_ood_math(fws, "MATH-TTT")

    assert len(sci_train) == 1800
    assert len(sci_test) == 600
    assert sum(1 for ex in sci_train if ex.task_type.startswith("mcq")) == 1575
    assert sum(1 for ex in sci_test if ex.task_type.startswith("mcq")) == 525
    assert len(math_train) == 7962
    assert len(math_test) == 1024
    assert len(amc) == 83
    assert len(gsm8k) == 1320
    assert len(math_ttt) == 500


def test_contamination_checker_catches_exact_and_13gram_leak() -> None:
    """Confirm synthetic exact duplicates and embedded 13-gram paraphrases are caught."""
    eval_q = (
        "A reaction vessel contains exactly two moles of gaseous nitrogen dioxide "
        "at three hundred kelvin and equilibrium is established rapidly."
    )
    checker = ContaminationChecker([eval_q], ngram_size=13)

    # Local explanation: Candidate 0 is unrelated; candidate 1 is exact; candidate 2 shares a 13-gram.
    candidates = [
        "Compute the derivative of x cubed plus five x with respect to x.",
        eval_q.upper() + "!!!",
        "Prefix text: A reaction vessel contains exactly two moles of gaseous nitrogen dioxide at three hundred kelvin! Suffix text.",
    ]
    report = checker.check_texts(candidates)
    assert not report.is_clean
    assert report.exact_hits == 1
    assert report.ngram_hits == 1
    assert report.contaminated_indices == (1, 2)


def test_contamination_filter_removes_leaked_examples() -> None:
    """Verify `filter_examples` strips contaminated examples while preserving clean ones."""
    eval_q = "Find the smallest positive integer n such that n squared plus n plus forty one is composite."
    checker = ContaminationChecker([eval_q], ngram_size=13)
    cands = [
        BenchmarkExample(0, "open", "train", "open", "Clean?", "", "", "What is the boiling point of water?"),
        BenchmarkExample(1, "open", "train", "open", eval_q, "", "", eval_q),
    ]
    clean, report = checker.filter_examples(cands)
    assert len(clean) == 1
    assert clean[0].idx == 0
    assert report.exact_hits == 1


def test_chemistry_train_vs_test_upstream_overlap_detected_and_filtered() -> None:
    """
    Global context: Document and verify that `ContaminationChecker` catches the 7 exact
    molecule-question duplicates present in upstream `sci_data` train vs. test and strips
    them cleanly via `filter_examples` before diffusion rollout collection.
    """
    cfg = get_config()
    sci_train = load_chemistry_split(cfg.paths.fws_repo, "train")
    sci_test = load_chemistry_split(cfg.paths.fws_repo, "test")

    # Local explanation: Use exact-only check (`ngram_size=10_000`) to isolate true duplicate questions
    # from SciKnowEval's shared boilerplate question templates.
    checker = ContaminationChecker([ex.raw_question for ex in sci_test], ngram_size=10_000)
    clean_train, report = checker.filter_examples(sci_train)
    assert report.exact_hits == 7
    assert len(clean_train) == 1800 - 7
    # Local explanation: Re-checking the filtered split confirms zero exact test leakage.
    assert checker.check_texts([ex.raw_question for ex in clean_train]).exact_hits == 0
    assert normalize_for_decontamination("H2O + CO2 -> H2CO3!") == ["h2o", "co2", "h2co3"]
    assert len(extract_ngrams(["a"] * 15, n=13)) == 1
