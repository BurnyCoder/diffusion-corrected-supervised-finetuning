"""
Global context:
Exact and 13-gram normalized substring contamination detector enforcing zero
train/rollout overlap against all held-out test and OOD evaluation benchmarks.
Modeled directly on GPT-3 (Brown et al., 2020) and `EleutherAI/lm-evaluation-harness`
decontamination (`lm_eval/decontamination/decontaminate.py`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from dsft.data.datasets import BenchmarkExample


# Local explanation: Regex stripping punctuation and collapsing whitespace for robust n-gram matching.
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_for_decontamination(text: str) -> list[str]:
    """Lowercase text, strip punctuation, and return normalized alphanumeric word tokens."""
    # Local explanation: Lowercase and split on non-alphanumeric boundaries.
    cleaned = _NON_ALNUM_RE.sub(" ", text.lower()).strip()
    return cleaned.split() if cleaned else []


def extract_ngrams(tokens: list[str], n: int = 13) -> set[tuple[str, ...]]:
    """Return all contiguous word n-grams (or full sequence tuple if shorter than `n`)."""
    # Local explanation: Short prompts still get exact normalized matching via their full tuple.
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


@dataclass(frozen=True)
class ContaminationReport:
    """Summary of exact and n-gram overlap hits between candidate train/rollout data and eval sets."""

    total_candidates: int
    total_eval_items: int
    exact_hits: int
    ngram_hits: int
    contaminated_indices: tuple[int, ...]

    @property
    def is_clean(self) -> bool:
        """Return True iff zero exact and zero n-gram contamination hits were detected."""
        # Local explanation: Any exact or n-gram overlap fails the strict zero-leakage check.
        return len(self.contaminated_indices) == 0


class ContaminationChecker:
    r"""
    Global context: Pre-indexes all evaluation questions (exact normalized strings +
    13-gram word sets) so any rollout or training corpus can be verified or filtered
    in $O(N \cdot L)$ time before training begins.
    """

    def __init__(self, eval_texts: Iterable[str], ngram_size: int = 13) -> None:
        # Local explanation: Build exact-string set and inverted n-gram index across all eval items.
        self.ngram_size = ngram_size
        self._eval_exact: set[str] = set()
        self._eval_ngrams: set[tuple[str, ...]] = set()
        self._eval_count = 0

        for text in eval_texts:
            tokens = normalize_for_decontamination(text)
            if not tokens:
                continue
            self._eval_count += 1
            self._eval_exact.add(" ".join(tokens))
            # Local explanation: Only add n-grams of length >= `ngram_size` (or full short query >= 6 words).
            if len(tokens) >= ngram_size:
                self._eval_ngrams.update(extract_ngrams(tokens, ngram_size))
            elif len(tokens) >= 6:
                self._eval_ngrams.add(tuple(tokens))

    def check_texts(self, candidate_texts: list[str]) -> ContaminationReport:
        """Scan candidate train/rollout texts and return exact + n-gram overlap diagnostics."""
        # Local explanation: Check each candidate for exact normalized equality or 13-gram hit.
        exact_hits = 0
        ngram_hits = 0
        contaminated: list[int] = []

        for idx, text in enumerate(candidate_texts):
            tokens = normalize_for_decontamination(text)
            if not tokens:
                continue
            norm_str = " ".join(tokens)
            hit_exact = norm_str in self._eval_exact
            hit_ngram = False
            if not hit_exact:
                cand_grams = extract_ngrams(tokens, self.ngram_size)
                if any(g in self._eval_ngrams for g in cand_grams):
                    hit_ngram = True
            if hit_exact:
                exact_hits += 1
                contaminated.append(idx)
            elif hit_ngram:
                ngram_hits += 1
                contaminated.append(idx)

        return ContaminationReport(
            total_candidates=len(candidate_texts),
            total_eval_items=self._eval_count,
            exact_hits=exact_hits,
            ngram_hits=ngram_hits,
            contaminated_indices=tuple(contaminated),
        )

    def filter_examples(
        self, candidates: list[BenchmarkExample]
    ) -> tuple[list[BenchmarkExample], ContaminationReport]:
        """Remove any contaminated examples and return `(clean_examples, report)`."""
        # Local explanation: Run check on `raw_question` (free of shared wrapper prompt boilerplate).
        report = self.check_texts([ex.raw_question for ex in candidates])
        bad = set(report.contaminated_indices)
        clean = [ex for i, ex in enumerate(candidates) if i not in bad]
        return clean, report
