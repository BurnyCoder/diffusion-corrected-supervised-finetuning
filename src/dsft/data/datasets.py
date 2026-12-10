"""
Global context:
Benchmark dataset loader reusing the exact datasets and prompt templates from
`external/finetuning-with-sampling @ b3af6462c3d9` (arXiv:2610.02140):
- SciKnowEval Chemistry L-3 (`sci_data/{train_data,test_data}.jsonl`: 1,800 / 600)
- MATH Levels 3-5 (`math_data/{train,test}.parquet`: 7,962 / 1,024)
- OOD Math (`ood_data/{AMC.json,GSM8K.jsonl,MATH-TTT.json}`: 83 / 1,320 / 500)
Ref: `external/finetuning-with-sampling/{boost_sci,eval_sci,boost_math,eval_math,eval_ood_math}.py`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

# Local explanation: Exact verbatim Chemistry prompt templates from `boost_sci.py:254-258` and `eval_sci.py:80-84`.
MCQ_PROMPT = (
    "You are an expert chemist. Given a question and four options, think step by step, "
    "and then return the correct letter: A, B, C, or D. The last line of your response "
    "should be of the following format: '\\boxed{{$LETTER}}' (without quotes) where "
    "LETTER is one of ABCD (ex. '\\boxed{{A}}').\n"
)
MCQ_COT = (
    "\n\nExplain your reasoning, thinking step by step, and return your final answer "
    "within \\boxed{{}}."
)
BALANCE_PROMPT = (
    "You are an expert chemist. Given a chemical equation, please balance the equation "
    "and maintain the order of reactants and products as given. Here is a unbalanced "
    "chemical equation:\n"
)
BALANCE_COT = (
    "\nExplain your reasoning, thinking step by step, and return the balanced equation "
    "on one line. Keep reactants and products in the SAME ORDER as provided."
)

# Local explanation: Exact verbatim Math prompt templates from `boost_math.py:260-262` and `eval_math.py:72-74`.
MATH_PROMPT = "You are an expert mathematician. Can you solve the following math problem? "
MATH_COT = (
    "\n\nExplain your reasoning, thinking step by step, and return your final answer "
    "within \\boxed{{}}."
)


@dataclass(frozen=True)
class BenchmarkExample:
    """
    Global context: Unified schema across Chemistry, MATH, and OOD benchmarks so
    rollout sampling, diffusion SDEdit, MCMC, SFT, and evaluation share one contract.
    """

    idx: int
    domain: Literal["chemistry", "math", "ood_amc", "ood_gsm8k", "ood_math_ttt", "open"]
    split: Literal["train", "test"]
    task_type: str
    prompt: str
    expert_solution: str
    ground_truth: str
    raw_question: str


def extract_unbalanced_from_question(question: str) -> str:
    """
    Global context: Reproduces `boost_sci.py:263` (`extract_unbalanced_from_question`)
    to extract the raw equation line from SciKnowEval chemical-balancing items.
    """
    # Local explanation: Scan lines in order and return the first line containing `=` or `->`.
    for line in question.splitlines():
        if ("=" in line) or ("->" in line):
            return line.strip()
    return question.strip()


def format_chemistry_prompt(row: dict) -> tuple[str, str, str]:
    """
    Global context: Formats one SciKnowEval Chemistry L-3 JSON row identically to
    `boost_sci.py:316-328` and `eval_sci.py:138-150`.
    Returns `(formatted_prompt, task_type, ground_truth)`.
    """
    # Local explanation: Distinguish 4-choice MCQ from chemical equation balancing (`filling`).
    task_type = str(row["type"])
    if task_type.startswith("mcq"):
        labels = row["choices"].get("label", [])
        texts = row["choices"].get("text", [])
        opt_lines = [f"{lbl}) {txt}" for lbl, txt in zip(labels, texts)]
        prompt = MCQ_PROMPT + row["question"] + "\n\nOptions:\n" + "\n".join(opt_lines) + MCQ_COT
        ground_truth = str(row["answerKey"]).strip()
    else:
        unbalanced = extract_unbalanced_from_question(row["question"])
        prompt = BALANCE_PROMPT + unbalanced + BALANCE_COT
        ground_truth = str(row["answer"]).strip()
    return prompt, task_type, ground_truth


def load_chemistry_split(
    fws_repo: Path, split: Literal["train", "test"]
) -> list[BenchmarkExample]:
    """Load `sci_data/train_data.jsonl` (1,800) or `sci_data/test_data.jsonl` (600)."""
    # Local explanation: Map split name to exact file inside pinned submodule.
    filename = "train_data.jsonl" if split == "train" else "test_data.jsonl"
    path = fws_repo / "sci_data" / filename
    examples: list[BenchmarkExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt, task_type, ground_truth = format_chemistry_prompt(row)
            examples.append(
                BenchmarkExample(
                    idx=idx,
                    domain="chemistry",
                    split=split,
                    task_type=task_type,
                    prompt=prompt,
                    expert_solution=str(row.get("chosen", "")),
                    ground_truth=ground_truth,
                    raw_question=str(row["question"]),
                )
            )
    return examples


def load_math_split(
    fws_repo: Path, split: Literal["train", "test"]
) -> list[BenchmarkExample]:
    """
    Global context: Load `math_data/train.parquet` (7,962) or `math_data/test.parquet` (1,024)
    using exact prompt extraction from `boost_math.py:331` and `eval_math.py:117-124`.
    """
    # Local explanation: Read parquet directly and branch on train vs. test schema differences.
    path = fws_repo / "math_data" / f"{split}.parquet"
    df = pd.read_parquet(path)
    examples: list[BenchmarkExample] = []
    if split == "train":
        for idx in range(len(df)):
            raw_q = str(df["problem"].iloc[idx])
            sol = str(df["solution"].iloc[idx])
            level = str(df["level"].iloc[idx]) if "level" in df.columns else "unknown"
            examples.append(
                BenchmarkExample(
                    idx=idx,
                    domain="math",
                    split="train",
                    task_type=level,
                    prompt=MATH_PROMPT + raw_q + MATH_COT,
                    expert_solution=sol,
                    ground_truth=sol,
                    raw_question=raw_q,
                )
            )
    else:
        for idx in range(len(df)):
            # Local explanation: Exact substring extraction from `eval_math.py:117-120`.
            raw_field = str(df["question"].iloc[idx])
            start = raw_field.index("\nUser: ") + len("\nUser: ")
            end = raw_field.rfind("Show your work")
            base_q = raw_field[start:end]
            answer_tag = str(df["answer"].iloc[idx])
            level = str(df["level"].iloc[idx]) if "level" in df.columns else "unknown"
            examples.append(
                BenchmarkExample(
                    idx=idx,
                    domain="math",
                    split="test",
                    task_type=level,
                    prompt=MATH_PROMPT + base_q + MATH_COT,
                    expert_solution="",
                    ground_truth=answer_tag,
                    raw_question=base_q,
                )
            )
    return examples


def load_ood_math(
    fws_repo: Path, name: Literal["AMC", "GSM8K", "MATH-TTT"]
) -> list[BenchmarkExample]:
    """
    Global context: Load OOD math benchmarks identically to
    `external/finetuning-with-sampling/eval_ood_math.py:78-103`.
    """
    # Local explanation: Parse JSON/JSONL and wrap ground truth in `<answer>...</answer>`.
    ood_dir = fws_repo / "ood_data"
    domain_map = {
        "AMC": "ood_amc",
        "GSM8K": "ood_gsm8k",
        "MATH-TTT": "ood_math_ttt",
    }
    examples: list[BenchmarkExample] = []
    if name in ("AMC", "MATH-TTT"):
        rows = json.loads((ood_dir / f"{name}.json").read_text(encoding="utf-8"))
        for idx, row in enumerate(rows):
            raw_q = str(row["prompt"])
            gt = f"<answer>{row['answer']}</answer>"
            examples.append(
                BenchmarkExample(
                    idx=idx,
                    domain=domain_map[name],  # type: ignore[arg-type]
                    split="test",
                    task_type=name,
                    prompt=MATH_PROMPT + raw_q + MATH_COT,
                    expert_solution="",
                    ground_truth=gt,
                    raw_question=raw_q,
                )
            )
    elif name == "GSM8K":
        with (ood_dir / "GSM8K.jsonl").open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                match = re.search(r"####\s*(.+)$", str(row["answer"]))
                ans = match.group(1).strip() if match else str(row["answer"]).strip()
                raw_q = str(row["question"])
                examples.append(
                    BenchmarkExample(
                        idx=idx,
                        domain="ood_gsm8k",
                        split="test",
                        task_type="GSM8K",
                        prompt=MATH_PROMPT + raw_q + MATH_COT,
                        expert_solution="",
                        ground_truth=f"<answer>{ans}</answer>",
                        raw_question=raw_q,
                    )
                )
    else:
        raise ValueError(f"Unknown OOD dataset: {name}")
    return examples


def load_open_auxiliary_prompts(
    max_prompts: int = 4200, seed: int = 42
) -> list[BenchmarkExample]:
    """
    Global context: Load strictly training-split auxiliary open prompts (GSM8K train +
    general instruction prompts) to broaden base-model rollout coverage beyond a single
    domain without touching any test set. Always filtered afterward by `contamination.py`.
    Ref: Hugging Face `datasets` (https://huggingface.co/docs/datasets).
    """
    # Local explanation: Import lazily so offline unit tests never trigger Hub I/O.
    import random
    from datasets import load_dataset

    rng = random.Random(seed)
    prompts: list[tuple[str, str]] = []

    # Local explanation: Pull GSM8K train split (7,473 train-only items, disjoint from test).
    try:
        gsm_train = load_dataset("openai/gsm8k", "main", split="train")
        for row in gsm_train:
            q = str(row["question"]).strip()
            if q:
                prompts.append((MATH_PROMPT + q + MATH_COT, q))
    except Exception:
        pass

    # Local explanation: Pull diverse science/general reasoning train prompts from `tatsu-lab/alpaca`.
    try:
        alpaca = load_dataset("tatsu-lab/alpaca", split="train")
        for row in alpaca:
            inst = str(row.get("instruction", "")).strip()
            inp = str(row.get("input", "")).strip()
            text = f"{inst}\n\n{inp}".strip() if inp else inst
            if len(text) >= 20:
                prompts.append((text, text))
    except Exception:
        pass

    rng.shuffle(prompts)
    selected = prompts[:max_prompts]
    return [
        BenchmarkExample(
            idx=i,
            domain="open",
            split="train",
            task_type="open_aux",
            prompt=p,
            expert_solution="",
            ground_truth="",
            raw_question=raw_q,
        )
        for i, (p, raw_q) in enumerate(selected)
    ]
