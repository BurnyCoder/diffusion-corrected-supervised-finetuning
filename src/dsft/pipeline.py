r"""
Global context:
Abstracted top-level pipeline orchestrator for Diffusion-Corrected Supervised Finetuning
(`uv run python -m dsft.pipeline <phase> ...`). Calls clearly named modular phases
without duplicating underlying algorithm logic:
  - `rollouts`         -> `dsft.data.rollouts` + `dsft.data.contamination`
  - `train-diffusion`  -> `dsft.diffusion.train_diffusion`
  - `project`          -> `dsft.diffusion.sdedit_project`
  - `prompt-rewrite`   -> `dsft.baselines.prompt_rewrite`
  - `mcmc`             -> `dsft.baselines.mcmc_projection`
  - `train-sft`        -> `dsft.training.sft_trainer`
  - `eval`             -> `dsft.eval.evaluate`
  - `prior-retention`  -> `dsft.eval.prior_retention`
  - `regenerate`       -> `dsft.analysis.regenerate_all`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dsft.analysis.regenerate_all import regenerate_all
from dsft.baselines.mcmc_projection import MCMCConfig, run_mcmc_projection_dataset
from dsft.baselines.prompt_rewrite import run_prompt_rewrite_baseline
from dsft.config import get_config
from dsft.data.contamination import ContaminationChecker
from dsft.data.datasets import (
    load_chemistry_split,
    load_math_split,
    load_ood_math,
    load_open_auxiliary_prompts,
)
from dsft.data.rollouts import RolloutConfig, collect_base_rollouts
from dsft.diffusion.sdedit_project import ProjectionConfig, project_dataset_with_diffusion
from dsft.diffusion.train_diffusion import DiffusionTrainConfig, train_diffusion_metamodel
from dsft.eval.evaluate import EvalConfig, evaluate_benchmark
from dsft.eval.prior_retention import evaluate_prior_retention
from dsft.logging_utils import LLMTraceLogger, TelemetryWriter, setup_run_logger
from dsft.training.sft_trainer import SFTTrainConfig, load_pairs_from_jsonl, train_sft_model


def _load_all_eval_questions(fws_repo: Path) -> list[str]:
    """Gather raw questions from ALL test and OOD splits for strict decontamination."""
    eval_items = (
        load_chemistry_split(fws_repo, "test")
        + load_math_split(fws_repo, "test")
        + load_ood_math(fws_repo, "AMC")
        + load_ood_math(fws_repo, "GSM8K")
        + load_ood_math(fws_repo, "MATH-TTT")
    )
    return [ex.raw_question for ex in eval_items]


def cmd_rollouts(args: argparse.Namespace) -> None:
    """Phase 1: Collect strictly decontaminated base-model output rollouts."""
    cfg = get_config()
    logger, _ = setup_run_logger(f"rollouts_{args.tag}", cfg.paths.logs_dir)
    trace = LLMTraceLogger(f"rollouts_{args.tag}", cfg.paths.logs_dir, logger)
    telem = TelemetryWriter(f"rollouts_{args.tag}", cfg.paths.telemetry_dir)

    all_eval_qs = _load_all_eval_questions(cfg.paths.fws_repo)
    exact_checker = ContaminationChecker(all_eval_qs, ngram_size=10_000)
    ngram_checker = ContaminationChecker(all_eval_qs, ngram_size=13)

    if args.source == "chemistry":
        raw_ex = load_chemistry_split(cfg.paths.fws_repo, "train")
        clean_ex, rep = exact_checker.filter_examples(raw_ex)
    elif args.source == "math":
        raw_ex = load_math_split(cfg.paths.fws_repo, "train")
        clean_ex, rep = exact_checker.filter_examples(raw_ex)
    else:
        raw_ex = load_open_auxiliary_prompts(max_prompts=args.max_prompts, seed=args.seed)
        clean_ex, rep = ngram_checker.filter_examples(raw_ex)

    if args.limit > 0:
        clean_ex = clean_ex[: args.limit]
    logger.info(
        "Decontaminated %s prompts | kept=%d | removed=%d (exact=%d, ngram=%d)",
        args.source,
        len(clean_ex),
        len(rep.contaminated_indices),
        rep.exact_hits,
        rep.ngram_hits,
    )

    out_path = cfg.paths.rollouts_dir / f"{args.tag}.jsonl"
    rcfg = RolloutConfig(
        model_name=args.model,
        rollouts_per_prompt=args.rollouts_per_prompt,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
    )
    collect_base_rollouts(
        examples=clean_ex,
        output_path=out_path,
        cfg=rcfg,
        logger=logger,
        trace_logger=trace,
        telemetry=telem,
        max_total_tokens=args.max_total_tokens if args.max_total_tokens > 0 else None,
    )


def cmd_train_diffusion(args: argparse.Namespace) -> None:
    """Phase 2: Train A2DQwen2 MDLM/Dream diffusion meta-model on base rollouts."""
    cfg = get_config()
    logger, _ = setup_run_logger(f"diff_{args.run_name}", cfg.paths.logs_dir)
    telem = TelemetryWriter(f"diff_{args.run_name}", cfg.paths.telemetry_dir)

    rollout_paths = [Path(p) for p in args.rollouts]
    out_dir = cfg.paths.checkpoints_dir / "diffusion" / args.run_name
    a2d_cache = cfg.paths.checkpoints_dir / "a2d_init" / args.init_model.replace("/", "__")

    dcfg = DiffusionTrainConfig(
        run_name=args.run_name,
        init_model_name=args.init_model,
        objective=args.objective,
        max_length=args.max_length,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.micro_bs,
        gradient_accumulation_steps=args.grad_accum,
        use_lora=args.use_lora,
        seed=args.seed,
        max_total_response_tokens=args.max_tokens if args.max_tokens > 0 else None,
        max_steps=args.max_steps,
    )
    summary = train_diffusion_metamodel(
        rollout_paths=rollout_paths,
        output_dir=out_dir,
        a2d_base_cache_dir=a2d_cache,
        cfg=dcfg,
        logger=logger,
        telemetry=telem,
    )
    (cfg.paths.results_dir / f"diff_{args.run_name}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def cmd_project(args: argparse.Namespace) -> None:
    """Phase 3: Apply Discrete SDEdit (`uniform`, `surprisal`, `reasoning_only`, `remdm`, `bok`)."""
    cfg = get_config()
    logger, _ = setup_run_logger(f"proj_{args.run_name}", cfg.paths.logs_dir)
    trace = LLMTraceLogger(f"proj_{args.run_name}", cfg.paths.logs_dir, logger)
    telem = TelemetryWriter(f"proj_{args.run_name}", cfg.paths.telemetry_dir)

    examples = (
        load_chemistry_split(cfg.paths.fws_repo, "train")
        if args.domain == "chemistry"
        else load_math_split(cfg.paths.fws_repo, "train")
    )
    if args.limit > 0:
        examples = examples[: args.limit]

    out_jsonl = cfg.paths.projected_dir / f"{args.run_name}.jsonl"
    pcfg = ProjectionConfig(
        mode=args.mode,
        t0=args.t0,
        steps=args.steps,
        temperature=args.temperature,
        batch_size=args.batch_size,
        bok_candidates=args.bok_k,
        remdm_eta=args.remdm_eta,
        seed=args.seed,
    )
    summary = project_dataset_with_diffusion(
        examples=examples,
        diffusion_model_dir=Path(args.diffusion_model),
        base_model_name=args.base_model,
        output_path=out_jsonl,
        cfg=pcfg,
        logger=logger,
        trace_logger=trace,
        telemetry=telem,
    )
    (cfg.paths.results_dir / f"proj_{args.run_name}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def cmd_train_sft(args: argparse.Namespace) -> None:
    """Phase 4: Run full-parameter SFT via `trl.SFTTrainer` on raw or projected traces."""
    cfg = get_config()
    logger, _ = setup_run_logger(f"sft_{args.run_name}", cfg.paths.logs_dir)
    telem = TelemetryWriter(f"sft_{args.run_name}", cfg.paths.telemetry_dir)

    if args.data_jsonl:
        pairs = load_pairs_from_jsonl(Path(args.data_jsonl), response_key="response")
    else:
        raw_ex = (
            load_chemistry_split(cfg.paths.fws_repo, "train")
            if args.domain == "chemistry"
            else load_math_split(cfg.paths.fws_repo, "train")
        )
        pairs = [(ex.prompt, ex.expert_solution) for ex in raw_ex]
    if args.limit > 0:
        pairs = pairs[: args.limit]

    scfg = SFTTrainConfig(
        run_name=args.run_name,
        base_model=args.base_model,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.micro_bs,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        kl_beta=args.kl_beta,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    out_dir = cfg.paths.checkpoints_dir / "sft" / args.run_name
    summary = train_sft_model(pairs, out_dir, scfg, logger, telemetry=telem)
    (cfg.paths.results_dir / f"sft_{args.run_name}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def cmd_eval(args: argparse.Namespace) -> None:
    """Phase 5: Evaluate a base or finetuned checkpoint on Chemistry, MATH, or OOD + KL/Pass@k."""
    cfg = get_config()
    logger, _ = setup_run_logger(f"eval_{args.run_name}", cfg.paths.logs_dir)
    trace = LLMTraceLogger(f"eval_{args.run_name}", cfg.paths.logs_dir, logger)
    telem = TelemetryWriter(f"eval_{args.run_name}", cfg.paths.telemetry_dir)

    train_ref = None
    if args.benchmark == "chemistry":
        examples = load_chemistry_split(cfg.paths.fws_repo, "test")
        train_ref = load_chemistry_split(cfg.paths.fws_repo, "train")
    elif args.benchmark == "math":
        examples = load_math_split(cfg.paths.fws_repo, "test")
        train_ref = load_math_split(cfg.paths.fws_repo, "train")
    else:
        examples = load_ood_math(cfg.paths.fws_repo, args.benchmark)  # type: ignore[arg-type]
    if args.limit > 0:
        examples = examples[: args.limit]

    ecfg = EvalConfig(
        run_name=args.run_name,
        model_path=args.model,
        base_model_for_kl=args.base_model_kl or None,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        num_samples_per_item=args.num_samples,
        seed=args.seed,
    )
    pred_path = cfg.paths.eval_cache_dir / f"preds_{args.run_name}_{args.benchmark}.jsonl"
    summary_path = cfg.paths.results_dir / f"eval_{args.run_name}_{args.benchmark}.json"
    evaluate_benchmark(
        examples=examples,
        cfg=ecfg,
        predictions_jsonl=pred_path,
        summary_json=summary_path,
        logger=logger,
        train_examples_for_decontam=train_ref,
        trace_logger=trace,
        telemetry=telem,
    )


def cmd_prior(args: argparse.Namespace) -> None:
    """Phase 6: Run `lm_eval` prior-capability retention benchmarks."""
    cfg = get_config()
    logger, _ = setup_run_logger(f"prior_{args.run_name}", cfg.paths.logs_dir)
    out_json = cfg.paths.results_dir / f"prior_{args.run_name}.json"
    evaluate_prior_retention(
        model_path=args.model,
        run_name=args.run_name,
        output_json=out_json,
        logger=logger,
        tasks=tuple(args.tasks),
        limit=args.limit if args.limit > 0 else None,
    )


def cmd_prompt_rewrite(args: argparse.Namespace) -> None:
    """Baseline: 0th-order prompt rewrite (`k=0`)."""
    cfg = get_config()
    logger, _ = setup_run_logger(f"rewrite_{args.run_name}", cfg.paths.logs_dir)
    trace = LLMTraceLogger(f"rewrite_{args.run_name}", cfg.paths.logs_dir, logger)
    telem = TelemetryWriter(f"rewrite_{args.run_name}", cfg.paths.telemetry_dir)
    examples = (
        load_chemistry_split(cfg.paths.fws_repo, "train")
        if args.domain == "chemistry"
        else load_math_split(cfg.paths.fws_repo, "train")
    )
    if args.limit > 0:
        examples = examples[: args.limit]
    out_jsonl = cfg.paths.projected_dir / f"{args.run_name}.jsonl"
    summary = run_prompt_rewrite_baseline(
        examples, args.base_model, out_jsonl, logger, batch_size=args.batch_size, seed=args.seed,
        trace_logger=trace, telemetry=telem,
    )
    (cfg.paths.results_dir / f"proj_{args.run_name}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def cmd_mcmc(args: argparse.Namespace) -> None:
    """Baseline: Exact block-wise MCMC projection (`boost_sci.py` / `boost_math.py`)."""
    cfg = get_config()
    logger, _ = setup_run_logger(f"mcmc_{args.run_name}", cfg.paths.logs_dir)
    trace = LLMTraceLogger(f"mcmc_{args.run_name}", cfg.paths.logs_dir, logger)
    telem = TelemetryWriter(f"mcmc_{args.run_name}", cfg.paths.telemetry_dir)
    examples = (
        load_chemistry_split(cfg.paths.fws_repo, "train")
        if args.domain == "chemistry"
        else load_math_split(cfg.paths.fws_repo, "train")
    )
    if args.limit > 0:
        examples = examples[: args.limit]
    out_jsonl = cfg.paths.projected_dir / f"{args.run_name}.jsonl"
    mcfg = MCMCConfig(
        max_new_tokens=args.max_new_tokens,
        block_num=args.block_num,
        mcmc_steps=args.mcmc_steps,
        seed=args.seed,
    )
    summary = run_mcmc_projection_dataset(
        examples, args.base_model, out_jsonl, mcfg, logger, trace_logger=trace, telemetry=telem
    )
    (cfg.paths.results_dir / f"proj_{args.run_name}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser exposing every modular D-SFT phase."""
    cfg = get_config()
    p = argparse.ArgumentParser(prog="dsft.pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_rol = sub.add_parser("rollouts")
    p_rol.add_argument("--tag", required=True)
    p_rol.add_argument("--source", choices=["chemistry", "math", "open"], required=True)
    p_rol.add_argument("--model", default=cfg.base_model)
    p_rol.add_argument("--rollouts-per-prompt", type=int, default=4)
    p_rol.add_argument("--batch-size", type=int, default=8)
    p_rol.add_argument("--max-new-tokens", type=int, default=1024)
    p_rol.add_argument("--temperature", type=float, default=0.8)
    p_rol.add_argument("--max-prompts", type=int, default=4200)
    p_rol.add_argument("--max-total-tokens", type=int, default=0)
    p_rol.add_argument("--limit", type=int, default=0)
    p_rol.add_argument("--seed", type=int, default=42)
    p_rol.set_defaults(func=cmd_rollouts)

    p_diff = sub.add_parser("train-diffusion")
    p_diff.add_argument("--run-name", required=True)
    p_diff.add_argument("--rollouts", nargs="+", required=True)
    p_diff.add_argument("--init-model", default=cfg.diffusion_init_model)
    p_diff.add_argument("--objective", choices=["mdlm", "dream_cart"], default="mdlm")
    p_diff.add_argument("--max-length", type=int, default=1536)
    p_diff.add_argument("--lr", type=float, default=5e-5)
    p_diff.add_argument("--epochs", type=float, default=3.0)
    p_diff.add_argument("--micro-bs", type=int, default=2)
    p_diff.add_argument("--grad-accum", type=int, default=16)
    p_diff.add_argument("--use-lora", action="store_true")
    p_diff.add_argument("--max-tokens", type=int, default=0)
    p_diff.add_argument("--max-steps", type=int, default=-1)
    p_diff.add_argument("--seed", type=int, default=42)
    p_diff.set_defaults(func=cmd_train_diffusion)

    p_proj = sub.add_parser("project")
    p_proj.add_argument("--run-name", required=True)
    p_proj.add_argument("--domain", choices=["chemistry", "math"], default="chemistry")
    p_proj.add_argument("--diffusion-model", required=True)
    p_proj.add_argument("--base-model", default=cfg.base_model)
    p_proj.add_argument("--mode", choices=["uniform", "surprisal", "reasoning_only", "remdm", "bok"], default="uniform")
    p_proj.add_argument("--t0", type=float, default=0.30)
    p_proj.add_argument("--steps", type=int, default=32)
    p_proj.add_argument("--temperature", type=float, default=0.6)
    p_proj.add_argument("--batch-size", type=int, default=4)
    p_proj.add_argument("--bok-k", type=int, default=4)
    p_proj.add_argument("--remdm-eta", type=float, default=0.06)
    p_proj.add_argument("--limit", type=int, default=0)
    p_proj.add_argument("--seed", type=int, default=42)
    p_proj.set_defaults(func=cmd_project)

    p_rw = sub.add_parser("prompt-rewrite")
    p_rw.add_argument("--run-name", required=True)
    p_rw.add_argument("--domain", choices=["chemistry", "math"], default="chemistry")
    p_rw.add_argument("--base-model", default=cfg.base_model)
    p_rw.add_argument("--batch-size", type=int, default=4)
    p_rw.add_argument("--limit", type=int, default=0)
    p_rw.add_argument("--seed", type=int, default=42)
    p_rw.set_defaults(func=cmd_prompt_rewrite)

    p_mc = sub.add_parser("mcmc")
    p_mc.add_argument("--run-name", required=True)
    p_mc.add_argument("--domain", choices=["chemistry", "math"], default="chemistry")
    p_mc.add_argument("--base-model", default=cfg.base_model)
    p_mc.add_argument("--max-new-tokens", type=int, default=1856)
    p_mc.add_argument("--block-num", type=int, default=58)
    p_mc.add_argument("--mcmc-steps", type=int, default=10)
    p_mc.add_argument("--limit", type=int, default=0)
    p_mc.add_argument("--seed", type=int, default=42)
    p_mc.set_defaults(func=cmd_mcmc)

    p_sft = sub.add_parser("train-sft")
    p_sft.add_argument("--run-name", required=True)
    p_sft.add_argument("--domain", choices=["chemistry", "math"], default="chemistry")
    p_sft.add_argument("--data-jsonl", default="")
    p_sft.add_argument("--base-model", default=cfg.base_model)
    p_sft.add_argument("--lr", type=float, default=5e-5)
    p_sft.add_argument("--epochs", type=float, default=2.0)
    p_sft.add_argument("--micro-bs", type=int, default=1)
    p_sft.add_argument("--grad-accum", type=int, default=16)
    p_sft.add_argument("--max-length", type=int, default=2048)
    p_sft.add_argument("--kl-beta", type=float, default=0.0)
    p_sft.add_argument("--max-steps", type=int, default=-1)
    p_sft.add_argument("--limit", type=int, default=0)
    p_sft.add_argument("--seed", type=int, default=42)
    p_sft.set_defaults(func=cmd_train_sft)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--run-name", required=True)
    p_ev.add_argument("--benchmark", choices=["chemistry", "math", "AMC", "GSM8K", "MATH-TTT"], required=True)
    p_ev.add_argument("--model", required=True)
    p_ev.add_argument("--base-model-kl", default=cfg.base_model)
    p_ev.add_argument("--batch-size", type=int, default=8)
    p_ev.add_argument("--max-new-tokens", type=int, default=1856)
    p_ev.add_argument("--temperature", type=float, default=0.6)
    p_ev.add_argument("--num-samples", type=int, default=1)
    p_ev.add_argument("--limit", type=int, default=0)
    p_ev.add_argument("--seed", type=int, default=42)
    p_ev.set_defaults(func=cmd_eval)

    p_pr = sub.add_parser("prior-retention")
    p_pr.add_argument("--run-name", required=True)
    p_pr.add_argument("--model", required=True)
    p_pr.add_argument("--tasks", nargs="+", default=["mmlu", "gpqa_diamond_zeroshot", "gsm8k"])
    p_pr.add_argument("--limit", type=int, default=0)
    p_pr.set_defaults(func=cmd_prior)

    p_rg = sub.add_parser("regenerate")
    p_rg.set_defaults(func=lambda _a: regenerate_all())

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
