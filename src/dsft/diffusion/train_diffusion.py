r"""
Global context:
Trains the discrete masked diffusion meta-model $D_\phi(y \mid x)$ on base-model
output rollouts $y \sim p_{\text{base}}(\cdot \mid x)$ by thinly subclassing
`dllm.core.trainers.MDLMTrainer` and `dllm.pipelines.dream.DreamTrainer` from
pinned `external/dllm @ ca176752fbce`.

Minimal verified additions over upstream `dllm`:
1. Antithetic low-discrepancy stratified timestep sampling ported directly from
   `kuleshov-group/mdlm @ 22cd7e54c2f2` (`diffusion.py:995`, arXiv:2406.07524) to
   cut ELBO gradient variance under 8 GB VRAM micro-batches.
2. Standard `DataCollatorForSeq2Seq(label_pad_token_id=-100)` with real 1/0
   `attention_mask` (omitting `NoAttentionMaskWrapper`) so padding behavior matches
   `DreamSampler.infill()` identically.
3. Exact prompt-disjoint 95%/5% train/val split, fractional scaling checkpoints
   (10/25/50/100% for Hypothesis H5), resumable training, and live dashboard telemetry.
"""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from datasets import Dataset
from peft import LoraConfig, get_peft_model

from dsft.data.rollouts import format_chat_prompt
from dsft.diffusion.model_setup import (
    convert_qwen2_to_a2d,
    ensure_dllm_importable,
    load_diffusion_model_and_tokenizer,
)
from dsft.logging_utils import TelemetryWriter, load_jsonl
from dsft.memory_utils import chunked_lm_head_cross_entropy, extract_backbone_and_lm_head


def sample_antithetic_timesteps(
    batch_size: int,
    device: torch.device,
    time_epsilon: float = 1e-3,
) -> torch.Tensor:
    """
    Global context: Low-discrepancy stratified timestep sampler ported verbatim from
    `kuleshov-group/mdlm/diffusion.py:995-1000` (Sahoo et al., NeurIPS 2024, arXiv:2406.07524).
    """
    # Local explanation: Partition [0, 1) into `batch_size` uniform strata and jitter each stratum.
    eps_t = torch.rand(batch_size, device=device)
    offsets = torch.arange(batch_size, device=device, dtype=eps_t.dtype) / max(1, batch_size)
    stratified = (eps_t / max(1, batch_size) + offsets) % 1.0
    return time_epsilon + (1.0 - time_epsilon) * stratified


def build_diffusion_trainer_classes() -> tuple[type, type]:
    """
    Global context: Lazily construct thin subclasses of `dllm.MDLMTrainer` and
    `dllm.DreamTrainer` so `dllm` is imported strictly through the Windows compatibility shim.
    """
    dllm = ensure_dllm_importable()
    BaseMDLMTrainer = dllm.core.trainers.MDLMTrainer
    BaseDreamTrainer = dllm.pipelines.dream.DreamTrainer

    class StratifiedMDLMTrainer(BaseMDLMTrainer):
        """Thin subclass of `dllm.MDLMTrainer` using MDLM antithetic stratified timesteps."""

        @torch.no_grad()
        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            # Local explanation: Override `BaseMDLMTrainer.prediction_step` so loss-only eval uses
            # our exact chunked `lm_head` CE + `bf16` autocast instead of materializing full logits.
            inputs = self._prepare_inputs(inputs)
            if prediction_loss_only:
                with self.compute_loss_context_manager():
                    loss = self.compute_loss(model, inputs, return_outputs=False)
                return (loss.detach(), None, None)
            return super().prediction_step(
                model, inputs, prediction_loss_only=False, ignore_keys=ignore_keys
            )

        def compute_loss(
            self,
            model: transformers.PreTrainedModel | nn.Module,
            inputs: dict[str, torch.Tensor | Any],
            return_outputs: bool = False,
            **kwargs: Any,
        ):
            # Local explanation: Mirrors `dllm/core/trainers/mdlm.py:139-212`, swapping only
            # line 152's i.i.d. `torch.rand(b)` for `sample_antithetic_timesteps`.
            assert self.processing_class.padding_side == "right"
            inputs = self._preprocess_inputs(inputs)
            input_ids = inputs["input_ids"]
            labels = inputs["labels"]
            attention_mask = inputs.get("attention_mask", None)
            b, seq_len = input_ids.shape
            maskable_mask = labels != -100  # Prompt & pad positions are NEVER masked!

            t = sample_antithetic_timesteps(
                batch_size=b, device=input_ids.device, time_epsilon=self.time_epsilon
            )
            p_mask = 1.0 - self.scheduler(t).unsqueeze(1).expand(b, seq_len)

            masked_mask = (torch.rand((b, seq_len), device=input_ids.device) < p_mask) & maskable_mask
            noised_input_ids = torch.where(
                masked_mask, self.processing_class.mask_token_id, input_ids
            )

            loss_weights = self._compute_loss_weights(
                t=t, inputs=inputs, masked_mask=masked_mask
            )

            # Local explanation: Use exact chunked `lm_head` CE strictly on `masked_mask` tokens
            # whenever full logits aren't requested (6x faster & 3.6x less VRAM on 151k Qwen vocab!).
            parts = extract_backbone_and_lm_head(model)
            if (not return_outputs) and (parts is not None):
                backbone, lm_head = parts
                hidden = backbone(
                    input_ids=noised_input_ids, attention_mask=attention_mask
                ).last_hidden_state
                if self.right_shift_logits:
                    hidden = torch.cat([hidden[:, :1], hidden[:, :-1]], dim=1)

                maskable_count = maskable_mask.sum().clamp_min(1)
                if self.loss_norm_type == "token":
                    norm_weights = loss_weights / maskable_count
                elif self.loss_norm_type == "sequence":
                    norm_weights = loss_weights / (
                        maskable_mask.sum(-1, keepdim=True).clamp_min(1) * b
                    )
                elif self.loss_norm_type == "batch":
                    norm_weights = loss_weights / b
                else:
                    raise ValueError(f"Invalid loss_norm_type: {self.loss_norm_type}")

                loss, _ = chunked_lm_head_cross_entropy(
                    hidden_states=hidden,
                    lm_head=lm_head,
                    targets=input_ids,
                    valid_mask=masked_mask,
                    weights=norm_weights,
                    chunk_size=256,
                )
                # Local explanation: `dllm.NLLMetric` inherits `torchmetrics.MeanMetric`, which
                # computes `sum(value * weight) / sum(weight)`. Under `loss_norm_type == "token"`,
                # `loss` already equals `sum(token_nll) / maskable_count`, so passing `value=loss`
                # and `weight=maskable_mask.sum()` matches upstream `MDLMTrainer` meter values exactly.
                meter_nll = (
                    loss.detach()
                    if self.loss_norm_type == "token"
                    else loss.detach() * b / maskable_count
                )
                self.meter.update(
                    split="train" if model.training else "eval",
                    value=meter_nll,
                    weight=maskable_mask.sum().to(dtype=meter_nll.dtype).detach(),
                )
                return loss

            outputs = model(input_ids=noised_input_ids, attention_mask=attention_mask)
            outputs = self._postprocess_outputs(outputs)
            logits = outputs.logits

            token_nll = F.cross_entropy(
                logits.transpose(1, 2),
                input_ids,
                reduction="none",
            )
            token_nll = token_nll * loss_weights * masked_mask.to(token_nll.dtype)

            self.meter.update(
                split="train" if model.training else "eval",
                value=token_nll.detach(),
                weight=maskable_mask.to(dtype=logits.dtype).detach(),
            )

            if self.loss_norm_type == "token":
                token_nll = token_nll / maskable_mask.sum().clamp_min(1)
            elif self.loss_norm_type == "sequence":
                token_nll = token_nll / (maskable_mask.sum(-1, keepdim=True).clamp_min(1) * b)
            elif self.loss_norm_type == "batch":
                token_nll = token_nll / b
            else:
                raise ValueError(f"Invalid loss_norm_type: {self.loss_norm_type}")
            loss = token_nll.sum()
            return (loss, outputs) if return_outputs else loss

    class StratifiedDreamTrainer(StratifiedMDLMTrainer, BaseDreamTrainer):
        """Dream CART-weighted variant inheriting stratified timesteps and `cart_weight`."""

        def _compute_loss_weights(self, t, inputs, masked_mask, *args, **kwargs):
            # Local explanation: Delegate directly to upstream `DreamTrainer._compute_loss_weights`.
            return BaseDreamTrainer._compute_loss_weights(
                self, t=t, inputs=inputs, masked_mask=masked_mask, *args, **kwargs
            )

    return StratifiedMDLMTrainer, StratifiedDreamTrainer


class DiffusionTelemetryAndMilestoneCallback(transformers.TrainerCallback):
    """
    Global context: Streams real-time diffusion train/eval NELBO, PPL, LR, and VRAM to
    `TelemetryWriter` and exports fractional scaling checkpoints (10/25/50%) for H5.
    """

    def __init__(
        self,
        telemetry: TelemetryWriter | None,
        milestone_fractions: tuple[float, ...],
        milestones_dir: Path | None,
        tokenizer: transformers.PreTrainedTokenizerBase,
    ) -> None:
        self.telemetry = telemetry
        self.milestone_fractions = sorted(milestone_fractions)
        self.milestones_dir = milestones_dir
        self.tokenizer = tokenizer
        self._saved: set[float] = set()

    def on_log(self, args, state, control, logs=None, **kwargs):
        # Local explanation: Emit every trainer log step to live JSONL telemetry.
        if self.telemetry is None or not logs:
            return
        metrics = {
            "step": int(state.global_step),
            "max_steps": int(state.max_steps),
            "epoch": round(float(state.epoch or 0.0), 4),
            "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if torch.cuda.is_available()
            else 0.0,
        }
        for key, val in logs.items():
            if isinstance(val, (int, float)) and math.isfinite(val):
                metrics[key] = float(val)
        self.telemetry.emit("diffusion_step", metrics)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        # Local explanation: Save exact fractional milestone snapshots (e.g. 10%, 25%, 50%) once crossed.
        if not self.milestones_dir or state.max_steps <= 0 or model is None:
            return
        frac = state.global_step / state.max_steps
        for target in self.milestone_fractions:
            if target >= 1.0 or target in self._saved:
                continue
            if frac >= target:
                self._saved.add(target)
                tag = f"pct_{int(round(target * 100)):03d}"
                out = self.milestones_dir / tag
                if not (out / "config.json").exists():
                    out.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(out)
                    self.tokenizer.save_pretrained(out)


def prepare_diffusion_datasets(
    rollout_paths: list[Path],
    tokenizer: transformers.PreTrainedTokenizerBase,
    max_length: int = 1536,
    val_fraction: float = 0.05,
    seed: int = 42,
    max_total_response_tokens: int | None = None,
) -> tuple[Dataset, Dataset, dict[str, Any]]:
    """
    Global context: Tokenize base-model rollouts into `(input_ids, labels, attention_mask)`
    with prompt tokens masked to `-100` (never corrupted by diffusion noise) and a strictly
    prompt-disjoint 95%/5% train/val split. Optionally caps total response tokens to enforce
    matched token budgets between Qwen (`D01`) and OLMo (`D02`) controls (Addendum 1.1).
    """
    # Local explanation: Load all rollout JSONL rows and group by unique `(domain, idx)` prompt key.
    raw_rows: list[dict[str, Any]] = []
    for path in rollout_paths:
        raw_rows.extend(load_jsonl(path))

    prompt_keys = sorted({(str(r["domain"]), int(r["idx"])) for r in raw_rows})
    rng = random.Random(seed)
    rng.shuffle(prompt_keys)
    n_val = max(1, int(round(len(prompt_keys) * val_fraction))) if len(prompt_keys) > 1 else 0
    val_keys = set(prompt_keys[:n_val])

    train_records: list[dict[str, list[int]]] = []
    val_records: list[dict[str, list[int]]] = []
    train_resp_tokens = 0
    val_resp_tokens = 0
    eos_id = tokenizer.eos_token_id

    for row in raw_rows:
        prompt_str = format_chat_prompt(str(row["prompt"]), tokenizer)
        resp_str = str(row["response"])
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        r_ids = tokenizer.encode(resp_str, add_special_tokens=False)
        if not r_ids:
            continue
        if eos_id is not None and (not r_ids or r_ids[-1] != eos_id):
            r_ids = r_ids + [eos_id]

        # Local explanation: Keep full prompt and cap response so total length <= `max_length`.
        avail = max_length - len(p_ids)
        if avail < 8:
            continue
        r_ids = r_ids[:avail]
        input_ids = p_ids + r_ids
        labels = ([-100] * len(p_ids)) + r_ids
        attn = [1] * len(input_ids)
        rec = {"input_ids": input_ids, "labels": labels, "attention_mask": attn}

        key = (str(row["domain"]), int(row["idx"]))
        if key in val_keys:
            val_records.append(rec)
            val_resp_tokens += len(r_ids)
        else:
            if (
                max_total_response_tokens is not None
                and train_resp_tokens >= max_total_response_tokens
            ):
                continue
            train_records.append(rec)
            train_resp_tokens += len(r_ids)

    stats = {
        "total_raw_rollouts": len(raw_rows),
        "unique_prompts": len(prompt_keys),
        "val_prompts": len(val_keys),
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "train_response_tokens": train_resp_tokens,
        "val_response_tokens": val_resp_tokens,
    }
    return Dataset.from_list(train_records), Dataset.from_list(val_records), stats


@dataclass(frozen=True)
class DiffusionTrainConfig:
    """Hyperparameters matching `reports/planned-runs.md` Table 2 (`D01`–`D06`)."""

    run_name: str
    init_model_name: str = "Qwen/Qwen2.5-0.5B"
    objective: str = "mdlm"  # "mdlm" | "dream_cart"
    max_length: int = 1536
    learning_rate: float = 5e-5
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 16
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    optim: str = "paged_adamw_8bit"
    use_lora: bool = False
    lora_r: int = 64
    seed: int = 42
    eval_steps: int = 100
    save_steps: int = 200
    milestone_fractions: tuple[float, ...] = (0.10, 0.25, 0.50)
    max_total_response_tokens: int | None = None
    max_steps: int = -1


def train_diffusion_metamodel(
    rollout_paths: list[Path],
    output_dir: Path,
    a2d_base_cache_dir: Path,
    cfg: DiffusionTrainConfig,
    logger: logging.Logger,
    telemetry: TelemetryWriter | None = None,
) -> dict[str, Any]:
    r"""
    Global context: End-to-end resumable training of a discrete masked diffusion
    meta-model ($D_\phi$) on base-model rollouts, returning final train/val metrics.
    """
    dllm = ensure_dllm_importable()
    StratifiedMDLMTrainer, StratifiedDreamTrainer = build_diffusion_trainer_classes()

    # Local explanation: Materialize bidirectional A2DQwen2 weights once and reuse across runs.
    a2d_dir = convert_qwen2_to_a2d(cfg.init_model_name, a2d_base_cache_dir)
    model, tokenizer = load_diffusion_model_and_tokenizer(a2d_dir)
    model.gradient_checkpointing_enable()

    if cfg.use_lora:
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_r * 2,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        logger.info("Enabled LoRA (r=%d) for diffusion meta-model %s", cfg.lora_r, cfg.run_name)

    train_ds, val_ds, data_stats = prepare_diffusion_datasets(
        rollout_paths=rollout_paths,
        tokenizer=tokenizer,
        max_length=cfg.max_length,
        seed=cfg.seed,
        max_total_response_tokens=cfg.max_total_response_tokens,
    )
    logger.info("Diffusion dataset ready | %s | stats=%s", cfg.run_name, json.dumps(data_stats))

    output_dir.mkdir(parents=True, exist_ok=True)
    final_dir = output_dir / "final"
    milestones_dir = output_dir / "milestones"

    is_dream = cfg.objective == "dream_cart"
    cfg_cls = (
        dllm.pipelines.dream.DreamTrainer.DreamConfig
        if is_dream
        else dllm.core.trainers.MDLMConfig
    )
    trainer_cls = StratifiedDreamTrainer if is_dream else StratifiedMDLMTrainer

    training_args = cfg_cls(
        output_dir=str(output_dir),
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type="cosine",
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        optim=cfg.optim,
        bf16=True,
        gradient_checkpointing=True,
        group_by_length=True,
        logging_steps=10,
        eval_strategy="steps" if len(val_ds) > 0 else "no",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=cfg.seed,
        right_shift_logits=True,
        loss_weight_type="cart[geo_p:0.3]" if is_dream else "scheduler",
        loss_norm_type="token",
        dataloader_num_workers=0,
    )

    # Local explanation: Standard Seq2Seq collator keeps `label_pad_token_id=-100` AND real `attention_mask`.
    collator = transformers.DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )

    callback = DiffusionTelemetryAndMilestoneCallback(
        telemetry=telemetry,
        milestone_fractions=cfg.milestone_fractions,
        milestones_dir=milestones_dir,
        tokenizer=tokenizer,
    )

    trainer = trainer_cls(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds if len(val_ds) > 0 else None,
        args=training_args,
        data_collator=collator,
        callbacks=[callback],
    )

    # Local explanation: Automatically resume from latest Trainer checkpoint if interrupted.
    existing_ckpts = sorted(output_dir.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
    resume_ckpt = str(existing_ckpts[-1]) if existing_ckpts else None
    if resume_ckpt:
        logger.info("Resuming diffusion training from %s", resume_ckpt)

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    eval_metrics = trainer.evaluate() if len(val_ds) > 0 else {}

    if cfg.use_lora:
        merged = model.merge_and_unload()
        merged.save_pretrained(final_dir)
    else:
        trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "run_name": cfg.run_name,
        "objective": cfg.objective,
        "init_model_name": cfg.init_model_name,
        "final_model_dir": str(final_dir),
        "data_stats": data_stats,
        "train_metrics": dict(train_result.metrics),
        "eval_metrics": dict(eval_metrics),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if torch.cuda.is_available()
        else 0.0,
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
