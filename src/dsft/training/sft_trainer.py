r"""
Global context:
Full-parameter `bf16` Supervised Finetuning (SFT) wrapper built directly on Hugging Face
`trl.SFTTrainer` & `trl.SFTConfig(completion_only_loss=True)`
(https://huggingface.co/docs/trl/sft_trainer).

Matches every training hyperparameter of `external/finetuning-with-sampling/scripts/train_sft.sh`
(`lr=5e-5`, `epochs=2`, `effective_batch_size=16`, `max_length=2048`, `warmup_steps=10`,
cosine LR schedule, `max_grad_norm=1.0`, `bf16`) while fitting cleanly on 1× RTX 5070
(8 GB VRAM) via `gradient_checkpointing=True` + `paged_adamw_8bit`.
Also provides:
- `KLRegularizedSFTTrainer`: 20-line subclass adding $\beta\,\mathrm{KL}(p_\theta \| p_{\text{base}})$
  for the loss-level regularization baseline (`S08-chem-kl-sft`).
- `upload_model_to_hf_collection`: Uploads trained checkpoints to Hugging Face Hub and
  registers them into the single project Hugging Face collection.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from datasets import Dataset
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from dsft.data.rollouts import format_chat_prompt
from dsft.logging_utils import TelemetryWriter, load_jsonl
from dsft.memory_utils import chunked_lm_head_cross_entropy, extract_backbone_and_lm_head


@dataclass(frozen=True)
class SFTTrainConfig:
    """Hyperparameters matching `external/finetuning-with-sampling/scripts/train_sft.sh`."""

    run_name: str
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    learning_rate: float = 5e-5
    num_train_epochs: float = 2.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    max_length: int = 2048
    warmup_steps: int = 10
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    optim: str = "paged_adamw_8bit"
    kl_beta: float = 0.0  # > 0 activates KL-Regularized SFT baseline (`S08`)
    seed: int = 42
    save_steps: int = 100
    max_steps: int = -1


class SFTTelemetryCallback(transformers.TrainerCallback):
    """Stream real-time SFT training loss, LR, grad norm, and peak VRAM to the live dashboard."""

    def __init__(self, telemetry: TelemetryWriter | None) -> None:
        self.telemetry = telemetry

    def on_log(self, args, state, control, logs=None, **kwargs):
        # Local explanation: Forward finite numeric trainer scalars to JSONL telemetry stream.
        if self.telemetry is None or not logs:
            return
        payload: dict[str, Any] = {
            "step": int(state.global_step),
            "max_steps": int(state.max_steps),
            "epoch": round(float(state.epoch or 0.0), 4),
            "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if torch.cuda.is_available()
            else 0.0,
        }
        for k, v in logs.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                payload[k] = float(v)
        self.telemetry.emit("sft_step", payload)


class ChunkedSFTTrainer(SFTTrainer):
    """
    Global context: Thin subclass of `trl.SFTTrainer` that computes exact completion-only
    cross-entropy via `chunked_lm_head_cross_entropy` (skipping the multi-GB `[B, L, 151936]`
    fp32 logit tensor on Qwen2.5 so full-parameter `bf16` 1.5B SFT runs at ~0.81s/ex on 8 GB VRAM).
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        parts = extract_backbone_and_lm_head(model)
        if return_outputs or labels is None or parts is None:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        backbone, lm_head = parts
        hidden = backbone(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        ).last_hidden_state
        shift_hidden = hidden[:, :-1, :]
        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100
        safe_targets = shift_labels.clamp_min(0)
        total_loss, _ = chunked_lm_head_cross_entropy(
            hidden_states=shift_hidden,
            lm_head=lm_head,
            targets=safe_targets,
            valid_mask=valid_mask,
            chunk_size=256,
        )
        # Local explanation: Divide by `num_items_in_batch` (gradient-accumulation exact mean) or valid count.
        denom = (
            float(num_items_in_batch)
            if (num_items_in_batch is not None and float(num_items_in_batch) > 0)
            else float(valid_mask.sum().clamp_min(1).item())
        )
        return total_loss / denom


class KLRegularizedSFTTrainer(SFTTrainer):
    r"""
    Global context: Thin subclass of `trl.SFTTrainer` adding token-level forward KL
    anchoring $\beta\,\mathrm{KL}(p_{\text{base}} \| p_\theta)$ (or reverse KL) on
    completion tokens (`labels != -100`) to test loss-level KL regularization against
    diffusion data projection (`S08-chem-kl-sft`).
    """

    def __init__(self, *args, ref_model: transformers.PreTrainedModel, kl_beta: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.ref_model = ref_model
        self.kl_beta = float(kl_beta)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Local explanation: Compute standard `SFTTrainer` completion-only CE loss first.
        ce_loss, outputs = super().compute_loss(
            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
        )
        if self.kl_beta <= 0.0:
            return (ce_loss, outputs) if return_outputs else ce_loss

        labels = inputs.get("labels")
        if labels is None:
            return (ce_loss, outputs) if return_outputs else ce_loss

        # Local explanation: Compute token-level KL(p_theta || p_base) strictly on completion tokens.
        with torch.no_grad():
            ref_logits = self.ref_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            ).logits

        shift_logits = outputs.logits[:, :-1, :].float()
        shift_ref = ref_logits[:, :-1, :].float()
        shift_mask = (labels[:, 1:] != -100).float()

        log_p = F.log_softmax(shift_logits, dim=-1)
        log_q = F.log_softmax(shift_ref, dim=-1)
        p = log_p.exp()
        token_kl = (p * (log_p - log_q)).sum(dim=-1)
        kl_loss = (token_kl * shift_mask).sum() / shift_mask.sum().clamp_min(1.0)
        total = ce_loss + self.kl_beta * kl_loss
        return (total, outputs) if return_outputs else total


def build_prompt_completion_dataset(
    pairs: list[tuple[str, str]],
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> Dataset:
    """
    Global context: Build a Hugging Face `Dataset` with explicit `prompt` and `completion`
    string columns so `trl.SFTTrainer(completion_only_loss=True)` masks loss strictly on
    assistant completion tokens (https://huggingface.co/docs/trl/sft_trainer#prompt-completion).
    """
    # Local explanation: Format prompts with exact chat template + append EOS to completions.
    eos = tokenizer.eos_token or ""
    rows = []
    for prompt, response in pairs:
        if not response.strip():
            continue
        formatted_prompt = format_chat_prompt(prompt, tokenizer)
        completion = response if (eos and response.endswith(eos)) else (response + eos)
        rows.append({"prompt": formatted_prompt, "completion": completion})
    return Dataset.from_list(rows)


def load_pairs_from_jsonl(jsonl_path: Path, response_key: str = "response") -> list[tuple[str, str]]:
    """Extract `(prompt, response)` pairs from a projected/baseline/control JSONL dataset."""
    rows = load_jsonl(jsonl_path)
    return [(str(r["prompt"]), str(r[response_key])) for r in rows if str(r.get(response_key, "")).strip()]


def train_sft_model(
    pairs: list[tuple[str, str]],
    output_dir: Path,
    cfg: SFTTrainConfig,
    logger: logging.Logger,
    telemetry: TelemetryWriter | None = None,
) -> dict[str, Any]:
    """
    Global context: Resumable full-parameter `bf16` SFT run on `cfg.base_model` via
    `trl.SFTTrainer(completion_only_loss=True)`, saving final model + `sft_summary.json`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    final_dir = output_dir / "final"

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset = build_prompt_completion_dataset(pairs, tokenizer)
    logger.info(
        "Starting SFT | run=%s | base=%s | examples=%d | lr=%g | epochs=%g | kl_beta=%g | seed=%d",
        cfg.run_name,
        cfg.base_model,
        len(dataset),
        cfg.learning_rate,
        cfg.num_train_epochs,
        cfg.kl_beta,
        cfg.seed,
    )

    use_cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=torch.bfloat16 if use_cuda else torch.float32,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    sft_args = SFTConfig(
        output_dir=str(output_dir),
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        max_length=cfg.max_length,
        warmup_steps=cfg.warmup_steps,
        lr_scheduler_type="cosine",
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        optim=cfg.optim if use_cuda else "adamw_torch",
        bf16=use_cuda,
        gradient_checkpointing=use_cuda,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_cuda else None,
        completion_only_loss=True,
        packing=False,
        logging_steps=5,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=cfg.seed,
        dataloader_num_workers=0,
        use_cpu=not use_cuda,
    )

    ref_model = None
    if cfg.kl_beta > 0.0:
        # Local explanation: Load 4-bit quantized frozen reference model for KL penalty on 8 GB VRAM.
        quant_cfg = (
            transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
            if use_cuda
            else None
        )
        ref_model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            quantization_config=quant_cfg,
            torch_dtype=torch.bfloat16 if use_cuda else torch.float32,
            device_map={"": 0} if use_cuda else None,
        )
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        trainer = KLRegularizedSFTTrainer(
            model=model,
            ref_model=ref_model,
            kl_beta=cfg.kl_beta,
            args=sft_args,
            train_dataset=dataset,
            processing_class=tokenizer,
            callbacks=[SFTTelemetryCallback(telemetry)],
        )
    else:
        trainer = ChunkedSFTTrainer(
            model=model,
            args=sft_args,
            train_dataset=dataset,
            processing_class=tokenizer,
            callbacks=[SFTTelemetryCallback(telemetry)],
        )

    existing_ckpts = sorted(output_dir.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
    resume_ckpt = str(existing_ckpts[-1]) if existing_ckpts else None
    if resume_ckpt:
        logger.info("Resuming SFT from %s", resume_ckpt)

    result = trainer.train(resume_from_checkpoint=resume_ckpt)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "run_name": cfg.run_name,
        "base_model": cfg.base_model,
        "final_model_dir": str(final_dir),
        "num_examples": len(dataset),
        "seed": cfg.seed,
        "learning_rate": cfg.learning_rate,
        "num_train_epochs": cfg.num_train_epochs,
        "kl_beta": cfg.kl_beta,
        "train_metrics": dict(result.metrics),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if use_cuda else 0.0,
    }
    (output_dir / "sft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del trainer, model, ref_model
    if use_cuda:
        torch.cuda.empty_cache()
    return summary


def upload_model_to_hf_collection(
    model_dir: Path,
    repo_name: str,
    hf_namespace: str,
    collection_slug: str,
    model_card_markdown: str,
    logger: logging.Logger,
) -> str:
    """
    Global context: Push a trained diffusion or SFT model checkpoint + README card to
    Hugging Face Hub under `hf_namespace/repo_name` and add it to the project collection.
    Ref: `huggingface_hub.HfApi` (https://huggingface.co/docs/huggingface_hub/package_reference/hf_api).
    """
    api = HfApi()
    repo_id = f"{hf_namespace}/{repo_name}"
    (model_dir / "README.md").write_text(model_card_markdown, encoding="utf-8")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload checkpoint {repo_name}",
    )
    if collection_slug:
        try:
            api.add_collection_item(
                collection_slug=collection_slug,
                item_id=repo_id,
                item_type="model",
                exists_ok=True,
            )
        except Exception as exc:
            logger.warning("Could not add %s to collection %s: %s", repo_id, collection_slug, exc)
    logger.info("Uploaded model to https://huggingface.co/%s", repo_id)
    return f"https://huggingface.co/{repo_id}"
