r"""
Global context:
Converts a pretrained autoregressive Qwen2/Qwen2.5 model (default `Qwen/Qwen2.5-0.5B`)
into a bidirectional Discrete Masked Diffusion LM (`A2DQwen2LMHeadModel`) by reusing
the pinned `external/dllm @ ca176752fbce` library (`dllm/pipelines/a2d/convert.py`,
`dllm/pipelines/a2d/models/qwen2/modeling_qwen2.py`, grounded in DiffuLLaMA arXiv:2410.17891
and Dream 7B arXiv:2508.15487).

Upstream compatibility guards enforced here:
1. Windows POSIX `resource` shim before importing `dllm` (used only by `dllm`'s unused
   GRPO code-reward module) so `external/dllm` stays completely unmodified.
2. Safe `<|mask|>` special token registration (ID 151665 inside Qwen2.5's padded 151936
   embedding matrix) plus finite mean-embedding initialization if uninitialized/zero.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import torch
import transformers


def ensure_dllm_importable() -> Any:
    """
    Global context: Import `dllm` safely on Windows by injecting a minimal stub for
    POSIX-only stdlib `resource` (only referenced in `dllm/pipelines/rl/grpo/rewards/code.py`).
    """
    # Local explanation: Guard only on win32 when `resource` is absent; leaves Linux untouched.
    if sys.platform == "win32" and "resource" not in sys.modules:
        sys.modules["resource"] = types.ModuleType("resource")
    import dllm  # noqa: PLC0415

    return dllm


def configure_a2d_tokenizer(
    tokenizer: transformers.PreTrainedTokenizerBase,
    vocab_size: int | None = None,
) -> transformers.PreTrainedTokenizerBase:
    """
    Global context: Standardize Qwen2/Qwen2.5 tokenizer special tokens for `A2DQwen2`
    diffusion training and `DreamSampler.infill()`, matching `dllm/utils/models.py:207-210`.
    """
    # Local explanation: Set right padding for `MDLMTrainer` assertion (`padding_side == "right"`).
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.pad_token
    if tokenizer.mask_token is None:
        tokenizer.add_special_tokens({"mask_token": "<|mask|>"})

    # Local explanation: Verify `<|mask|>` fits within Qwen2.5's padded embedding table.
    if vocab_size is not None and tokenizer.mask_token_id >= vocab_size:
        raise ValueError(
            f"mask_token_id={tokenizer.mask_token_id} exceeds model vocab_size={vocab_size}."
        )
    return tokenizer


def initialize_mask_token_embedding(
    model: transformers.PreTrainedModel,
    mask_token_id: int,
) -> bool:
    """
    Global context: Ensure the newly assigned `<|mask|>` row in `embed_tokens` (and
    untied `lm_head`, if applicable) has a clean, finite initialization (mean of active
    pretrained embeddings) rather than zero or uninitialized garbage in padded vocab slots.
    Returns True if the row was updated.
    """
    # Local explanation: Check input embedding row norm/finiteness at `mask_token_id`.
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        row = emb[mask_token_id]
        needs_init = (not torch.isfinite(row).all()) or float(row.abs().max().item()) < 1e-7
        if needs_init:
            mean_vec = emb[:mask_token_id].float().mean(dim=0).to(dtype=emb.dtype)
            emb[mask_token_id].copy_(mean_vec)

        # Local explanation: Mirror mean initialization on `lm_head` only when weights are untied.
        out_emb = model.get_output_embeddings()
        if out_emb is not None and out_emb.weight.data_ptr() != emb.data_ptr():
            out_row = out_emb.weight[mask_token_id]
            out_needs = (
                (not torch.isfinite(out_row).all())
                or float(out_row.abs().max().item()) < 1e-7
            )
            if out_needs:
                mean_out = out_emb.weight[:mask_token_id].float().mean(dim=0).to(
                    dtype=out_emb.weight.dtype
                )
                out_emb.weight[mask_token_id].copy_(mean_out)
                needs_init = True
    return bool(needs_init)


def convert_qwen2_to_a2d(
    src_model_name: str,
    output_dir: Path,
    random_init: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """
    Global context: Programmatic wrapper over `external/dllm/dllm/pipelines/a2d/convert.py`
    that converts a Hugging Face `Qwen2` / `Qwen2.5` causal LM into a bidirectional
    `A2DQwen2LMHeadModel` saved at `output_dir`, ready for MDLM/Dream training or InitOnly control.
    """
    # Local explanation: Skip conversion if already materialized cleanly on disk.
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "config.json").exists() and (
        (output_dir / "model.safetensors").exists() or (output_dir / "pytorch_model.bin").exists()
    ):
        return output_dir

    dllm = ensure_dllm_importable()
    a2d_cfg_cls = dllm.pipelines.a2d.A2DQwen2Config
    a2d_model_cls = dllm.pipelines.a2d.A2DQwen2LMHeadModel

    # Local explanation: Load source AR checkpoint and mirror `a2d/convert.py:33-69`.
    src_model = transformers.AutoModelForCausalLM.from_pretrained(
        src_model_name, torch_dtype=dtype
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(src_model_name)

    cfg_dict = src_model.config.to_dict()
    for drop_key in ("auto_map", "architectures", "model_type"):
        cfg_dict.pop(drop_key, None)
    tgt_config = a2d_cfg_cls(**cfg_dict)
    tgt_model = a2d_model_cls(tgt_config).to(dtype=dtype)

    if not random_init:
        missing, unexpected = tgt_model.load_state_dict(src_model.state_dict(), strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Unexpected state_dict mismatch converting {src_model_name}: "
                f"missing={missing}, unexpected={unexpected}"
            )

    tokenizer = configure_a2d_tokenizer(tokenizer, vocab_size=tgt_config.vocab_size)
    initialize_mask_token_embedding(tgt_model, tokenizer.mask_token_id)

    tgt_model.save_pretrained(output_dir)
    tgt_config.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    del src_model, tgt_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output_dir


def load_diffusion_model_and_tokenizer(
    model_dir: str | Path,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> tuple[transformers.PreTrainedModel, transformers.PreTrainedTokenizerBase]:
    """
    Global context: Load a saved `A2DQwen2LMHeadModel` checkpoint and its configured
    tokenizer onto `device` with SDPA bidirectional attention enabled.
    """
    # Local explanation: Register `a2d-qwen2` in `transformers.AutoModel` by importing `dllm` first.
    ensure_dllm_importable()
    model = transformers.AutoModelForMaskedLM.from_pretrained(
        str(model_dir),
        torch_dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_dir))
    tokenizer = configure_a2d_tokenizer(tokenizer, vocab_size=model.config.vocab_size)
    return model, tokenizer
