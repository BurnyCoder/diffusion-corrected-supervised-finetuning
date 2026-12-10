r"""
Global context:
Hardware pre-flight VRAM & throughput benchmark for RTX 5070 Laptop GPU (8 GB VRAM,
Blackwell sm_120). Measures exact peak allocated VRAM and step latency for:
1. Full-parameter `bf16` MDLM training of `Qwen/Qwen2.5-0.5B` (`seq_len=1536`, `bs=2`).
2. Full-parameter `bf16` SFT training of `Qwen/Qwen2.5-1.5B-Instruct` (`seq_len=1536..2048`,
   `bs=1`, `paged_adamw_8bit` + gradient checkpointing).
Run before Stage 3 to guarantee zero OOM crashes during long unattended runs.
"""

from __future__ import annotations

import gc
import time

import dsft  # noqa: F401  # Local explanation: Load `.env` HF_HOME before importing transformers!
import bitsandbytes as bnb
import torch
from transformers import AutoModelForCausalLM

from dsft.config import get_config
from dsft.diffusion.model_setup import convert_qwen2_to_a2d, load_diffusion_model_and_tokenizer


def _bench_step(model: torch.nn.Module, seq_len: int, batch_size: int, label: str) -> dict:
    """Run 2 forward+backward+`PagedAdamW8bit` optimizer steps and report peak VRAM."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    model.gradient_checkpointing_enable()
    opt = bnb.optim.PagedAdamW8bit(model.parameters(), lr=5e-5)

    vocab = model.config.vocab_size
    ids = torch.randint(10, min(vocab - 10, 10000), (batch_size, seq_len), device="cuda")
    attn = torch.ones_like(ids)

    times = []
    for _ in range(2):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=ids, attention_mask=attn, labels=ids)
        out.loss.backward()
        opt.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    res_gb = torch.cuda.max_memory_reserved() / 1e9
    info = {
        "label": label,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "peak_alloc_gb": round(peak_gb, 3),
        "peak_reserved_gb": round(res_gb, 3),
        "step_sec": round(times[-1], 3),
    }
    print(info, flush=True)
    del opt, ids, attn, out
    gc.collect()
    torch.cuda.empty_cache()
    return info


def main() -> None:
    cfg = get_config()
    print(f"GPU: {torch.cuda.get_device_name(0)} | Total VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB", flush=True)

    a2d_dir = convert_qwen2_to_a2d(
        cfg.diffusion_init_model,
        cfg.paths.checkpoints_dir / "a2d_init" / cfg.diffusion_init_model.replace("/", "__"),
    )
    diff_model, _ = load_diffusion_model_and_tokenizer(a2d_dir)
    _bench_step(diff_model, seq_len=1536, batch_size=2, label="A2DQwen2-0.5B full-param bf16")
    del diff_model
    gc.collect()
    torch.cuda.empty_cache()

    sft_model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    sft_model.config.use_cache = False
    _bench_step(sft_model, seq_len=1536, batch_size=1, label="Qwen2.5-1.5B-Instruct full-param bf16 (1536)")
    _bench_step(sft_model, seq_len=2048, batch_size=1, label="Qwen2.5-1.5B-Instruct full-param bf16 (2048)")
    del sft_model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
