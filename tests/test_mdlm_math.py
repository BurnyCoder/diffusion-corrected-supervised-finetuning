"""
Global context:
Unit tests verifying the exact mathematical and architectural invariants of our
discrete masked diffusion meta-model built over pinned `external/dllm`:
1. Bidirectional self-attention vs. causal Qwen2 attention.
2. Safe finite `<|mask|>` token embedding initialization.
3. Antithetic low-discrepancy stratified timestep sampling (`kuleshov-group/mdlm`).
4. Exact MDLM continuous-time weight $w(t) = -\alpha'(t)/(1-\alpha(t)) = 1/t$.
5. Prompt non-masking (`labels == -100`) and finite backward gradients in `StratifiedMDLMTrainer`.
"""

from __future__ import annotations

import torch
import transformers

from dsft.diffusion.model_setup import (
    ensure_dllm_importable,
    initialize_mask_token_embedding,
)
from dsft.diffusion.train_diffusion import (
    build_diffusion_trainer_classes,
    sample_antithetic_timesteps,
)


def _make_tiny_a2d_model(vocab_size: int = 128) -> tuple[transformers.PreTrainedModel, int]:
    """Create a tiny CPU/CUDA `A2DQwen2LMHeadModel` for fast exact math verification."""
    dllm = ensure_dllm_importable()
    cfg = dllm.pipelines.a2d.A2DQwen2Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = dllm.pipelines.a2d.A2DQwen2LMHeadModel(cfg)
    model.eval()
    return model, vocab_size - 1


def test_a2d_qwen2_is_truly_bidirectional() -> None:
    """Confirm changing a future token affects earlier token logits (proving causal mask removal)."""
    model, _ = _make_tiny_a2d_model()
    x1 = torch.tensor([[5, 6, 7, 8, 9, 10]], dtype=torch.long)
    x2 = torch.tensor([[5, 6, 7, 8, 9, 42]], dtype=torch.long)
    attn = torch.ones_like(x1)
    with torch.no_grad():
        out1 = model(input_ids=x1, attention_mask=attn).logits
        out2 = model(input_ids=x2, attention_mask=attn).logits
    # Local explanation: Under bidirectional attention, token 5 change propagates to position 0.
    diff_pos0 = float((out1[0, 0] - out2[0, 0]).abs().max().item())
    assert diff_pos0 > 1e-5, f"Expected bidirectional influence at pos 0, got diff={diff_pos0}"


def test_mask_token_embedding_initialization() -> None:
    """Verify zeroed `<|mask|>` embedding row gets cleanly initialized to active embedding mean."""
    model, mask_id = _make_tiny_a2d_model()
    with torch.no_grad():
        model.get_input_embeddings().weight[mask_id].zero_()
        expected_mean = model.get_input_embeddings().weight[:mask_id].float().mean(dim=0)

    updated = initialize_mask_token_embedding(model, mask_id)
    assert updated is True
    actual = model.get_input_embeddings().weight[mask_id].float()
    assert torch.isfinite(actual).all()
    assert torch.allclose(actual, expected_mean, atol=1e-5)


def test_antithetic_timestep_stratification_and_mdlm_weight() -> None:
    """Verify MDLM stratified `_sample_t` spans uniform strata and linear weight equals `1/t`."""
    dllm = ensure_dllm_importable()
    torch.manual_seed(0)
    t = sample_antithetic_timesteps(batch_size=8, device=torch.device("cpu"), time_epsilon=1e-3)
    assert t.shape == (8,)
    assert torch.all((t >= 1e-3) & (t <= 1.0))
    # Local explanation: Each stratum `k` lies within `[k/8, (k+1)/8]` before epsilon rescaling.
    u = (t - 1e-3) / (1.0 - 1e-3)
    for k in range(8):
        assert k / 8.0 <= float(u[k].item()) <= (k + 1) / 8.0 + 1e-6

    sched = dllm.core.schedulers.LinearAlphaScheduler()
    w = sched.weight(t)
    expected_w = 1.0 / (t + 1e-6)
    assert torch.allclose(w, expected_w, rtol=1e-4, atol=1e-4)


def test_stratified_mdlm_trainer_loss_and_prompt_invariance(tmp_path) -> None:
    """Verify `StratifiedMDLMTrainer` computes finite ELBO loss and ignores prompt tokens (`-100`)."""
    dllm = ensure_dllm_importable()
    StratifiedMDLMTrainer, _ = build_diffusion_trainer_classes()
    model, mask_id = _make_tiny_a2d_model(vocab_size=128)
    model.train()

    class _DummyTok:
        padding_side = "right"
        mask_token_id = mask_id
        bos_token_id = 1
        eos_token_id = 2
        pad_token_id = 0

    args = dllm.core.trainers.MDLMConfig(
        output_dir=str(tmp_path),
        per_device_train_batch_size=2,
        right_shift_logits=True,
        eval_strategy="no",
        report_to="none",
        use_cpu=True,
    )
    trainer = StratifiedMDLMTrainer(model=model, processing_class=_DummyTok(), args=args)

    torch.manual_seed(123)
    input_ids = torch.tensor(
        [[1, 10, 11, 12, 20, 21, 22, 23], [1, 10, 11, 12, 30, 31, 32, 33]], dtype=torch.long
    )
    # Local explanation: First 4 tokens are prompt (`-100`); final 4 tokens are maskable response.
    labels = torch.tensor(
        [[-100, -100, -100, -100, 20, 21, 22, 23], [-100, -100, -100, -100, 30, 31, 32, 33]],
        dtype=torch.long,
    )
    attn = torch.ones_like(input_ids)
    loss = trainer.compute_loss(model, {"input_ids": input_ids, "labels": labels, "attention_mask": attn})
    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0
    loss.backward()
    grad_norm = sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0

    # Local explanation: If all labels are `-100` (all prompt), loss must be exactly zero.
    zero_loss = trainer.compute_loss(
        model, {"input_ids": input_ids, "labels": torch.full_like(labels, -100), "attention_mask": attn}
    )
    assert float(zero_loss.item()) == 0.0
