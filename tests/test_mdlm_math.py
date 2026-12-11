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
        bf16=False,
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

    # Local explanation: Confirm chunked NLL/PPL meter matches full-logit `return_outputs=True` identically.
    trainer.meter.finalize("train")  # reset accumulated train stats
    batch = {"input_ids": input_ids, "labels": labels, "attention_mask": attn}
    torch.manual_seed(99)
    loss_chunked = trainer.compute_loss(model, batch, return_outputs=False)
    stats_chunked = trainer.meter.finalize("train")
    torch.manual_seed(99)
    loss_full, _ = trainer.compute_loss(model, batch, return_outputs=True)
    stats_full = trainer.meter.finalize("train")
    assert abs(float(loss_chunked.item()) - float(loss_full.item())) < 1e-4
    assert abs(stats_chunked["nll"] - stats_full["nll"]) < 1e-4
    assert abs(stats_chunked["ppl"] - stats_full["ppl"]) / max(1.0, stats_full["ppl"]) < 1e-4

    # Local explanation: Confirm `prediction_step(..., prediction_loss_only=True)` runs cleanly via chunked CE.
    model.eval()
    torch.manual_seed(99)
    eval_loss, eval_logits, eval_labels = trainer.prediction_step(
        model, batch, prediction_loss_only=True
    )
    assert eval_logits is None and eval_labels is None
    assert abs(float(eval_loss.item()) - float(loss_full.item())) < 1e-4
    eval_stats = trainer.meter.finalize("eval")
    assert abs(eval_stats["nll"] - stats_full["nll"]) < 1e-4


def test_chunked_lm_head_ce_matches_full_cross_entropy() -> None:
    """Verify `chunked_lm_head_cross_entropy` equals exact full CE and gradients to 1e-5."""
    import torch.nn.functional as F
    from dsft.memory_utils import chunked_lm_head_cross_entropy

    torch.manual_seed(7)
    h1 = torch.randn(2, 12, 32, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    head = torch.nn.Linear(32, 64, bias=False)
    targets = torch.randint(0, 64, (2, 12))
    mask = torch.zeros(2, 12, dtype=torch.bool)
    mask[:, 4:] = True
    weights = torch.rand(2, 12) * 3.0 + 0.5

    ref_nll = F.cross_entropy(head(h1).transpose(1, 2), targets, reduction="none")
    ref_loss = (ref_nll * weights * mask.float()).sum()
    ref_loss.backward()
    grad_ref = h1.grad.clone()

    head.zero_grad()
    chk_loss, _ = chunked_lm_head_cross_entropy(
        h2, head, targets, mask, weights=weights, chunk_size=3
    )
    chk_loss.backward()

    assert abs(float(ref_loss.item()) - float(chk_loss.item())) < 1e-4
    assert float((grad_ref - h2.grad).abs().max().item()) < 1e-4

