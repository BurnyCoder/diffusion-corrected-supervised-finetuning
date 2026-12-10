"""
Global context:
Unit tests verifying all Discrete SDEdit projection operators in
`src/dsft/diffusion/sdedit_project.py`:
1. `apply_sdedit_masking`: exact fraction masking, top-k base-surprisal targeting,
   and strict protection of final answer tokens for `D-SFT-ReasoningOnly`.
2. `infill_masked_responses` (`DreamSampler.infill` wrapper): strict preservation
   of unmasked anchor tokens and prompt tokens, zero remaining `[MASK]` tokens.
3. `remdm_edit_responses` (`remdm-conf` & `remdm-loop` ports): strict prompt
   preservation, zero remaining `[MASK]` tokens, valid vocabulary IDs.
"""

from __future__ import annotations

import torch

from dsft.diffusion.model_setup import ensure_dllm_importable
from dsft.diffusion.sdedit_project import (
    apply_sdedit_masking,
    infill_masked_responses,
    remdm_edit_responses,
)


class _TinyTokenizer:
    mask_token_id = 127
    eos_token_id = 2
    bos_token_id = 1
    pad_token_id = 2


def _tiny_model():
    dllm = ensure_dllm_importable()
    cfg = dllm.pipelines.a2d.A2DQwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = dllm.pipelines.a2d.A2DQwen2LMHeadModel(cfg)
    model.eval()
    return model


def test_apply_sdedit_masking_uniform_surprisal_and_protected() -> None:
    """Verify uniform masking count, exact top-k surprisal targeting, and answer protection."""
    resp = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    mask_id = 127
    gen = torch.Generator().manual_seed(42)

    corrupted_u, k_u = apply_sdedit_masking(resp, mask_id, t0=0.3, mode="uniform", generator=gen)
    assert k_u == 3
    assert corrupted_u.count(mask_id) == 3

    # Local explanation: Put highest surprisals at indices 1, 5, 8; verify those exact indices get masked.
    surps = [0.1, 9.5, 0.2, 0.3, 0.4, 8.7, 0.2, 0.1, 7.9, 0.5]
    corrupted_s, k_s = apply_sdedit_masking(
        resp, mask_id, t0=0.3, mode="surprisal", generator=gen, token_surprisals=surps
    )
    assert k_s == 3
    assert [i for i, tok in enumerate(corrupted_s) if tok == mask_id] == [1, 5, 8]

    # Local explanation: Protect index 1 (even though it has highest surprisal!) -> must stay untouched.
    prot = [False, True, False, False, False, False, False, False, False, False]
    corrupted_p, _ = apply_sdedit_masking(
        resp,
        mask_id,
        t0=0.3,
        mode="surprisal",
        generator=gen,
        token_surprisals=surps,
        protected_mask=prot,
    )
    assert corrupted_p[1] == 11
    assert corrupted_p[5] == mask_id and corrupted_p[8] == mask_id


def test_infill_masked_responses_preserves_unmasked_tokens() -> None:
    """Verify `DreamSampler.infill()` replaces all `[MASK]` tokens while keeping anchors fixed."""
    model = _tiny_model()
    tok = _TinyTokenizer()

    prompts = [[1, 10, 11, 12], [1, 13, 14]]
    masked_resps = [[20, 127, 22, 127, 24], [30, 127, 32, 33]]
    out = infill_masked_responses(
        model, tok, prompts, masked_resps, steps=4, temperature=0.0, top_p=1.0
    )

    assert len(out) == 2
    assert len(out[0]) == 5 and len(out[1]) == 4
    # Local explanation: Unmasked positions must remain 100% identical; no `[MASK]` may remain.
    assert out[0][0] == 20 and out[0][2] == 22 and out[0][4] == 24
    assert out[1][0] == 30 and out[1][2] == 32 and out[1][3] == 33
    assert 127 not in out[0] and 127 not in out[1]


def test_remdm_edit_responses_conf_and_loop() -> None:
    """Verify both `remdm-conf` and `remdm-loop` emit clean non-mask responses of exact length."""
    model = _tiny_model()
    tok = _TinyTokenizer()

    prompts = [[1, 10, 11, 12], [1, 13, 14]]
    resps = [[20, 21, 22, 23, 24, 25], [30, 31, 32, 33]]

    for strat in ("remdm-conf", "remdm-loop"):
        out = remdm_edit_responses(
            model,
            tok,
            prompts,
            resps,
            steps=6,
            eta=0.15,
            t_start=0.4,
            temperature=0.8,
            strategy=strat,
            seed=42,
        )
        assert len(out) == 2
        assert len(out[0]) == len(resps[0])
        assert len(out[1]) == len(resps[1])
        assert 127 not in out[0] and 127 not in out[1]
        assert all(0 <= t < 127 for t in out[0] + out[1])
