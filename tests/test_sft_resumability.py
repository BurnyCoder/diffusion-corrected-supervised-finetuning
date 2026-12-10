"""
Global context:
Unit & integration tests verifying:
1. Statistical functions in `src/dsft/analysis/stats.py` (bootstrap CI, exact McNemar,
   multi-seed cluster-paired bootstrap with zero pseudoreplication, Holm-Bonferroni, Spearman).
2. `unbiased_pass_at_k` edge cases & exact combinatorics.
3. Live FastAPI dashboard `/api/state` and HTML endpoint (`src/dsft/training/dashboard_server.py`).
4. Durable JSONL resumability (`append_jsonl_durable` / `load_jsonl` tolerating trailing crash line).
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from dsft.analysis.stats import (
    bootstrap_mean_ci,
    cluster_paired_multiseed_bootstrap,
    holm_bonferroni,
    paired_mcnemar_and_bootstrap,
    spearman_scaling_correlation,
)
from dsft.eval.evaluate import unbiased_pass_at_k
from dsft.logging_utils import TelemetryWriter, append_jsonl_durable, load_jsonl
from dsft.training.dashboard_server import create_dashboard_app


def test_statistical_tests_exact_behavior() -> None:
    """Verify bootstrap CI, McNemar exact test, cluster bootstrap, Holm-Bonferroni & Spearman."""
    ci = bootstrap_mean_ci([1, 1, 1, 0, 1, 0, 1, 1, 1, 0], n_resamples=1000, seed=0)
    assert abs(ci.mean - 0.7) < 1e-9
    assert 0.0 <= ci.ci_low <= ci.mean <= ci.ci_high <= 1.0

    # Local explanation: Construct strongly asymmetric discordant pairs (15 vs 1) -> significant p < 0.01.
    a = [1] * 25 + [0] * 15
    b = [1] * 10 + [0] * 15 + [1] * 1 + [0] * 14
    comp = paired_mcnemar_and_bootstrap(a, b, n_resamples=1000, seed=0)
    assert comp.a_only_correct == 15
    assert comp.b_only_correct == 1
    assert comp.mcnemar_p < 0.01
    assert comp.ci_low > 0.0

    # Local explanation: Cluster-paired multi-seed bootstrap preserves effective sample size `n=40`.
    cl = cluster_paired_multiseed_bootstrap([a, a, a], [b, b, b], n_resamples=1000, seed=0)
    assert cl.n == len(a)
    assert abs(cl.mean - comp.delta_mean) < 1e-9

    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert abs(adj[0] - 0.04) < 1e-9
    assert abs(adj[2] - 0.09) < 1e-9
    assert abs(adj[1] - 0.09) < 1e-9  # monotonicity enforced by step-down running_max
    assert abs(adj[3] - 0.20) < 1e-9

    rho, pval = spearman_scaling_correlation([1.0, 2.0, 3.0, 4.0], [0.50, 0.55, 0.62, 0.70])
    assert abs(rho - 1.0) < 1e-9
    assert pval < 0.05


def test_unbiased_pass_at_k() -> None:
    """Verify exact combinatorics of `unbiased_pass_at_k`."""
    assert unbiased_pass_at_k(10, 0, 1) == 0.0
    assert unbiased_pass_at_k(10, 10, 1) == 1.0
    assert abs(unbiased_pass_at_k(4, 1, 2) - 0.5) < 1e-9
    assert unbiased_pass_at_k(4, 3, 2) == 1.0


def test_durable_jsonl_resumes_past_corrupted_tail(tmp_path) -> None:
    """Verify `load_jsonl` survives an abrupt mid-write trailing crash line."""
    p = tmp_path / "checkpoint.jsonl"
    append_jsonl_durable(p, {"idx": 0, "val": "ok"})
    append_jsonl_durable(p, {"idx": 1, "val": "ok2"})
    with p.open("a", encoding="utf-8") as fh:
        fh.write('{"idx": 2, "truncated": ')  # Simulate OS power loss mid-line
    rows = load_jsonl(p)
    assert len(rows) == 2
    assert [r["idx"] for r in rows] == [0, 1]


def test_live_dashboard_endpoints(tmp_path) -> None:
    """Verify live FastAPI dashboard returns telemetry streams and result summaries."""
    t_dir = tmp_path / "telemetry"
    r_dir = tmp_path / "results"
    t_dir.mkdir()
    r_dir.mkdir()

    tw = TelemetryWriter("demo_run", t_dir)
    tw.emit("sft_step", {"step": 1, "loss": 1.42, "vram_gb": 5.1})
    (r_dir / "eval_demo.json").write_text(
        json.dumps({"run_name": "demo_run", "domain": "chemistry", "accuracy": 0.62}),
        encoding="utf-8",
    )

    app = create_dashboard_app(telemetry_dir=t_dir, results_dir=r_dir)
    client = TestClient(app)
    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "D-SFT" in html_resp.text

    state = client.get("/api/state").json()
    assert "demo_run" in state["telemetry"]
    assert state["telemetry"]["demo_run"][0]["loss"] == 1.42
    assert state["results"][0]["accuracy"] == 0.62


def test_trl_sft_completion_only_loss_and_resume(tmp_path) -> None:
    """
    Global context: Verify `trl==0.25.1` `SFTTrainer(completion_only_loss=True)` strictly
    masks prompt tokens to `-100` in its collated batch and cleanly resumes from a checkpoint.
    """
    import torch
    from datasets import Dataset
    from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from trl import SFTConfig, SFTTrainer

    # Local explanation: Build a tiny self-contained offline tokenizer & 2-layer Qwen2 model.
    vocab = {
        "<pad>": 0, "<eos>": 1, "User": 2, "solve": 3, "two": 4, "plus": 5,
        "Assistant": 6, "answer": 7, "is": 8, "four": 9,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    tok_backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend, pad_token="<pad>", eos_token="<eos>"
    )

    cfg = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model = Qwen2ForCausalLM(cfg)
    ds = Dataset.from_list(
        [{"prompt": "User solve two plus two Assistant", "completion": " answer is four <eos>"}] * 4
    )

    out_dir = tmp_path / "sft_ckpt_test"
    sft_args = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=2,
        max_steps=1,
        save_strategy="steps",
        save_steps=1,
        completion_only_loss=True,
        report_to="none",
        use_cpu=True,
        dataloader_num_workers=0,
    )
    trainer = SFTTrainer(model=model, args=sft_args, train_dataset=ds, processing_class=tok)
    batch = next(iter(trainer.get_train_dataloader()))
    # Local explanation: Prompt tokens must have label `-100`, completion tokens must be >= 0!
    assert (batch["labels"][:, :3] == -100).all(), f"Prompt tokens were not masked: {batch['labels']}"
    assert (batch["labels"] != -100).any(), "Completion tokens were unexpectedly all masked!"

    trainer.train()
    ckpts = list(out_dir.glob("checkpoint-*"))
    assert len(ckpts) == 1

    # Local explanation: Resume from checkpoint-1 to max_steps=2 without error.
    sft_args_resume = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=2,
        max_steps=2,
        completion_only_loss=True,
        report_to="none",
        use_cpu=True,
        dataloader_num_workers=0,
    )
    trainer2 = SFTTrainer(model=model, args=sft_args_resume, train_dataset=ds, processing_class=tok)
    res2 = trainer2.train(resume_from_checkpoint=str(ckpts[0]))
    assert res2.global_step == 2

