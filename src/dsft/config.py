r"""
Global context:
Centralized typed configuration loader for Diffusion-Corrected Supervised
Finetuning (D-SFT). Loads non-secret path/model defaults from `.env` via
`python-dotenv` (https://github.com/theskumar/python-dotenv) so all heavy
rollouts, model weights, and checkpoints stay under `DSFT_WORK_DIR` (D:\AI)
while immutable JSON results and timestamped logs live in the repository.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


# Local explanation: Locate repository root from `src/dsft/config.py` (3 parents up).
REPO_ROOT = Path(__file__).resolve().parents[2]


def load_project_env(env_path: Path | None = None) -> None:
    r"""
    Global context: Load `.env` once and propagate Hugging Face cache variables
    so `transformers`, `datasets`, and `huggingface_hub` write to shared `D:\AI\hf_cache`.
    """
    # Local explanation: Read `.env` without overriding explicit shell env vars.
    target = env_path or (REPO_ROOT / ".env")
    if target.exists():
        load_dotenv(dotenv_path=target, override=False)


@dataclass(frozen=True)
class ProjectPaths:
    """
    Global context: Canonical directory layout separating lightweight git-tracked
    results/logs/reports from large disk artifacts under `DSFT_WORK_DIR`.
    """

    repo_root: Path
    work_dir: Path
    fws_repo: Path
    dllm_repo: Path
    results_dir: Path
    logs_dir: Path
    telemetry_dir: Path
    reports_dir: Path
    rollouts_dir: Path
    projected_dir: Path
    checkpoints_dir: Path
    eval_cache_dir: Path

    def ensure_dirs(self) -> None:
        """Create all runtime output directories idempotently."""
        # Local explanation: Iterate over writable artifact dirs and create parents safely.
        for path in (
            self.results_dir,
            self.logs_dir,
            self.telemetry_dir,
            self.rollouts_dir,
            self.projected_dir,
            self.checkpoints_dir,
            self.eval_cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DSFTConfig:
    """
    Global context: Immutable top-level experiment configuration matching
    `reports/preregistration.md` and `reports/planned-runs.md`.
    """

    paths: ProjectPaths
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    diffusion_init_model: str = "Qwen/Qwen2.5-0.5B"
    cross_model: str = "allenai/OLMo-2-0425-1B-Instruct"
    hf_namespace: str = "BurnyCoder"
    hf_collection_slug: str = ""
    dashboard_port: int = 8765
    default_seeds: tuple[int, ...] = field(default=(42, 1337, 2026))


def get_config(env_path: Path | None = None) -> DSFTConfig:
    """Build a resolved `DSFTConfig` from `.env` and environment defaults."""
    # Local explanation: Ensure `.env` variables are loaded before reading `os.environ`.
    load_project_env(env_path)
    work_dir = Path(
        os.environ.get("DSFT_WORK_DIR", str(REPO_ROOT / ".work"))
    ).expanduser()

    # Local explanation: Assemble all repo-local and external storage paths.
    paths = ProjectPaths(
        repo_root=REPO_ROOT,
        work_dir=work_dir,
        fws_repo=REPO_ROOT / "external" / "finetuning-with-sampling",
        dllm_repo=REPO_ROOT / "external" / "dllm",
        results_dir=REPO_ROOT / "results",
        logs_dir=REPO_ROOT / "logs",
        telemetry_dir=REPO_ROOT / "logs" / "telemetry",
        reports_dir=REPO_ROOT / "reports",
        rollouts_dir=work_dir / "rollouts",
        projected_dir=work_dir / "projected",
        checkpoints_dir=work_dir / "checkpoints",
        eval_cache_dir=work_dir / "eval_cache",
    )
    paths.ensure_dirs()

    # Local explanation: Read model/HF overrides from `.env` with preregistered defaults.
    return DSFTConfig(
        paths=paths,
        base_model=os.environ.get("DSFT_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
        diffusion_init_model=os.environ.get(
            "DSFT_DIFFUSION_INIT_MODEL", "Qwen/Qwen2.5-0.5B"
        ),
        cross_model=os.environ.get("DSFT_CROSS_MODEL", "allenai/OLMo-2-0425-1B-Instruct"),
        hf_namespace=os.environ.get("DSFT_HF_NAMESPACE", "BurnyCoder"),
        hf_collection_slug=os.environ.get("DSFT_HF_COLLECTION_SLUG", ""),
        dashboard_port=int(os.environ.get("DSFT_DASHBOARD_PORT", "8765")),
    )
