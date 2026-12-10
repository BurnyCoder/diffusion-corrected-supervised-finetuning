"""
Global context:
Package root for Diffusion-Corrected Supervised Finetuning (`dsft`).
Loads `.env` immediately on package import so `HF_HOME`, `HF_HUB_CACHE`,
`HF_DATASETS_CACHE`, and `HF_HUB_DISABLE_SYMLINKS_WARNING` are set in `os.environ`
BEFORE `huggingface_hub`, `transformers`, or `datasets` freeze cache paths at import time.
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

# Local explanation: Populate `os.environ` from repo `.env` at earliest possible import point.
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
if _ENV_FILE.exists():
    load_dotenv(dotenv_path=_ENV_FILE, override=False)
