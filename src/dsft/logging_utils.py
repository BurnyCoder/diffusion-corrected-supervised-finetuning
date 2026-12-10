"""
Global context:
Timestamped real-time logging and untruncated LLM I/O tracing for D-SFT.
Guarantees that every run writes human-readable timestamped logs simultaneously
to stdout and `logs/<run>_<timestamp>.log`, logs full prompts and LLM outputs
without truncation to JSONL, and streams scalar training/eval metrics to
`logs/telemetry/<run>.jsonl` for the real-time dashboard.
Ref: Python standard library `logging` (https://docs.python.org/3/library/logging.html).
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp string safe for logs and JSON records."""
    # Local explanation: Use timezone-aware UTC clock to avoid local DST ambiguity.
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_timestamp() -> str:
    """Return a filesystem-safe UTC timestamp (`YYYYMMDD_HHMMSS`)."""
    # Local explanation: Format without colons so filenames work on Windows and Linux.
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def setup_run_logger(run_name: str, logs_dir: Path) -> tuple[logging.Logger, Path]:
    """
    Global context: Create a dedicated logger that streams unbuffered timestamped
    messages to both terminal stdout and a timestamped file under `logs/`.
    """
    # Local explanation: Ensure target directory exists and compute unique log filename.
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{run_name}_{file_timestamp()}.log"

    # Local explanation: Build isolated named logger so handlers never duplicate across runs.
    logger = logging.getLogger(f"dsft.{run_name}.{log_path.stem}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Local explanation: Attach UTF-8 file handler and live stdout stream handler.
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.info("Initialized run logger | run=%s | log_file=%s", run_name, log_path)
    return logger, log_path


def append_jsonl_durable(path: Path, record: dict[str, Any]) -> None:
    """
    Global context: Atomically append one JSONL record with `flush()` + `os.fsync()`
    so resumable rollout, projection, MCMC, and eval runs survive OS restarts cleanly.
    Ref: `external/finetuning-with-sampling/boost_sci.py:244` (`append_jsonl`).
    """
    # Local explanation: Create parent folders, serialize UTF-8 JSON without truncation, fsync.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read all valid JSON objects from a JSONL file, ignoring blank/corrupted tail lines."""
    # Local explanation: Return empty list if checkpoint file does not exist yet.
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError:
                # Local explanation: Skip a half-written trailing line after abrupt crash.
                continue
    return rows


class LLMTraceLogger:
    """
    Global context: Records full, untruncated prompts and LLM generations in real
    time to both the timestamped run log and a structured `.jsonl` trace file.
    """

    def __init__(
        self,
        run_name: str,
        logs_dir: Path,
        logger: logging.Logger,
        echo_to_console: bool = False,
    ) -> None:
        # Local explanation: Create paired JSONL trace file alongside run `.log`.
        self.logger = logger
        self.echo_to_console = echo_to_console
        self.trace_path = logs_dir / f"{run_name}_llm_io_{file_timestamp()}.jsonl"

    def log_io(
        self,
        phase: str,
        example_id: str | int,
        model_id: str,
        prompt: str,
        output: str,
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Persist one untruncated prompt/response interaction immediately."""
        # Local explanation: Build complete structured record with UTC timestamp.
        record = {
            "timestamp": utc_timestamp(),
            "phase": phase,
            "example_id": example_id,
            "model_id": model_id,
            "prompt": prompt,
            "output": output,
            "meta": meta or {},
        }
        append_jsonl_durable(self.trace_path, record)
        # Local explanation: Optionally emit full prompt/output to terminal/file log.
        if self.echo_to_console:
            self.logger.info(
                "[LLM_IO phase=%s id=%s model=%s]\n--- PROMPT ---\n%s\n--- OUTPUT ---\n%s\n--- END ---",
                phase,
                example_id,
                model_id,
                prompt,
                output,
            )


class TelemetryWriter:
    """
    Global context: Streams real-time training/evaluation metrics (loss, eval accuracy,
    step, VRAM, throughput) to `logs/telemetry/<run>.jsonl` for `dashboard_server.py`.
    """

    def __init__(self, run_name: str, telemetry_dir: Path) -> None:
        # Local explanation: Bind writer to stable per-run telemetry file so restarts append cleanly.
        self.run_name = run_name
        self.path = telemetry_dir / f"{run_name}.jsonl"

    def emit(self, event_type: str, metrics: dict[str, Any]) -> None:
        """Write one timestamped telemetry event immediately to disk."""
        # Local explanation: Merge metadata and numeric metrics into one flat JSONL row.
        payload = {
            "timestamp": utc_timestamp(),
            "run_name": self.run_name,
            "event_type": event_type,
            **metrics,
        }
        append_jsonl_durable(self.path, payload)
