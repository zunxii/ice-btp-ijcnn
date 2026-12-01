"""Deterministic seeding and experiment provenance utilities."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_git_revision(repo_root: Path) -> str | None:
    """Return current git commit hash if available."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def save_run_manifest(
    output_dir: Path,
    config_dict: dict[str, Any],
    repo_root: Path,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist environment, git commit, and config snapshot to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    gpu_info = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpu_info.append(
                {
                    "index": i,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / 1024**3, 2),
                    "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                }
            )

    manifest = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": get_git_revision(repo_root),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpus": gpu_info,
        "pid": os.getpid(),
        "config": config_dict,
    }
    if extra:
        manifest["extra"] = extra

    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
