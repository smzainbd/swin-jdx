"""
src/swinjdx/utils/checkpoint.py — resume-from-checkpoint pattern with reproducibility metadata.

Reproducible checkpoint management:
1. Smoke-test runs and full runs NEVER share a checkpoint path (`checkpoints/smoke/` vs `checkpoints/`).
2. Every saved checkpoint embeds a frozen snapshot of the run's `config` dict, `seed`, and the current
   `git_sha` (or `"unknown"` if outside a git worktree) so any table or figure can be traced back to
   its exact code commit and hyperparameter state.
"""
from __future__ import annotations

import copy
import os
import subprocess
from typing import Any


def get_git_sha(cwd: str | None = None) -> str:
    """Return the current short Git commit SHA, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd or os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return out if out else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def checkpoint_path(root_ckpt_dir: str, name: str, is_smoke_test: bool = False) -> str:
    if is_smoke_test:
        smoke_dir = os.path.join(root_ckpt_dir, "smoke")
        os.makedirs(smoke_dir, exist_ok=True)
        return os.path.join(smoke_dir, f"{name}_smoke.pt")
    os.makedirs(root_ckpt_dir, exist_ok=True)
    return os.path.join(root_ckpt_dir, f"{name}.pt")


def save_checkpoint(
    path: str,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    epoch: int,
    best_metric: float,
    cfg: dict | None = None,
    seed: int | None = None,
) -> None:
    import torch

    tmp_path = f"{path}.tmp"
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "git_sha": get_git_sha(),
        "config_snapshot": copy.deepcopy(cfg) if cfg is not None else None,
        "seed": int(seed) if seed is not None else None,
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint_if_exists(
    path: str,
    model: Any,
    optimizer: Any = None,
    scheduler: Any = None,
    device: str = "cpu",
) -> tuple[int, float]:
    """
    Returns (start_epoch, best_metric_so_far). If no checkpoint exists,
    returns (0, -inf) so the training loop starts fresh without special-casing.
    """
    if not os.path.exists(path):
        return 0, float("-inf")

    import torch

    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    return int(ckpt["epoch"]) + 1, float(ckpt["best_metric"])
