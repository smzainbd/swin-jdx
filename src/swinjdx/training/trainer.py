"""
src/swinjdx/training/trainer.py — Fixed-Epoch Trainer for SwinJDX.

Implements the SwinJDX-Lite training loop:
- Hardware-invariant `effective_batch_size == 8` (`batch_size * grad_accum_steps == 8`).
- AMP `bf16` (GPU) or `fp16` with `GradScaler` + `scaler.unscale_` before `clip_grad_norm_`.
- Proper gradient-accumulation scaling including remainder batches at epoch end.
- `train_dataset.set_epoch(epoch)` called every epoch with `persistent_workers=False` on `train_loader`
  so workers never freeze at epoch 0.
- `BCEWithLogitsLoss(pos_weight <= 20.0)` + `box_area_quantile_soft_dice_loss(tau: 1.0 -> 0.25, fp32)`.
- Fixed 25 epochs (`early_stopping: false`), best checkpoint selected by `val_powered8_macro_auroc`.
- Atomic `.tmp -> os.replace` checkpoints every epoch (`last.pt`) and every `checkpoint_every_minutes`
  (`mid_epoch_backup.pt`, never overwriting `last.pt` mid-epoch so `--resume` is clean).
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
except ImportError:  # pragma: no cover - sandbox without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_git_sha(repo_root: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def validate_effective_batch_size(batch_size: int, grad_accum_steps: int, expected: int = 8) -> None:
    eff = int(batch_size) * int(grad_accum_steps)
    if eff != int(expected):
        raise ValueError(
            f"Hardware-invariance violation: batch_size ({batch_size}) * grad_accum_steps "
            f"({grad_accum_steps}) = {eff}, expected effective_batch_size == {expected}."
        )


def resolve_amp_dtype(amp_name: str, device: Any) -> Any:
    name = str(amp_name).lower()
    if torch is None or device.type != "cuda":
        return None
    if name == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if name == "fp16":
        return torch.float16
    if name in ("fp32", "none", "off"):
        return None
    raise ValueError(f"Unsupported amp_dtype={amp_name!r}; expected 'bf16', 'fp16', or 'fp32'.")


def compute_powered8_macro_auroc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    powered_indices: Sequence[int],
) -> tuple[float, float]:
    """Compute powered-8 macro AUROC and descriptive all-14 macro AUROC using exact Mann-Whitney U."""
    from swinjdx.eval.stats import fast_roc_auc

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_cls = y_true.shape[1]

    per_cls = {}
    for c in range(n_cls):
        if 0 < int(y_true[:, c].sum()) < len(y_true):
            per_cls[c] = fast_roc_auc(y_true[:, c], y_prob[:, c])

    pow_vals = [per_cls[c] for c in powered_indices if c in per_cls]
    all_vals = list(per_cls.values())
    pow_macro = float(np.mean(pow_vals)) if pow_vals else float("nan")
    all_macro = float(np.mean(all_vals)) if all_vals else float("nan")
    return pow_macro, all_macro


def run_training(
    model: Any,
    train_dataset: Any,
    val_dataset: Any,
    cfg: dict[str, Any],
    run_id: str,
    seed: int,
    lambda_faith_max: float,
    held_out_class_idx: int | None,
    powered_class_indices: Sequence[int],
    pos_weight: Any,
    ckpt_dir: Path,
    results_dir: Path,
    batch_size: int = 8,
    grad_accum_steps: int = 1,
    amp_name: str = "bf16",
    num_workers: int = 4,
    epochs_override: int | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute full deterministic training loop with atomic Drive-safe checkpointing."""
    if torch is None:
        raise RuntimeError("PyTorch is required to run training.")

    expected_eff = int(cfg.get("train", {}).get("effective_batch_size", 8))
    validate_effective_batch_size(batch_size, grad_accum_steps, expected=expected_eff)
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(amp_name, device)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = model.to(device)
    total_epochs = int(epochs_override or cfg["train"].get("epochs_M3", 25))
    ramp_epochs = int(cfg["loss"].get("lambda_faith_ramp_epochs", 5))
    tau_start = float(cfg["loss"].get("soft_dice_tau_start", 1.0))
    tau_end = float(cfg["loss"].get("soft_dice_tau_end", 0.25))
    min_area = float(cfg["loss"].get("soft_dice_min_area_frac", 0.005))
    dice_eps = float(cfg["loss"].get("dice_epsilon", 1e-6))
    grad_clip = float(cfg["train"].get("grad_clip_norm", 1.0))
    ckpt_every_sec = float(cfg["train"].get("checkpoint_every_minutes", 20)) * 60.0

    # Differential learning rates: lr_backbone for backbone, lr_head for norm/occurrence/classifier heads
    lr_backbone = float(cfg["train"]["lr_backbone"])
    lr_head = float(cfg["train"]["lr_head"])
    weight_decay = float(cfg["train"].get("weight_decay", 0.05))
    lambda_cls = float(cfg.get("loss", {}).get("lambda_cls", 1.0))
    head_params = list(model.occurrence_head.parameters()) + list(model.classifier_head.parameters())
    if hasattr(model, "p3_norm"):
        head_params.extend(list(model.p3_norm.parameters()))
    if hasattr(model, "p5_norm"):
        head_params.extend(list(model.p5_norm.parameters()))
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)
    bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(pos_weight, dtype=torch.float32, device=device))

    from swinjdx.losses.faithfulness import (
        box_area_quantile_soft_dice_loss,
        linear_faithfulness_weight,
        soft_dice_tau_schedule,
    )

    gen = torch.Generator()
    gen.manual_seed(seed)
    # persistent_workers=False on train_loader guarantees workers always pick up set_epoch(epoch)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
        worker_init_fn=_worker_init_fn,
        generator=gen,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    run_ckpt_dir = ckpt_dir / run_id
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = run_ckpt_dir / "last.pt"
    mid_backup_path = run_ckpt_dir / "mid_epoch_backup.pt"
    best_ckpt_path = run_ckpt_dir / "best.pt"

    run_results_dir = results_dir / "runs" / run_id
    run_results_dir.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = run_results_dir / "metrics.jsonl"

    start_epoch = 0
    best_val_auroc = -1.0
    if resume and last_ckpt_path.exists():
        state = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if use_scaler and "scaler_state_dict" in state:
            scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_val_auroc = float(state.get("best_val_auroc", -1.0))
        print(f"[RESUME] Loaded {last_ckpt_path} -> resuming at epoch {start_epoch}/{total_epochs}")

    git_sha = get_git_sha()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    last_time_save = time.time()

    for epoch in range(start_epoch, total_epochs):
        t0 = time.time()
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        lam_faith = (
            float(linear_faithfulness_weight(epoch, lambda_faith_max=lambda_faith_max, ramp_epochs=ramp_epochs))
            if lambda_faith_max > 0.0
            else 0.0
        )
        tau = float(soft_dice_tau_schedule(epoch, total_epochs=total_epochs, tau_start=tau_start, tau_end=tau_end))

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_cls = 0.0
        running_faith = 0.0
        n_batches = len(train_loader)
        n_steps_in_window = 0

        for step_idx, batch in enumerate(train_loader):
            imgs = batch["image"].to(device, non_blocking=True)
            targets = batch["multi_hot"].to(device, non_blocking=True)
            box_mask = batch["box_mask"].to(device, non_blocking=True)
            has_box = batch["has_box"].to(device, non_blocking=True)

            rem = n_batches - (step_idx // grad_accum_steps) * grad_accum_steps
            denom = min(grad_accum_steps, rem)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model.forward_with_branches(imgs)
                l_cls = lambda_cls * (
                    0.5 * bce_loss_fn(out["z_hat"], targets)
                    + 0.25 * bce_loss_fn(out["z_p5"], targets)
                    + 0.25 * bce_loss_fn(out["z_p3"], targets)
                )

            if lam_faith > 0.0:
                n_cls = int(out["m_p3"].shape[1])
                held_mask = None
                if held_out_class_idx is not None:
                    held_mask = [1 if c == int(held_out_class_idx) else 0 for c in range(n_cls)]
                l_faith_p3, _ = box_area_quantile_soft_dice_loss(
                    out["m_p3"],
                    box_mask,
                    has_box,
                    held_out_class_mask=held_mask,
                    tau=tau,
                    min_area_frac=min_area,
                    eps=dice_eps,
                )
                l_faith_p5, _ = box_area_quantile_soft_dice_loss(
                    out["cam_p5"],
                    box_mask,
                    has_box,
                    held_out_class_mask=held_mask,
                    tau=tau,
                    min_area_frac=min_area,
                    eps=dice_eps,
                )
                l_faith = 0.5 * l_faith_p3 + 0.5 * l_faith_p5
            else:
                l_faith = torch.zeros((), device=device, dtype=torch.float32)

            loss = (l_cls + lam_faith * l_faith) / float(denom)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_cls += float(l_cls.detach().cpu().item())
            running_faith += float(l_faith.detach().cpu().item())
            n_steps_in_window += 1

            is_boundary = (n_steps_in_window == denom) or (step_idx == n_batches - 1)
            if is_boundary:
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                n_steps_in_window = 0

            # Periodic 20-min mid-epoch safety checkpoint (isolated from last.pt)
            if (time.time() - last_time_save) >= ckpt_every_sec:
                atomic_torch_save(
                    {
                        "epoch": epoch - 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "scaler_state_dict": scaler.state_dict() if use_scaler else {},
                        "best_val_auroc": best_val_auroc,
                        "seed": seed,
                        "git_sha": git_sha,
                        "gpu_name": gpu_name,
                        "amp_dtype": amp_name,
                        "config_snapshot": cfg,
                    },
                    mid_backup_path,
                )
                last_time_save = time.time()

        scheduler.step()

        model.eval()
        val_y_list: list[np.ndarray] = []
        val_p_list: list[np.ndarray] = []
        val_p5_list: list[np.ndarray] = []
        val_p3_list: list[np.ndarray] = []
        val_z5_list: list[np.ndarray] = []
        val_z3_list: list[np.ndarray] = []
        with torch.inference_mode():
            for vbatch in val_loader:
                vimgs = vbatch["image"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    vout = model.forward_with_branches(vimgs)
                val_p_list.append(torch.sigmoid(vout["z_hat"].float()).detach().cpu().numpy())
                val_p5_list.append(torch.sigmoid(vout["z_p5"].float()).detach().cpu().numpy())
                val_p3_list.append(torch.sigmoid(vout["z_p3"].float()).detach().cpu().numpy())
                val_z5_list.append(vout["z_p5"].float().detach().cpu().numpy())
                val_z3_list.append(vout["z_p3"].float().detach().cpu().numpy())
                val_y_list.append(vbatch["multi_hot"].numpy())

        y_true_val = np.concatenate(val_y_list, axis=0)
        y_prob_val = np.concatenate(val_p_list, axis=0)
        y_p5_val = np.concatenate(val_p5_list, axis=0)
        y_p3_val = np.concatenate(val_p3_list, axis=0)
        z5_flat = np.concatenate(val_z5_list, axis=0).ravel()
        z3_flat = np.concatenate(val_z3_list, axis=0).ravel()
        val_corr_p5_p3 = (
            float(np.corrcoef(z5_flat, z3_flat)[0, 1])
            if np.std(z5_flat) > 1e-8 and np.std(z3_flat) > 1e-8
            else 0.0
        )
        val_pow8, val_all14 = compute_powered8_macro_auroc(y_true_val, y_prob_val, powered_class_indices)
        val_p5_pow8, _ = compute_powered8_macro_auroc(y_true_val, y_p5_val, powered_class_indices)
        val_p3_pow8, _ = compute_powered8_macro_auroc(y_true_val, y_p3_val, powered_class_indices)

        t_epoch = time.time() - t0
        peak_vram_gb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )

        rec = {
            "run_id": run_id,
            "epoch": epoch,
            "seed": seed,
            "lambda_faith": lam_faith,
            "tau": tau,
            "train_cls_loss": running_cls / max(n_batches, 1),
            "train_faith_loss": running_faith / max(n_batches, 1),
            "val_powered8_macro_auroc": val_pow8,
            "val_all14_macro_auroc": val_all14,
            "val_p5_pow8": val_p5_pow8,
            "val_p3_pow8": val_p3_pow8,
            "val_corr_p5_p3": round(val_corr_p5_p3, 4),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "t_epoch_sec": round(t_epoch, 2),
            "gpu_name": gpu_name,
            "amp_dtype": amp_name,
        }
        with metrics_jsonl.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_scaler else {},
            "best_val_auroc": max(best_val_auroc, val_pow8),
            "seed": seed,
            "git_sha": git_sha,
            "gpu_name": gpu_name,
            "amp_dtype": amp_name,
            "config_snapshot": cfg,
        }
        atomic_torch_save(ckpt_payload, last_ckpt_path)
        last_time_save = time.time()

        if np.isfinite(val_pow8) and val_pow8 > best_val_auroc:
            best_val_auroc = val_pow8
            atomic_torch_save(ckpt_payload, best_ckpt_path)

        print(
            f"[{run_id}] ep {epoch:02d}/{total_epochs - 1:02d} | cls={rec['train_cls_loss']:.4f} "
            f"faith={rec['train_faith_loss']:.4f} | val_pow8={val_pow8:.4f} "
            f"(p5={val_p5_pow8:.4f} p3={val_p3_pow8:.4f} r={val_corr_p5_p3:+.2f} best={best_val_auroc:.4f}) "
            f"| vram={peak_vram_gb:.2f}G | {t_epoch:.1f}s"
        )

    return {
        "run_id": run_id,
        "best_val_powered8_macro_auroc": best_val_auroc,
        "best_ckpt": str(best_ckpt_path),
        "metrics_jsonl": str(metrics_jsonl),
    }
