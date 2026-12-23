#!/usr/bin/env python3
"""
Block 4 — Clean Single-Factor Ablations (Seed 42, 3 Runs)
Unconfounds Table 1 using identical hyperparameters, identical worker seeding, and unified
spatial training-mean P3 Layer-IG baseline:
  1. `ablation_p3_only_norm_s42`: Supervise P3 only (w_p3=1.0, w_p5=0.0), keep P3+P5 LayerNorm.
  2. `ablation_p5_only_norm_s42`: Supervise P5 only (w_p3=0.0, w_p5=1.0), keep P3+P5 LayerNorm.
  3. `ablation_no_layernorm_s42`: Dual-scale loss (w_p3=0.5, w_p5=0.5), disable P5 LayerNorm (Identity).
Writes results/v13_upgrade/block4_single_factor_ablations.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "src", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v13_common import FIXED_CLASSES, NON_FIXED_POWERED6, POWERED8_CLASSES, summarize_eval_full_csvs

from swinjdx.data.dataset import CXRDataset
from swinjdx.eval.aopc import evaluate_instance_deletion_aopc
from swinjdx.eval.attribution import compute_branch_attribution_decomposition, compute_grad_cam_p3
from swinjdx.eval.localization import evaluate_instance_localization
from swinjdx.losses.faithfulness import (
    box_area_quantile_soft_dice_loss,
    compute_clamped_pos_weight,
    linear_faithfulness_weight,
    soft_dice_tau_schedule,
)
from swinjdx.models.swin_jdx import SwinJDXLite
from swinjdx.training.trainer import (
    _worker_init_fn,
    atomic_torch_save,
    compute_powered8_macro_auroc,
    resolve_amp_dtype,
    seed_everything,
    validate_effective_batch_size,
)
from swinjdx.utils.config import load_class_taxonomy, load_config


def train_single_factor_ablation(
    run_id: str,
    w_p3: float,
    w_p5: float,
    use_p5_layernorm: bool,
    cfg: dict[str, Any],
    class_list: list[str],
    powered_indices: list[int],
    pos_weight: np.ndarray,
    local_img_dir: Path,
    batch_size: int,
    grad_accum: int,
    amp_name: str,
    num_workers: int,
    seed: int = 42,
    force: bool = False,
) -> Path:
    ckpt_dir = REPO_ROOT / "checkpoints" / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best.pt"
    last_ckpt = ckpt_dir / "last.pt"
    total_epochs_cfg = int(cfg["train"].get("epochs_M3", 25))
    if best_ckpt.is_file() and last_ckpt.is_file() and not force:
        _meta = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if int(_meta.get("epoch", -1)) + 1 >= total_epochs_cfg:
            print(f"[SKIP] {run_id} completed all {total_epochs_cfg} epochs -> {best_ckpt}", flush=True)
            return best_ckpt

    validate_effective_batch_size(batch_size, grad_accum, expected=int(cfg["train"].get("effective_batch_size", 8)))
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(amp_name, device)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = SwinJDXLite(cfg, n_classes=len(class_list))
    if not use_p5_layernorm:
        model.p5_norm = nn.Identity()
    model = model.to(device)

    train_ds = CXRDataset(
        str(REPO_ROOT / "data/processed/train_manifest.jsonl"),
        class_list=class_list,
        image_size=int(cfg["backbone"]["img_size"]),
        is_train=True,
        local_ssd_cache_dir=str(local_img_dir),
        seed=seed,
        normalize_imagenet=bool(cfg["data"].get("normalize_imagenet", True)),
    )
    val_ds = CXRDataset(
        str(REPO_ROOT / "data/processed/val_manifest.jsonl"),
        class_list=class_list,
        image_size=int(cfg["backbone"]["img_size"]),
        is_train=False,
        local_ssd_cache_dir=str(local_img_dir),
        seed=seed,
        normalize_imagenet=bool(cfg["data"].get("normalize_imagenet", True)),
    )

    total_epochs = int(cfg["train"].get("epochs_M3", 25))
    ramp_epochs = int(cfg["loss"].get("lambda_faith_ramp_epochs", 5))
    lambda_faith_max = float(cfg["loss"].get("lambda_faith_max", 1.0))
    tau_start = float(cfg["loss"].get("soft_dice_tau_start", 1.0))
    tau_end = float(cfg["loss"].get("soft_dice_tau_end", 0.25))
    min_area = float(cfg["loss"].get("soft_dice_min_area_frac", 0.005))
    dice_eps = float(cfg["loss"].get("dice_epsilon", 1e-6))
    grad_clip = float(cfg["train"].get("grad_clip_norm", 1.0))
    lambda_cls = float(cfg.get("loss", {}).get("lambda_cls", 1.0))

    head_params = list(model.occurrence_head.parameters()) + list(model.classifier_head.parameters())
    head_params.extend(list(model.p3_norm.parameters()))
    head_params.extend(list(model.p5_norm.parameters()))
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(cfg["train"]["lr_backbone"])},
            {"params": head_params, "lr": float(cfg["train"]["lr_head"])},
        ],
        weight_decay=float(cfg["train"].get("weight_decay", 0.05)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(pos_weight, dtype=torch.float32, device=device))

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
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
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    start_epoch = 0
    best_val_auroc = -1.0
    if last_ckpt.exists() and not force:
        st = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model_state_dict"])
        optimizer.load_state_dict(st["optimizer_state_dict"])
        scheduler.load_state_dict(st["scheduler_state_dict"])
        if use_scaler and "scaler_state_dict" in st:
            scaler.load_state_dict(st["scaler_state_dict"])
        start_epoch = int(st["epoch"]) + 1
        best_val_auroc = float(st.get("best_val_auroc", -1.0))
        print(f"[RESUME] {run_id} from epoch {start_epoch}/{total_epochs}", flush=True)

    for epoch in range(start_epoch, total_epochs):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        lam_faith = float(linear_faithfulness_weight(epoch, lambda_faith_max=lambda_faith_max, ramp_epochs=ramp_epochs))
        tau = float(soft_dice_tau_schedule(epoch, total_epochs=total_epochs, tau_start=tau_start, tau_end=tau_end))

        model.train()
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(train_loader)
        n_steps = 0

        for step_idx, batch in enumerate(train_loader):
            imgs = batch["image"].to(device, non_blocking=True)
            targets = batch["multi_hot"].to(device, non_blocking=True)
            box_mask = batch["box_mask"].to(device, non_blocking=True)
            has_box = batch["has_box"].to(device, non_blocking=True)

            rem = n_batches - (step_idx // grad_accum) * grad_accum
            denom = min(grad_accum, rem)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model.forward_with_branches(imgs)
                l_cls = lambda_cls * (
                    0.5 * bce_fn(out["z_hat"], targets)
                    + 0.25 * bce_fn(out["z_p5"], targets)
                    + 0.25 * bce_fn(out["z_p3"], targets)
                )
                l_faith = torch.zeros((), device=device, dtype=torch.float32)
                if lam_faith > 0.0:
                    if w_p3 > 0.0:
                        lp3, _ = box_area_quantile_soft_dice_loss(
                            out["m_p3"], box_mask, has_box, tau=tau, min_area_frac=min_area, eps=dice_eps
                        )
                        l_faith = l_faith + w_p3 * lp3
                    if w_p5 > 0.0:
                        lp5, _ = box_area_quantile_soft_dice_loss(
                            out["cam_p5"], box_mask, has_box, tau=tau, min_area_frac=min_area, eps=dice_eps
                        )
                        l_faith = l_faith + w_p5 * lp5

            loss = (l_cls + lam_faith * l_faith) / float(denom)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            n_steps += 1
            if n_steps == denom or step_idx == n_batches - 1:
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                n_steps = 0

        scheduler.step()
        model.eval()
        val_logits, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device, non_blocking=True)
                out = model.forward_with_branches(imgs)
                val_logits.append(out["z_hat"].float().cpu().numpy())
                val_targets.append(batch["multi_hot"].numpy())
        val_auroc = float(
            compute_powered8_macro_auroc(
                np.concatenate(val_targets, axis=0),
                np.concatenate(val_logits, axis=0),
                powered_indices,
            )[0]
        )
        payload: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_auroc": max(best_val_auroc, val_auroc),
            "ablation_meta": {"w_p3": w_p3, "w_p5": w_p5, "use_p5_layernorm": use_p5_layernorm},
        }
        if use_scaler:
            payload["scaler_state_dict"] = scaler.state_dict()
        atomic_torch_save(payload, last_ckpt)
        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            atomic_torch_save(payload, best_ckpt)
        print(
            f"[{run_id}] Epoch {epoch+1:02d}/{total_epochs} | val_p8_auroc={val_auroc:.4f} "
            f"(best={best_val_auroc:.4f}) | {time.time()-t0:.1f}s",
            flush=True,
        )
    return best_ckpt


def evaluate_no_layernorm_full(
    best_ckpt: Path,
    cfg: dict[str, Any],
    class_list: list[str],
    powered_indices: list[int],
    local_img_dir: Path,
) -> dict[str, Any]:
    """Symmetric Table-1 evaluation for `ablation_no_layernorm_s42` using spatial training-mean P3 IG."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = int(cfg["backbone"]["img_size"])
    norm_img = bool(cfg["data"].get("normalize_imagenet", True))

    rcfg = json.loads(json.dumps(cfg))
    rcfg["backbone"]["pretrained"] = False
    model = SwinJDXLite(rcfg, n_classes=len(class_list))
    model.p5_norm = nn.Identity()
    st = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(st["model_state_dict"], strict=True)
    model.to(device).eval()

    train_ds = CXRDataset(
        str(REPO_ROOT / "data/processed/train_manifest.jsonl"),
        class_list=class_list, image_size=img_size, is_train=False,
        local_ssd_cache_dir=str(local_img_dir), normalize_imagenet=norm_img,
    )
    val_ds = CXRDataset(
        str(REPO_ROOT / "data/processed/val_manifest.jsonl"),
        class_list=class_list, image_size=img_size, is_train=False,
        local_ssd_cache_dir=str(local_img_dir), normalize_imagenet=norm_img,
    )
    test_ds = CXRDataset(
        str(REPO_ROOT / "data/processed/test_manifest.jsonl"),
        class_list=class_list, image_size=img_size, is_train=False,
        local_ssd_cache_dir=str(local_img_dir), normalize_imagenet=norm_img,
    )
    # Fit scalar calibration temperature on val_manifest.jsonl (exact eval_full.py parity)
    from scipy.optimize import minimize_scalar
    val_z_list, val_y_list = [], []
    with torch.no_grad():
        for i in range(len(val_ds)):
            vb = val_ds[i]
            vz = model.forward_with_branches(vb["image"].unsqueeze(0).to(device))["z_hat"]
            val_z_list.append(vz.float().cpu().numpy())
            val_y_list.append(vb["multi_hot"].numpy()[None, :])
    val_z_arr = np.concatenate(val_z_list, axis=0)
    val_y_arr = np.concatenate(val_y_list, axis=0)
    def _nll(t: float) -> float:
        zt = np.clip(val_z_arr / max(t, 1e-3), -50.0, 50.0)
        return float(np.mean(np.maximum(zt, 0) - zt * val_y_arr + np.log1p(np.exp(-np.abs(zt)))))
    _tres = minimize_scalar(_nll, bounds=(0.05, 10.0), method="bounded")
    t_val = float(_tres.x) if _tres.success else 1.0

    # Spatial training-mean P3 baseline (256 samples, matching eval_full.py)
    n_mean = min(256, len(train_ds))
    p3_sum = None
    with torch.no_grad():
        for start in range(0, n_mean, 16):
            end = min(start + 16, n_mean)
            imgs = torch.stack([train_ds[i]["image"] for i in range(start, end)]).to(device)
            p3 = model.forward_with_branches(imgs)["p3_nhwc"].float().sum(dim=0, keepdim=True)
            p3_sum = p3 if p3_sum is None else (p3_sum + p3)
    mean_p3 = (p3_sum / float(n_mean)).detach()

    @torch.no_grad()
    def _predict_logits_np(x_batch_np: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy(x_batch_np).to(device, dtype=torch.float32)
        return model.forward_with_branches(xt)["z_hat"].float().cpu().numpy()

    all_z, all_y = [], []
    records: list[dict[str, Any]] = []
    for idx in range(len(test_ds)):
        item = test_ds[idx]
        image_id = str(item["image_id"])
        x = item["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            out = model.forward_with_branches(x)
            p3_clean = out["p3_nhwc"].detach().clone()
            all_z.append(out["z_hat"].float().cpu().numpy())
            all_y.append(item["multi_hot"].numpy()[None, :])
            cam_up = F.interpolate(out["cam_p5"].float(), size=(img_size, img_size), mode="bilinear", align_corners=False)[0].cpu().numpy()

        has_box = item["has_box"].numpy()
        masks = item["box_mask"].numpy()
        img_2d = item["image"][0].numpy()
        for ci in np.where(has_box > 0.5)[0]:
            c_int = int(ci)
            dec = compute_branch_attribution_decomposition(
                model,
                p3_clean,
                class_idx=c_int,
                steps=24,
                internal_batch_size=16,
                target_size=img_size,
                baseline_mode="train_mean_p3_feature",
                mean_p3_baseline=mean_p3,
            )
            gc_map = compute_grad_cam_p3(model, p3_clean, class_idx=c_int, target_size=img_size)
            m_coupled = evaluate_instance_localization(dec["coupled_ig"]["heatmap"], masks[c_int])
            m_p5 = evaluate_instance_localization(dec["p5_only_ig"]["heatmap"], masks[c_int])
            m_mc = evaluate_instance_localization(dec["intrinsic_mc"], masks[c_int])
            m_cam = evaluate_instance_localization(cam_up[c_int], masks[c_int])
            m_gc = evaluate_instance_localization(gc_map, masks[c_int])
            paired_seed = zlib.crc32(f"{image_id}:{c_int}".encode()) & 0xFFFFFFFF
            aopc = evaluate_instance_deletion_aopc(
                image_2d=img_2d,
                heatmap_2d=dec["coupled_ig"]["heatmap"],
                predict_logits_fn=_predict_logits_np,
                class_idx=c_int,
                temperature_val=t_val,
                blur_sigma_px=9.0 * (float(img_size) / 448.0),
                seed=paired_seed,
            )
            records.append({
                "class_name": class_list[c_int],
                "coupled_miou_area": float(m_coupled["miou_area_matched"]),
                "p5_miou_area": float(m_p5["miou_area_matched"]),
                "mc_miou_area": float(m_mc["miou_area_matched"]),
                "cam_p5_miou_area": float(m_cam["miou_area_matched"]),
                "gradcam_miou_area": float(m_gc["miou_area_matched"]),
                "delta_raopc_excess": float(aopc["delta_raopc_excess"]),
            })

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n_instances": 0}
        return {
            "n_instances": len(sub),
            **{
                k: float(np.mean([r[k] for r in sub]))
                for k in ["coupled_miou_area", "p5_miou_area", "mc_miou_area", "cam_p5_miou_area", "gradcam_miou_area", "delta_raopc_excess"]
            },
        }

    test_auroc = float(
        compute_powered8_macro_auroc(np.concatenate(all_y, axis=0), np.concatenate(all_z, axis=0), powered_indices)[0]
    )
    return {
        "powered8_macro_auroc": test_auroc,
        "loc_all14": _agg(records),
        "loc_powered8": _agg([r for r in records if r["class_name"] in POWERED8_CLASSES]),
        "loc_fixed_mediastinal": _agg([r for r in records if r["class_name"] in FIXED_CLASSES]),
        "loc_non_fixed_powered6": _agg([r for r in records if r["class_name"] in NON_FIXED_POWERED6]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--local-img-dir", type=Path, default=Path("/content/local_data/images"))
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/v13_upgrade/block4_single_factor_ablations.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(str(REPO_ROOT / "configs/default.yaml"))
    tax = load_class_taxonomy(str(REPO_ROOT / "configs/class_taxonomy.yaml"))
    class_list = list(tax["local_classes"])
    powered_indices = [
        i for i, c in enumerate(class_list)
        if tax.get("vindr_train15k_consensus_box_images", {}).get(c, {}).get("powered_10pct_split", False)
    ]

    test_manifest = REPO_ROOT / "data/processed/test_manifest.jsonl"
    rows = [
        json.loads(line)
        for line in (REPO_ROOT / "data/processed/train_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    y_mat = np.asarray([r["multi_hot"] for r in rows], dtype=np.float32)
    pos_weight = compute_clamped_pos_weight(
        y_mat, max_weight=float(cfg["loss"].get("pos_weight_max", 20.0))
    )

    ablations = [
        ("ablation_p3_only_norm_s42", 1.0, 0.0, True),
        ("ablation_p5_only_norm_s42", 0.0, 1.0, True),
        ("ablation_no_layernorm_s42", 0.5, 0.5, False),
    ]

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"runs": {}}
    if args.out_json.exists() and not args.force:
        summary = json.loads(args.out_json.read_text(encoding="utf-8"))

    results_dir = REPO_ROOT / "results"
    for run_id, w_p3, w_p5, use_ln in ablations:
        best_ckpt = train_single_factor_ablation(
            run_id, w_p3, w_p5, use_ln, cfg, class_list, powered_indices, pos_weight,
            args.local_img_dir, args.batch_size, args.grad_accum, args.amp, args.num_workers,
            seed=42, force=args.force,
        )
        if use_ln:
            loc_csv = results_dir / f"per_image_loc_scores_{run_id}_test_manifest.csv"
            if not loc_csv.is_file() or args.force:
                subprocess.run([
                    sys.executable, str(REPO_ROOT / "scripts/eval_full.py"),
                    "--run-id", run_id,
                    "--ckpt", str(best_ckpt),
                    "--local-img-dir", str(args.local_img_dir),
                    "--run-aopc",
                    "--out-dir", str(results_dir),
                ], check=True)
            summary["runs"][run_id] = {
                "config": {"w_p3": w_p3, "w_p5": w_p5, "use_p5_layernorm": use_ln},
                "vindr_eval": summarize_eval_full_csvs(run_id, results_dir, test_manifest, class_list),
            }
        else:
            if run_id not in summary["runs"] or args.force:
                summary["runs"][run_id] = {
                    "config": {"w_p3": w_p3, "w_p5": w_p5, "use_p5_layernorm": use_ln},
                    "vindr_eval": evaluate_no_layernorm_full(
                        best_ckpt, cfg, class_list, powered_indices, args.local_img_dir
                    ),
                }
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[BLOCK 4 DONE] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
