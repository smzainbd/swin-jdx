#!/usr/bin/env python3
"""
scripts/eval_full.py — Confirmatory Evaluation for SwinJDX.

Evaluates any frozen checkpoint (`M2`, `M3`, `M3b`, `M3c`) on `test_manifest.jsonl` (`internal_1500`)
or `official_test_manifest.jsonl`, computing:
- Calibrated & raw predicted probabilities (for Table 1 DeLong / BCa AUROC).
- Branch-decomposed 24-step Layer-IG (`coupled`, `p5_only`, `p3_only`), intrinsic `M_c`, and Grad-CAM.
- All 6 scale-invariant localization metrics (`miou_area_matched`, `pixel_auprc`,
  `normalized_pixel_auprc`, `pointing_hit_rate`, `energy_in_box`, `miou_top20`).
- Optional 10-step confidence-normalized excess deletion AOPC (`delta_raopc_excess`,
  `delta_aopc_cal_excess`, `delta_aopc_logit_excess`).
- Emits DUA-safe CSVs (`results/per_image_cls_scores_<run_id>_<split>.csv` and
  `results/per_image_loc_scores_<run_id>_<split>.csv`) containing ONLY
  `image_id`, `run_id`, `seed`, `class_idx`, and predicted scores/metrics (NEVER raw GT labels/boxes).
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Any
import zlib

import numpy as np


FORBIDDEN_DUA_COLUMNS = {
    "y_true",
    "gt_label",
    "multi_hot",
    "boxes",
    "gt_boxes",
    "gt_mask",
    "x_min",
    "y_min",
    "x_max",
    "y_max",
    "label",
    "labels",
    "segmentation",
}


def write_dua_safe_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV to {out_path}")
    fieldnames = list(rows[0].keys())
    bad = FORBIDDEN_DUA_COLUMNS.intersection(set(fieldnames))
    if bad:
        raise RuntimeError(f"DUA VIOLATION: forbidden ground-truth columns in CSV: {sorted(bad)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, out_path)


def fit_temperature_on_val(logits_val: np.ndarray, y_true_val: np.ndarray) -> float:
    """Fit single scalar temperature T > 0 on val_manifest.jsonl via NLL grid+Brent refinement."""
    from scipy.optimize import minimize_scalar

    z = np.asarray(logits_val, dtype=np.float64)
    y = np.asarray(y_true_val, dtype=np.float64)

    def nll(t: float) -> float:
        scaled = np.clip(z / t, -40.0, 40.0)
        # stable binary cross-entropy with logits: max(x, 0) - x*y + log(1 + exp(-|x|))
        loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
        return float(np.mean(loss))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def _compute_spatial_mean_p3(
    model: Any,
    train_dataset: Any,
    device: Any,
    batch_size: int = 16,
) -> np.ndarray:
    """Compute spatial mean P3 tensor [1, H3, W3, C] (or [1, C, H3, W3]) strictly on train split."""
    import torch

    acc = None
    n_seen = 0
    with torch.inference_mode():
        for start in range(0, len(train_dataset), batch_size):
            end = min(start + batch_size, len(train_dataset))
            imgs = torch.stack([train_dataset[i]["image"] for i in range(start, end)]).to(device)
            _, _, p3 = model(imgs)
            batch_sum = p3.detach().double().sum(dim=0, keepdim=True)
            acc = batch_sum if acc is None else (acc + batch_sum)
            n_seen += imgs.shape[0]
    if acc is None or n_seen == 0:
        raise RuntimeError("Cannot compute train_mean_p3_feature from empty training dataset.")
    return (acc / float(n_seen)).float().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Confirmatory evaluator for SwinJDX")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/class_taxonomy.yaml"))
    parser.add_argument("--run-id", type=str, required=True, help="e.g. m2_s42, m3_s42, m3b_cardio_s42, m3_cnn_s42")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--backbone", type=str, default=None, help="Override backbone (for M3c convnext_tiny)")
    parser.add_argument("--img-size", type=int, default=None, help="Override input image size (e.g. 640)")
    parser.add_argument("--train-manifest", type=Path, default=Path("data/processed/train_manifest.jsonl"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/processed/test_manifest.jsonl"))
    parser.add_argument("--val-manifest", type=Path, default=Path("data/processed/val_manifest.jsonl"))
    parser.add_argument("--local-img-dir", type=Path, default=None)
    parser.add_argument("--ig-internal-bs", type=int, default=16)
    parser.add_argument("--mean-p3-samples", type=int, default=256)
    parser.add_argument("--run-aopc", action="store_true", help="Compute 10-step deletion AOPC on positive box instances")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    import torch
    from swinjdx.data.dataset import CXRDataset
    from swinjdx.eval.aopc import evaluate_instance_deletion_aopc
    from swinjdx.eval.attribution import (
        compute_branch_attribution_decomposition,
        compute_grad_cam_p3,
    )
    from swinjdx.eval.localization import evaluate_instance_localization
    from swinjdx.models.swin_jdx import SwinJDXLite
    from swinjdx.utils.config import load_class_taxonomy, load_config

    cfg = load_config(str(args.config))
    cfg["backbone"]["pretrained"] = False
    tax = load_class_taxonomy(str(args.taxonomy))
    class_list = list(tax["local_classes"])
    if args.backbone:
        cfg["backbone"]["name"] = args.backbone
    if args.img_size is not None:
        cfg["backbone"]["img_size"] = int(args.img_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = int(cfg["backbone"]["img_size"])
    local_img_dir = str(args.local_img_dir) if args.local_img_dir else cfg["data"].get(
        "local_ssd_cache_dir_local", "data/local_images"
    )
    normalize_imagenet = bool(cfg.get("data", {}).get("normalize_imagenet", True))

    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    seed = int(state.get("seed", 42))
    model = SwinJDXLite(cfg, n_classes=len(class_list)).to(device).eval()
    model.load_state_dict(state["model_state_dict"])

    # 0. Compute spatial train_mean_p3_feature strictly on train_manifest.jsonl
    train_ds = CXRDataset(
        str(args.train_manifest),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=local_img_dir,
        normalize_imagenet=normalize_imagenet,
        max_samples=int(args.mean_p3_samples),
    )
    mean_p3 = _compute_spatial_mean_p3(model, train_ds, device=device)

    # 1. Fit scalar calibration temperature strictly on val_manifest.jsonl
    val_ds = CXRDataset(
        str(args.val_manifest),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=local_img_dir,
        normalize_imagenet=normalize_imagenet,
    )
    val_logits, val_y = [], []
    with torch.inference_mode():
        for i in range(len(val_ds)):
            item = val_ds[i]
            z, _, _ = model(item["image"].unsqueeze(0).to(device))
            val_logits.append(z.float().squeeze(0).cpu().numpy())
            val_y.append(item["multi_hot"].numpy())
    t_val = fit_temperature_on_val(np.asarray(val_logits), np.asarray(val_y))
    print(f"[{args.run_id}] Fitted val calibration temperature T_val = {t_val:.4f}")

    # 2. Evaluate locked test_manifest.jsonl
    test_ds = CXRDataset(
        str(args.test_manifest),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=local_img_dir,
        normalize_imagenet=normalize_imagenet,
    )
    cls_rows: list[dict[str, Any]] = []
    loc_rows: list[dict[str, Any]] = []

    def _predict_logits_np(x_batch_np: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            xt = torch.from_numpy(x_batch_np).to(device=device, dtype=torch.float32)
            zb, _, _ = model(xt)
            return zb.float().cpu().numpy()

    for i in range(len(test_ds)):
        item = test_ds[i]
        image_id = str(item["image_id"])
        x = item["image"].unsqueeze(0).to(device)
        with torch.inference_mode():
            z, _, p3 = model(x)
        z_np = z.float().squeeze(0).cpu().numpy()
        p_raw = 1.0 / (1.0 + np.exp(-np.clip(z_np, -40.0, 40.0)))
        p_cal = 1.0 / (1.0 + np.exp(-np.clip(z_np / t_val, -40.0, 40.0)))

        row: dict[str, Any] = {"image_id": image_id, "run_id": args.run_id, "seed": seed, "t_val": round(t_val, 5)}
        for c in range(len(class_list)):
            row[f"prob_c{c:02d}"] = float(p_raw[c])
            row[f"prob_cal_c{c:02d}"] = float(p_cal[c])
        cls_rows.append(row)

        has_box = item["has_box"].numpy()
        box_mask = item["box_mask"].numpy()
        p3_clean = p3.detach().clone()
        img_2d = item["image"].squeeze(0).numpy()

        for c in np.where(has_box > 0.5)[0]:
            c_int = int(c)
            dec = compute_branch_attribution_decomposition(
                model,
                p3_clean,
                class_idx=c_int,
                steps=24,
                internal_batch_size=args.ig_internal_bs,
                target_size=img_size,
                baseline_mode="train_mean_p3_feature",
                mean_p3_baseline=mean_p3,
            )
            gc_map = compute_grad_cam_p3(model, p3_clean, class_idx=c_int, target_size=img_size)

            m_coupled = evaluate_instance_localization(dec["coupled_ig"]["heatmap"], box_mask[c_int])
            m_p5 = evaluate_instance_localization(dec["p5_only_ig"]["heatmap"], box_mask[c_int])
            m_p3 = evaluate_instance_localization(dec["p3_only_ig"]["heatmap"], box_mask[c_int])
            m_mc = evaluate_instance_localization(dec["intrinsic_mc"], box_mask[c_int])
            m_gc = evaluate_instance_localization(gc_map, box_mask[c_int])

            lrow: dict[str, Any] = {
                "image_id": image_id,
                "run_id": args.run_id,
                "seed": seed,
                "class_idx": c_int,
                "class_name": class_list[c_int],
                "relative_box_area": float(m_coupled["relative_box_area"]),
                "ig_comp_delta": float(dec["coupled_ig"]["completeness_delta"]),
                "p5_ig_comp_delta": float(dec["p5_only_ig"]["completeness_delta"]),
                "p3_ig_comp_delta": float(dec["p3_only_ig"]["completeness_delta"]),
                "z_hat": float(dec["z_hat"]),
                "z_p5": float(dec["z_p5"]),
                "z_p3": float(dec["z_p3"]),
                "p5_logit_share": float(dec.get("p5_logit_magnitude_share", float("nan"))),
                "coupled_miou_area": float(m_coupled["miou_area_matched"]),
                "coupled_pixel_auprc": float(m_coupled["pixel_auprc"]),
                "coupled_norm_pixel_auprc": float(m_coupled["normalized_pixel_auprc"]),
                "coupled_pointing_hr": float(m_coupled["pointing_hit_rate"]),
                "coupled_energy_in_box": float(m_coupled["energy_in_box"]),
                "coupled_miou_top20": float(m_coupled["miou_top20"]),
                "p5_miou_area": float(m_p5["miou_area_matched"]),
                "p5_norm_pixel_auprc": float(m_p5["normalized_pixel_auprc"]),
                "p5_pointing_hr": float(m_p5["pointing_hit_rate"]),
                "p3_miou_area": float(m_p3["miou_area_matched"]),
                "mc_miou_area": float(m_mc["miou_area_matched"]),
                "gradcam_miou_area": float(m_gc["miou_area_matched"]),
            }
            if args.run_aopc:
                paired_seed = zlib.crc32(f"{image_id}:{c_int}".encode("utf-8")) & 0xFFFFFFFF
                aopc_res = evaluate_instance_deletion_aopc(
                    image_2d=img_2d,
                    heatmap_2d=dec["coupled_ig"]["heatmap"],
                    predict_logits_fn=_predict_logits_np,
                    class_idx=c_int,
                    temperature_val=t_val,
                    blur_sigma_px=9.0 * (float(img_size) / 448.0),
                    seed=paired_seed,
                )
                lrow["delta_raopc_excess"] = float(aopc_res["delta_raopc_excess"])
                lrow["delta_aopc_cal_excess"] = float(aopc_res["delta_aopc_cal_excess"])
                lrow["delta_aopc_logit_excess"] = float(aopc_res["delta_aopc_logit_excess"])
            loc_rows.append(lrow)

    split_tag = args.test_manifest.stem
    cls_out = args.out_dir / f"per_image_cls_scores_{args.run_id}_{split_tag}.csv"
    write_dua_safe_csv(cls_rows, cls_out)
    print(f"Wrote DUA-safe classification scores: {cls_out} ({len(cls_rows)} rows)")
    if loc_rows:
        loc_out = args.out_dir / f"per_image_loc_scores_{args.run_id}_{split_tag}.csv"
        write_dua_safe_csv(loc_rows, loc_out)
        print(f"Wrote DUA-safe localization scores: {loc_out} ({len(loc_rows)} rows)")


if __name__ == "__main__":
    main()
