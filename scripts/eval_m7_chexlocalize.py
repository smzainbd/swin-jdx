#!/usr/bin/env python3
"""
scripts/eval_m7_chexlocalize.py — External Zero-Shot Evaluation on CheXlocalize Test.

Evaluates any frozen checkpoint (`M2`, `M3`, `M3b`, `M3c`) zero-shot on official Stanford AIMI
CheXlocalize test (`gt_segmentations_test.json`, frontal only) in BOTH:
  - Pixel-level segmentation mask mode (primary H4), AND
  - Harmonized tight bounding-box mode (`--box-to-box`, for Box-to-Box DiD).

Emits DUA-safe CSV (`results/per_image_m7_scores_<run_id>_<mode>.csv`) containing ONLY
`image_id`, `run_id`, `seed`, `class_idx`, `class_name`, `mode`, and scalar localization metrics
(NEVER raw ground-truth labels, boxes, or segmentation masks).
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Any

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


def resolve_chexlocalize_json(path: Path) -> Path:
    """Resolve gt_segmentations_test.json across flat or nested Drive chexlocalize_dataset/ layouts."""
    if path.is_file():
        return path
    for search_root in [path.parent, Path("data/raw/chexlocalize")]:
        if search_root.is_dir():
            for hit in sorted(search_root.rglob(path.name)):
                if hit.is_file():
                    return hit
    return path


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
    parser = argparse.ArgumentParser(description="External Zero-Shot Evaluator on CheXlocalize Test")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/class_taxonomy.yaml"))
    parser.add_argument("--run-id", type=str, required=True, help="e.g. m2_s42, m3_s42, m3_cnn_s42")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--backbone", type=str, default=None, help="Override backbone (for M3c convnext_tiny)")
    parser.add_argument("--img-size", type=int, default=None, help="Override input image size (e.g. 640)")
    parser.add_argument("--train-manifest", type=Path, default=Path("data/processed/train_manifest.jsonl"))
    parser.add_argument("--local-img-dir", type=Path, default=None)
    parser.add_argument(
        "--chex-test-json",
        type=Path,
        default=Path("data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXlocalize/gt_segmentations_test.json"),
    )
    parser.add_argument("--chex-img-root", type=Path, default=Path("data/raw/chexpert"))
    parser.add_argument("--box-to-box", action="store_true", help="Convert GT masks to tight bounding boxes for Box-to-Box DiD")
    parser.add_argument("--include-candidates", action="store_true", help="Also evaluate exploratory candidate-mapped classes")
    parser.add_argument("--ig-internal-bs", type=int, default=16)
    parser.add_argument("--mean-p3-samples", type=int, default=256)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    import torch

    from swinjdx.data.chexlocalize import CheXlocalizeDataset
    from swinjdx.data.dataset import CXRDataset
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

    img_size = int(cfg["backbone"]["img_size"])
    local_img_dir = str(args.local_img_dir) if args.local_img_dir else cfg["data"].get(
        "local_ssd_cache_dir_local", "data/local_images"
    )
    normalize_imagenet = bool(cfg.get("data", {}).get("normalize_imagenet", True))
    chex_json = resolve_chexlocalize_json(args.chex_test_json)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    seed = int(state.get("seed", 42))
    model = SwinJDXLite(cfg, n_classes=len(class_list)).to(device).eval()
    model.load_state_dict(state["model_state_dict"])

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

    chex_ds = CheXlocalizeDataset(
        gt_seg_json_path=chex_json,
        image_roots=[
            args.chex_img_root,
            args.chex_img_root / "test",
            args.chex_img_root / "valid",
            Path("data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXpert"),
        ],
        taxonomy=tax,
        image_size=img_size,
        frontal_only=True,
        include_candidates=bool(args.include_candidates),
        box_to_box=bool(args.box_to_box),
        normalize_imagenet=normalize_imagenet,
    )

    mode_tag = "box2box" if args.box_to_box else "pixel_mask"
    rows: list[dict[str, Any]] = []

    for idx in range(len(chex_ds)):
        item = chex_ds[idx]
        has_mask = item["has_mask"].numpy()
        pos_classes = np.where(has_mask > 0.5)[0]
        if len(pos_classes) == 0:
            continue

        x = item["image"].unsqueeze(0).to(device)
        with torch.inference_mode():
            _, _, p3 = model(x)
        p3_clean = p3.detach().clone()
        gt_mask = item["gt_mask"].numpy()
        image_id = str(item["image_id"])

        for c in pos_classes:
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

            m_coupled = evaluate_instance_localization(dec["coupled_ig"]["heatmap"], gt_mask[c_int])
            m_p5 = evaluate_instance_localization(dec["p5_only_ig"]["heatmap"], gt_mask[c_int])
            m_p3 = evaluate_instance_localization(dec["p3_only_ig"]["heatmap"], gt_mask[c_int])
            m_mc = evaluate_instance_localization(dec["intrinsic_mc"], gt_mask[c_int])
            m_gc = evaluate_instance_localization(gc_map, gt_mask[c_int])

            rows.append({
                "image_id": image_id,
                "run_id": args.run_id,
                "seed": seed,
                "mode": mode_tag,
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
                "p3_miou_area": float(m_p3["miou_area_matched"]),
                "mc_miou_area": float(m_mc["miou_area_matched"]),
                "gradcam_miou_area": float(m_gc["miou_area_matched"]),
            })

    out_csv = args.out_dir / f"per_image_m7_scores_{args.run_id}_{mode_tag}.csv"
    write_dua_safe_csv(rows, out_csv)
    print(f"Wrote DUA-safe M7 external localization scores: {out_csv} ({len(rows)} instances)")


if __name__ == "__main__":
    main()
