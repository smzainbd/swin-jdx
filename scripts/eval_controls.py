#!/usr/bin/env python3
"""Control evaluations for spatial priors, CheXlocalize human/external baselines, and GT-box occlusion."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from swinjdx.data.chexlocalize import (
    CheXlocalizeDataset,
    build_vindr_to_chexlocalize_index_map,
    decode_coco_rle,
    letterbox_mask_2d,
    mask_to_tight_box_mask,
)
from swinjdx.data.dataset import CXRDataset, build_union_mask_and_area
from swinjdx.eval.localization import (
    energy_in_box,
    miou_area_matched,
    normalized_pixel_auprc,
    pixel_auprc,
    pointing_hit_rate,
)
from swinjdx.utils.config import load_class_taxonomy, load_config


def resolve_json(path: Path, filename: str) -> Path:
    if path.is_file():
        return path
    for root in (path.parent, Path("data/raw/chexlocalize")):
        if root.is_dir():
            for hit in sorted(root.rglob(filename)):
                if hit.is_file():
                    return hit
    raise FileNotFoundError(f"Could not find {filename} near {path}")


def write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_train_priors(
    train_manifest: Path,
    class_list: list[str],
    image_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return class-conditional mean box masks (C, H, W) and per-class counts (C,)."""
    n_classes = len(class_list)
    sums = np.zeros((n_classes, image_size, image_size), dtype=np.float64)
    counts = np.zeros((n_classes,), dtype=np.int64)

    with train_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            boxes = rec.get("boxes") or []
            if not boxes:
                continue
            mask, has_box, _ = build_union_mask_and_area(boxes, class_list, image_size=image_size)
            pos = np.where(has_box > 0.5)[0]
            for c in pos:
                sums[c] += mask[c]
                counts[c] += 1

    priors = np.zeros_like(sums, dtype=np.float32)
    for c in range(n_classes):
        if counts[c] > 0:
            priors[c] = (sums[c] / float(counts[c])).astype(np.float32)
    return priors, counts


def score_heatmap(heatmap: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    return {
        "miou_area": float(miou_area_matched(heatmap, gt_mask)),
        "pixel_auprc": float(pixel_auprc(heatmap, gt_mask)),
        "norm_pixel_auprc": float(normalized_pixel_auprc(heatmap, gt_mask)),
        "pointing_hr": float(pointing_hit_rate(heatmap, gt_mask)),
        "energy_in_box": float(energy_in_box(heatmap, gt_mask)),
    }


def run_spatial_priors(
    train_manifest: Path,
    test_manifest: Path,
    chex_test_json: Path,
    chex_img_root: Path,
    taxonomy: dict[str, Any],
    image_size: int,
    out_dir: Path,
) -> dict[str, Any]:
    class_list = list(taxonomy["local_classes"])
    priors, train_counts = build_train_priors(train_manifest, class_list, image_size)

    # Leave-one-class-out aggregate priors for held-out anatomy checks.
    loco_priors = {}
    for held_name in ("Cardiomegaly", "Pleural effusion"):
        if held_name in class_list:
            h_idx = class_list.index(held_name)
            others = [c for c in range(len(class_list)) if c != h_idx and train_counts[c] > 0]
            weighted = sum(priors[c] * train_counts[c] for c in others) / max(1, sum(train_counts[c] for c in others))
            loco_priors[h_idx] = weighted.astype(np.float32)

    rows: list[dict[str, Any]] = []
    with test_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            boxes = rec.get("boxes") or []
            if not boxes:
                continue
            mask, has_box, _ = build_union_mask_and_area(boxes, class_list, image_size=image_size)
            for c in np.where(has_box > 0.5)[0]:
                c = int(c)
                m_class = score_heatmap(priors[c], mask[c])
                rows.append({
                    "dataset": "vindr_test",
                    "prior_type": "class_mean",
                    "image_id": rec["image_id"],
                    "class_idx": c,
                    "class_name": class_list[c],
                    **m_class,
                })
                if c in loco_priors:
                    m_loco = score_heatmap(loco_priors[c], mask[c])
                    rows.append({
                        "dataset": "vindr_test",
                        "prior_type": "loco_13class_mean",
                        "image_id": rec["image_id"],
                        "class_idx": c,
                        "class_name": class_list[c],
                        **m_loco,
                    })

    # Evaluate the same VinDr train priors zero-shot on CheXlocalize test.
    image_roots = [
        chex_img_root,
        chex_img_root / "test",
        chex_img_root / "valid",
        Path("data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXpert"),
    ]
    for mode, box_to_box in (("chexlocalize_pixel", False), ("chexlocalize_box2box", True)):
        ds = CheXlocalizeDataset(
            gt_seg_json_path=chex_test_json,
            image_roots=image_roots,
            taxonomy=taxonomy,
            image_size=image_size,
            frontal_only=True,
            box_to_box=box_to_box,
            normalize_imagenet=False,
        )
        for idx in range(len(ds)):
            item = ds[idx]
            gt_masks = np.asarray(item["gt_mask"])
            has_mask = np.asarray(item["has_mask"])
            for c in np.where(has_mask > 0.5)[0]:
                c = int(c)
                m = score_heatmap(priors[c], gt_masks[c])
                rows.append({
                    "dataset": mode,
                    "prior_type": "class_mean",
                    "image_id": item["image_id"],
                    "class_idx": c,
                    "class_name": class_list[c],
                    **m,
                })

    write_csv(rows, out_dir / "control_spatial_priors.csv")

    summary: dict[str, Any] = {}
    for key in (
        ("vindr_test", "class_mean", None),
        ("vindr_test", "class_mean", "Cardiomegaly"),
        ("vindr_test", "loco_13class_mean", "Cardiomegaly"),
        ("vindr_test", "class_mean", "Pleural effusion"),
        ("vindr_test", "loco_13class_mean", "Pleural effusion"),
        ("chexlocalize_pixel", "class_mean", None),
        ("chexlocalize_box2box", "class_mean", None),
    ):
        ds_name, p_type, cls_filter = key
        sub = [
            r for r in rows
            if r["dataset"] == ds_name
            and r["prior_type"] == p_type
            and (cls_filter is None or r["class_name"] == cls_filter)
        ]
        if not sub:
            continue
        label = f"{ds_name}__{p_type}" + (f"__{cls_filter}" if cls_filter else "")
        summary[label] = {
            "n_instances": len(sub),
            "mean_miou_area": round(float(np.nanmean([r["miou_area"] for r in sub])), 5),
            "mean_pixel_auprc": round(float(np.nanmean([r["pixel_auprc"] for r in sub])), 5),
            "mean_pointing_hr": round(float(np.nanmean([r["pointing_hr"] for r in sub])), 5),
            "mean_energy_in_box": round(float(np.nanmean([r["energy_in_box"] for r in sub])), 5),
        }
    return summary


def run_human_benchmark(
    gt_json: Path,
    hb_json: Path,
    taxonomy: dict[str, Any],
    image_size: int,
    out_dir: Path,
) -> dict[str, Any]:
    with gt_json.open("r", encoding="utf-8") as f:
        raw_gt = json.load(f)
    with hb_json.open("r", encoding="utf-8") as f:
        raw_hb = json.load(f)

    vindr_to_chex = build_vindr_to_chexlocalize_index_map(taxonomy, include_candidates=False)
    rows: list[dict[str, Any]] = []

    for cxr_id, gt_dict in sorted(raw_gt.items()):
        if "lateral" in cxr_id.lower():
            continue
        hb_dict = raw_hb.get(cxr_id, {})
        for c_idx, (v_name, aliases) in vindr_to_chex.items():
            gt_rle = next((gt_dict[a] for a in aliases if a in gt_dict and gt_dict[a]), None)
            if gt_rle is None:
                continue
            gt_raw = decode_coco_rle(gt_rle)
            if int(gt_raw.sum()) == 0:
                continue
            orig_h, orig_w = gt_raw.shape
            gt_lb = letterbox_mask_2d(gt_raw, orig_w=orig_w, orig_h=orig_h, target_size=image_size) > 0.5

            hb_rle = next((hb_dict[a] for a in aliases if a in hb_dict and hb_dict[a]), None)
            if hb_rle is not None:
                hb_raw = decode_coco_rle(hb_rle)
                hb_lb = letterbox_mask_2d(hb_raw, orig_w=orig_w, orig_h=orig_h, target_size=image_size) > 0.5
            else:
                hb_lb = np.zeros_like(gt_lb, dtype=bool)

            inter = float(np.sum(gt_lb & hb_lb))
            union = float(np.sum(gt_lb | hb_lb))
            iou = inter / union if union > 0 else float("nan")

            # Pointing hit: interior peak (distance transform) inside the radiologist's mask,
            # plus arithmetic centroid for legacy comparison (fails on disconnected bilateral masks).
            ys, xs = np.where(hb_lb)
            if len(ys) > 0:
                from scipy.ndimage import distance_transform_edt

                dist_map = distance_transform_edt(hb_lb)
                py, px = np.unravel_index(int(np.argmax(dist_map)), dist_map.shape)
                hit = 1.0 if gt_lb[py, px] else 0.0
                cy, cx = int(round(float(np.mean(ys)))), int(round(float(np.mean(xs))))
                hit_centroid = 1.0 if gt_lb[cy, cx] else 0.0
            else:
                hit = 0.0
                hit_centroid = 0.0

            gt_box = mask_to_tight_box_mask(gt_lb) > 0.5
            hb_box = mask_to_tight_box_mask(hb_lb) > 0.5
            b_union = float(np.sum(gt_box | hb_box))
            box_iou = float(np.sum(gt_box & hb_box)) / b_union if b_union > 0 else float("nan")

            rows.append({
                "image_id": cxr_id,
                "class_idx": c_idx,
                "class_name": v_name,
                "hb_present": int(hb_lb.sum() > 0),
                "pixel_iou": round(iou, 6),
                "box2box_iou": round(box_iou, 6),
                "pointing_hr": hit,
                "pointing_hr_centroid": hit_centroid,
                "any_gt_overlap": float((gt_lb & hb_lb).any()),
            })

    write_csv(rows, out_dir / "control_human_benchmark.csv")

    per_class: dict[str, Any] = {}
    for c_name in sorted({r["class_name"] for r in rows}):
        sub = [r for r in rows if r["class_name"] == c_name]
        per_class[c_name] = {
            "n_instances": len(sub),
            "hb_present_rate": round(float(np.mean([r["hb_present"] for r in sub])), 4),
            "mean_pixel_iou": round(float(np.nanmean([r["pixel_iou"] for r in sub])), 5),
            "mean_box2box_iou": round(float(np.nanmean([r["box2box_iou"] for r in sub])), 5),
            "mean_pointing_hr": round(float(np.mean([r["pointing_hr"] for r in sub])), 5),
            "mean_pointing_hr_centroid": round(float(np.mean([r["pointing_hr_centroid"] for r in sub])), 5),
            "any_gt_overlap_rate": round(float(np.mean([r["any_gt_overlap"] for r in sub])), 5),
        }

    return {
        "n_instances": len(rows),
        "overall_mean_pixel_iou": round(float(np.nanmean([r["pixel_iou"] for r in rows])), 5),
        "overall_mean_box2box_iou": round(float(np.nanmean([r["box2box_iou"] for r in rows])), 5),
        "overall_mean_pointing_hr": round(float(np.mean([r["pointing_hr"] for r in rows])), 5),
        "overall_mean_pointing_hr_centroid": round(float(np.mean([r["pointing_hr_centroid"] for r in rows])), 5),
        "overall_any_gt_overlap": round(float(np.mean([r["any_gt_overlap"] for r in rows])), 5),
        "per_class": per_class,
    }


def run_xrv_baseline(
    chex_test_json: Path,
    chex_img_root: Path,
    taxonomy: dict[str, Any],
    image_size: int,
    out_dir: Path,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    try:
        import torchxrayvision as xrv
    except ImportError:
        return {"skipped": True, "reason": "torchxrayvision not installed (run: pip install torchxrayvision)"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = xrv.models.DenseNet(weights="densenet121-res224-all").to(device).eval()

    xrv_name_map = {
        "Atelectasis": "Atelectasis",
        "Cardiomegaly": "Cardiomegaly",
        "Consolidation": "Consolidation",
        "Lung Opacity": "Lung Opacity",
        "Pleural effusion": "Effusion",
        "Pneumothorax": "Pneumothorax",
    }
    class_list = list(taxonomy["local_classes"])
    xrv_idx_by_vindr: dict[int, int] = {}
    for c_idx, v_name in enumerate(class_list):
        target = xrv_name_map.get(v_name)
        if target and target in model.pathologies:
            xrv_idx_by_vindr[c_idx] = model.pathologies.index(target)

    image_roots = [
        chex_img_root,
        chex_img_root / "test",
        chex_img_root / "valid",
        Path("data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXpert"),
    ]
    rows: list[dict[str, Any]] = []
    for mode, box_to_box in (("pixel_mask", False), ("box2box", True)):
        ds = CheXlocalizeDataset(
            gt_seg_json_path=chex_test_json,
            image_roots=image_roots,
            taxonomy=taxonomy,
            image_size=image_size,
            frontal_only=True,
            box_to_box=box_to_box,
            normalize_imagenet=False,
        )
        for idx in range(len(ds)):
            item = ds[idx]
            gt_masks = np.asarray(item["gt_mask"])
            has_mask = np.asarray(item["has_mask"])
            pos = [int(c) for c in np.where(has_mask > 0.5)[0] if int(c) in xrv_idx_by_vindr]
            if not pos:
                continue

            # TorchXRayVision expects [-1024, 1024] scaled 224x224 single-channel inputs.
            img_01 = torch.as_tensor(item["image"], dtype=torch.float32).unsqueeze(0).to(device)
            img_224 = F.interpolate(img_01, size=(224, 224), mode="bilinear", align_corners=False)
            x_xrv = ((img_224 * 2.0 - 1.0) * 1024.0).detach().requires_grad_(True)

            model.zero_grad(set_to_none=True)
            feat = model.features(x_xrv)
            feat_relu = F.relu(feat, inplace=False)
            pooled = F.adaptive_avg_pool2d(feat_relu, (1, 1)).view(feat_relu.size(0), -1)
            logits = model.classifier(pooled)

            for idx_c, c in enumerate(pos):
                score = logits[0, xrv_idx_by_vindr[c]]
                grad = torch.autograd.grad(
                    score,
                    feat_relu,
                    retain_graph=(idx_c < len(pos) - 1),
                )[0]
                weights = grad.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((weights * feat_relu).sum(dim=1, keepdim=True))
                cam_up = F.interpolate(cam, size=(image_size, image_size), mode="bilinear", align_corners=False)
                cam_np = cam_up[0, 0].detach().cpu().numpy()

                m = score_heatmap(cam_np, gt_masks[c])
                rows.append({
                    "model": "xrv_densenet121_gradcam",
                    "mode": mode,
                    "image_id": item["image_id"],
                    "class_idx": c,
                    "class_name": class_list[c],
                    **m,
                })

    write_csv(rows, out_dir / "control_xrv_chexlocalize.csv")
    summary: dict[str, Any] = {}
    for mode in ("pixel_mask", "box2box"):
        sub = [r for r in rows if r["mode"] == mode]
        if sub:
            summary[mode] = {
                "n_instances": len(sub),
                "mean_miou_area": round(float(np.nanmean([r["miou_area"] for r in sub])), 5),
                "mean_pixel_auprc": round(float(np.nanmean([r["pixel_auprc"] for r in sub])), 5),
                "mean_pointing_hr": round(float(np.nanmean([r["pointing_hr"] for r in sub])), 5),
                "mean_energy_in_box": round(float(np.nanmean([r["energy_in_box"] for r in sub])), 5),
            }
    return summary


def sample_outside_mask(gt_mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Select an equal-area contiguous square (or random fallback) strictly outside gt_mask."""
    h, w = gt_mask.shape
    gt_bool = gt_mask > 0.5
    k = int(gt_bool.sum())
    outside = ~gt_bool
    out_coords = np.argwhere(outside)
    if k == 0 or len(out_coords) == 0:
        return np.zeros_like(gt_bool, dtype=bool)

    k_eff = min(k, len(out_coords))
    side = max(1, int(round(np.sqrt(k_eff))))

    # Try placing a contiguous square outside the box first so perturbation shape is comparable.
    for _ in range(40):
        y0 = int(rng.integers(0, max(1, h - side + 1)))
        x0 = int(rng.integers(0, max(1, w - side + 1)))
        if not gt_bool[y0 : y0 + side, x0 : x0 + side].any():
            m = np.zeros_like(gt_bool, dtype=bool)
            m[y0 : y0 + side, x0 : x0 + side] = True
            return m

    # Fallback: equal-area pixel sample outside the GT box.
    chosen = rng.choice(len(out_coords), size=k_eff, replace=False)
    m = np.zeros_like(gt_bool, dtype=bool)
    pts = out_coords[chosen]
    m[pts[:, 0], pts[:, 1]] = True
    return m


def run_gt_box_occlusion(
    cfg: dict[str, Any],
    taxonomy: dict[str, Any],
    test_manifest: Path,
    local_img_dir: Path,
    ckpt_dir: Path,
    run_ids: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    import torch
    from swinjdx.models.swin_jdx import SwinJDXLite

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_list = list(taxonomy["local_classes"])
    img_size = int(cfg["backbone"]["img_size"])
    norm_img = bool(cfg["data"].get("normalize_imagenet", True))

    ds = CXRDataset(
        str(test_manifest),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=str(local_img_dir),
        normalize_imagenet=norm_img,
    )

    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    for run_id in run_ids:
        ckpt_path = ckpt_dir / run_id / "best.pt"
        if not ckpt_path.is_file():
            continue

        run_cfg = json.loads(json.dumps(cfg))
        run_cfg["backbone"]["pretrained"] = False
        if "_cnn" in run_id:
            run_cfg["backbone"]["name"] = cfg.get("cnn_control", {}).get(
                "backbone_name", "convnext_tiny.fb_in22k_ft_in1k"
            )

        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = SwinJDXLite(run_cfg, n_classes=len(class_list)).to(device).eval()
        model.load_state_dict(state["model_state_dict"])

        run_rows: list[dict[str, Any]] = []
        rng = np.random.default_rng(42)

        with torch.no_grad():
            for idx in range(len(ds)):
                item = ds[idx]
                has_box = item["has_box"].numpy() if hasattr(item["has_box"], "numpy") else np.asarray(item["has_box"])
                pos = np.where(has_box > 0.5)[0]
                if len(pos) == 0:
                    continue

                x = item["image"].unsqueeze(0).to(device)
                fill_val = float(x.mean().item())
                z0_all, _, _ = model(x)
                p0_all = torch.sigmoid(z0_all)

                masks_raw = item["box_mask"] if "box_mask" in item else item["gt_mask"]
                masks = masks_raw.numpy() if hasattr(masks_raw, "numpy") else np.asarray(masks_raw)
                for c in pos:
                    c = int(c)
                    gt_m = masks[c] > 0.5
                    out_m = sample_outside_mask(masks[c], rng)

                    x_in = x.clone()
                    x_in[0, 0, torch.from_numpy(gt_m).to(device)] = fill_val
                    x_out = x.clone()
                    x_out[0, 0, torch.from_numpy(out_m).to(device)] = fill_val

                    z_in, _, _ = model(x_in)
                    z_out, _, _ = model(x_out)

                    p0 = float(p0_all[0, c].item())
                    p_in = float(torch.sigmoid(z_in[0, c]).item())
                    p_out = float(torch.sigmoid(z_out[0, c]).item())
                    z0 = float(z0_all[0, c].item())
                    zi = float(z_in[0, c].item())
                    zo = float(z_out[0, c].item())

                    row = {
                        "run_id": run_id,
                        "image_id": item["image_id"],
                        "class_idx": c,
                        "class_name": class_list[c],
                        "box_area_frac": round(float(gt_m.mean()), 5),
                        "prob_drop_in": round(p0 - p_in, 6),
                        "prob_drop_out": round(p0 - p_out, 6),
                        "prob_specificity": round((p0 - p_in) - (p0 - p_out), 6),
                        "logit_drop_in": round(z0 - zi, 6),
                        "logit_drop_out": round(z0 - zo, 6),
                        "logit_specificity": round((z0 - zi) - (z0 - zo), 6),
                    }
                    rows.append(row)
                    run_rows.append(row)

        summary[run_id] = {
            "n_instances": len(run_rows),
            "mean_prob_drop_in": round(float(np.mean([r["prob_drop_in"] for r in run_rows])), 5),
            "mean_prob_drop_out": round(float(np.mean([r["prob_drop_out"] for r in run_rows])), 5),
            "mean_prob_specificity": round(float(np.mean([r["prob_specificity"] for r in run_rows])), 5),
            "mean_logit_drop_in": round(float(np.mean([r["logit_drop_in"] for r in run_rows])), 5),
            "mean_logit_drop_out": round(float(np.mean([r["logit_drop_out"] for r in run_rows])), 5),
            "mean_logit_specificity": round(float(np.mean([r["logit_specificity"] for r in run_rows])), 5),
        }

    occ_csv = out_dir / "control_gt_box_occlusion.csv"
    if occ_csv.is_file():
        replace_set = set(run_ids)
        with occ_csv.open("r", newline="", encoding="utf-8") as f:
            kept = [r for r in csv.DictReader(f) if r.get("run_id") not in replace_set]
        rows = kept + rows
    write_csv(rows, occ_csv)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run spatial-prior, human/XRV baseline, and GT-box occlusion controls.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/class_taxonomy.yaml"))
    parser.add_argument("--train-manifest", type=Path, default=Path("data/processed/train_manifest.jsonl"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/processed/test_manifest.jsonl"))
    parser.add_argument("--local-img-dir", type=Path, default=Path("data/local_images"))
    parser.add_argument("--img-size", type=int, default=None, help="Optional input image size override (e.g. 640)")
    parser.add_argument("--chex-test-json", type=Path, default=Path("data/raw/chexlocalize/gt_segmentations_test.json"))
    parser.add_argument("--chex-hb-json", type=Path, default=Path("data/raw/chexlocalize/hb_segmentations_test.json"))
    parser.add_argument("--chex-img-root", type=Path, default=Path("data/raw/chexpert"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument(
        "--occlusion-runs",
        nargs="+",
        default=["m2_s42", "m2_s1337", "m3_s42", "m3_s1337", "m2_cnn_s42", "m3_cnn_s42"],
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["priors", "human", "xrv", "occlusion"],
        choices=["priors", "human", "xrv", "occlusion"],
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    cfg = load_config(str(args.config))
    if args.img_size is not None:
        cfg["backbone"]["img_size"] = int(args.img_size)
    taxonomy = load_class_taxonomy(str(args.taxonomy))
    image_size = int(cfg["backbone"]["img_size"])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gt_json = resolve_json(args.chex_test_json, "gt_segmentations_test.json")
    summary: dict[str, Any] = {}

    if "priors" in args.tasks:
        print("[1/4] Evaluating spatial priors...", flush=True)
        summary["spatial_priors"] = run_spatial_priors(
            train_manifest=args.train_manifest,
            test_manifest=args.test_manifest,
            chex_test_json=gt_json,
            chex_img_root=args.chex_img_root,
            taxonomy=taxonomy,
            image_size=image_size,
            out_dir=args.out_dir,
        )

    if "human" in args.tasks:
        print("[2/4] Evaluating CheXlocalize human benchmark...", flush=True)
        hb_json = resolve_json(args.chex_hb_json, "hb_segmentations_test.json")
        summary["human_benchmark"] = run_human_benchmark(
            gt_json=gt_json,
            hb_json=hb_json,
            taxonomy=taxonomy,
            image_size=image_size,
            out_dir=args.out_dir,
        )

    if "xrv" in args.tasks:
        print("[3/4] Evaluating TorchXRayVision DenseNet-121 baseline...", flush=True)
        summary["xrv_baseline"] = run_xrv_baseline(
            chex_test_json=gt_json,
            chex_img_root=args.chex_img_root,
            taxonomy=taxonomy,
            image_size=image_size,
            out_dir=args.out_dir,
        )

    if "occlusion" in args.tasks:
        print("[4/4] Evaluating GT-box vs. outside occlusion...", flush=True)
        summary["gt_box_occlusion"] = run_gt_box_occlusion(
            cfg=cfg,
            taxonomy=taxonomy,
            test_manifest=args.test_manifest,
            local_img_dir=args.local_img_dir,
            ckpt_dir=args.ckpt_dir,
            run_ids=list(args.occlusion_runs),
            out_dir=args.out_dir,
        )

    out_json = args.out_dir / "control_summary.json"
    existing = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    if "gt_box_occlusion" in summary and isinstance(existing.get("gt_box_occlusion"), dict):
        merged_occ = dict(existing["gt_box_occlusion"])
        merged_occ.update(summary["gt_box_occlusion"])
        summary["gt_box_occlusion"] = merged_occ
    existing.update(summary)
    out_json.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(json.dumps(existing, indent=2))


if __name__ == "__main__":
    main()
