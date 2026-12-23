#!/usr/bin/env python3
"""
CMPB Must-Run Eval-Only Controls (Zero New Training)
====================================================
Runs all high-return evaluation controls required for the repositioned CMPB manuscript:
  1. Manifest Reconciliation & Continuous Anatomical Predictability
     (box centroid dispersion, spatial occupancy entropy, mean pairwise IoU across all 14 classes)
  2. Cross-Image Attribution Permutation Control
     G_instance = IoU(A_i, Y_i) - E_{j != i}[IoU(A_j, Y_i)]
     + Oracle-Independent Localization Metrics (Pixel AP, energy-in-box, top-k 10%/20%/30%, fixed thresholds 0.50/0.80)
  3. Anatomy-Matched Random Deletion Control (Probability rAOPC + Logit AOPC)
     Compares uniform random (bit-exact paired RNG stream with aopc.py), thoracic/lung-field-restricted
     random, and raw-CAM attribution-guided deletion using identical pixel masks across checkpoints.
  4. Backfill missing Block 4 metrics for `ablation_no_layernorm_s42`
     (`p3_mc_miou_area`, `p3_mc_pointing_hr`) at full 448x448 resolution.

Resumable per stage AND per run_id. Writes `results/cmpb_eval/cmpb_master_metrics.json` + CSV summaries.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts", REPO_ROOT / "scripts" / "v13_upgrade"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_gain_baseline import GainSwinClassifier

from swinjdx.data.dataset import CXRDataset
from swinjdx.eval.aopc import gaussian_blur_baseline
from swinjdx.eval.localization import (
    energy_in_box,
    evaluate_instance_localization,
    miou_area_matched,
    miou_top20,
    pixel_auprc,
)
from swinjdx.models.swin_jdx import SwinJDXLite
from swinjdx.utils.config import load_class_taxonomy, load_config

FIXED_CLASSES = {"Aortic enlargement", "Cardiomegaly"}
POWERED8_CLASSES = {
    "Aortic enlargement",
    "Cardiomegaly",
    "Pulmonary fibrosis",
    "Pleural thickening",
    "Pleural effusion",
    "Lung Opacity",
    "Nodule/Mass",
    "Other lesion",
}
NON_FIXED_P6 = POWERED8_CLASSES - FIXED_CLASSES


def _safe_mean(vals: list[float]) -> float | None:
    arr = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    return float(np.mean(arr)) if arr else None


def _clear_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _box_to_mask(box_norm: list[float], h: int = 56, w: int = 56) -> np.ndarray:
    x1, y1, x2, y2 = box_norm
    mask = np.zeros((h, w), dtype=np.float32)
    ix1, ix2 = max(0, int(np.floor(x1 * w))), min(w, int(np.ceil(x2 * w)))
    iy1, iy2 = max(0, int(np.floor(y1 * h))), min(h, int(np.ceil(y2 * h)))
    if ix2 > ix1 and iy2 > iy1:
        mask[iy1:iy2, ix1:ix2] = 1.0
    return mask


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a > 0.5, b > 0.5).sum())
    union = float(np.logical_or(a > 0.5, b > 0.5).sum())
    return inter / union if union > 0 else float("nan")


def _normalize_01(score_map: np.ndarray) -> np.ndarray:
    """Min-max scales a raw map to [0, 1] strictly for fixed-threshold IoU (t50/t80)."""
    mn = float(score_map.min())
    mx = float(score_map.max())
    if mx - mn > 1e-8:
        return (score_map - mn) / (mx - mn)
    return np.zeros_like(score_map, dtype=np.float32)


def _downsample_binary_mask_preserve(gt_hw: np.ndarray, out_hw: int) -> np.ndarray:
    """Downsamples a binary mask via max-pooling so tiny (<1%) lesions are never erased."""
    if gt_hw.shape == (out_hw, out_hw):
        return (gt_hw > 0.5).astype(np.float32)
    t = torch.from_numpy((gt_hw > 0.5).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    pooled = F.adaptive_max_pool2d(t, output_size=(out_hw, out_hw))[0, 0].numpy()
    return (pooled > 0.5).astype(np.float32)


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _extract_class_boxes(
    rec: dict[str, Any],
    class_list: list[str],
    box_coord_size: float = 448.0,
) -> dict[str, list[list[float]]]:
    """
    Extracts normalized [x1, y1, x2, y2] boxes in [0, 1] per class.
    Matches the actual SwinJDX manifest schema (`x_min`, `y_min`, `x_max`, `y_max`
    in pixel coords at `box_coord_size=448`), while also supporting normalized
    `bbox_norm` / `box` / `coords` and dict-keyed `boxes_by_class`.
    """
    out: dict[str, list[list[float]]] = defaultdict(list)
    denom = max(float(box_coord_size), 1.0)

    def _clamp_norm(vals: list[float]) -> list[float]:
        x1, y1, x2, y2 = [float(v) for v in vals]
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.01:
            x1, y1, x2, y2 = x1 / denom, y1 / denom, x2 / denom, y2 / denom
        x1 = float(np.clip(x1, 0.0, 1.0))
        y1 = float(np.clip(y1, 0.0, 1.0))
        x2 = float(np.clip(x2, 0.0, 1.0))
        y2 = float(np.clip(y2, 0.0, 1.0))
        return [x1, y1, x2, y2]

    if "boxes" in rec and isinstance(rec["boxes"], list):
        for b in rec["boxes"]:
            cname = b.get("class_name")
            if cname is None and "class_idx" in b:
                idx = int(b["class_idx"])
                if 0 <= idx < len(class_list):
                    cname = class_list[idx]
            if not cname:
                continue
            if all(k in b for k in ("x_min", "y_min", "x_max", "y_max")):
                coords = [b["x_min"], b["y_min"], b["x_max"], b["y_max"]]
                norm_box = _clamp_norm(coords)
                if norm_box[2] > norm_box[0] and norm_box[3] > norm_box[1]:
                    out[cname].append(norm_box)
            else:
                coords = b.get("bbox_norm") or b.get("box") or b.get("coords")
                if coords and len(coords) == 4:
                    norm_box = _clamp_norm(list(coords))
                    if norm_box[2] > norm_box[0] and norm_box[3] > norm_box[1]:
                        out[cname].append(norm_box)
    elif "boxes_by_class" in rec and isinstance(rec["boxes_by_class"], dict):
        for cname, blist in rec["boxes_by_class"].items():
            for b in blist:
                if len(b) == 4:
                    norm_box = _clamp_norm(list(b))
                    if norm_box[2] > norm_box[0] and norm_box[3] > norm_box[1]:
                        out[cname].append(norm_box)
    return out


# ---------------------------------------------------------------------------
# Stage 1: Manifest reconciliation & continuous anatomical predictability
# ---------------------------------------------------------------------------
def run_stage1_manifest_and_predictability(
    train_manifest: Path,
    val_manifest: Path,
    test_manifest: Path,
    class_list: list[str],
    out_dir: Path,
    grid_size: int = 56,
    box_coord_size: float = 448.0,
) -> dict[str, Any]:
    train_recs = _load_manifest(train_manifest)
    val_recs = _load_manifest(val_manifest)
    test_recs = _load_manifest(test_manifest)

    split_counts = {
        "train_images": len(train_recs),
        "val_images": len(val_recs),
        "test_images": len(test_recs),
        "total_images": len(train_recs) + len(val_recs) + len(test_recs),
    }

    rng = np.random.default_rng(42)
    occ_maps = {c: np.zeros((grid_size, grid_size), dtype=np.float64) for c in class_list}
    centroids: dict[str, list[tuple[float, float]]] = {c: [] for c in class_list}
    areas: dict[str, list[float]] = {c: [] for c in class_list}
    train_masks_sample: dict[str, list[np.ndarray]] = {c: [] for c in class_list}
    train_img_class_counts = {c: 0 for c in class_list}
    max_reservoir = 200

    for rec in train_recs:
        cboxes = _extract_class_boxes(rec, class_list, box_coord_size=box_coord_size)
        for cname, blist in cboxes.items():
            if cname not in occ_maps:
                continue
            train_img_class_counts[cname] += 1
            n_seen = train_img_class_counts[cname]
            union_m = np.zeros((grid_size, grid_size), dtype=np.float32)
            for bx in blist:
                x1, y1, x2, y2 = bx
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                area = max(0.0, (x2 - x1) * (y2 - y1))
                centroids[cname].append((cx, cy))
                areas[cname].append(area)
                union_m = np.maximum(union_m, _box_to_mask(bx, grid_size, grid_size))
            occ_maps[cname] += union_m
            # Seeded reservoir sampling avoids manifest ordering bias
            if len(train_masks_sample[cname]) < max_reservoir:
                train_masks_sample[cname].append(union_m)
            else:
                j = int(rng.integers(0, n_seen))
                if j < max_reservoir:
                    train_masks_sample[cname][j] = union_m

    test_img_class_counts = {c: 0 for c in class_list}
    test_pos_images = set()
    test_total_instances = 0
    for rec in test_recs:
        cboxes = _extract_class_boxes(rec, class_list, box_coord_size=box_coord_size)
        if cboxes:
            test_pos_images.add(str(rec["image_id"]))
        for cname in cboxes:
            if cname in test_img_class_counts:
                test_img_class_counts[cname] += 1
                test_total_instances += 1

    predictability: dict[str, Any] = {}
    for cname in class_list:
        n_tr = train_img_class_counts[cname]
        occ = occ_maps[cname]
        total_mass = float(occ.sum())
        if total_mass > 0:
            p = (occ / total_mass).reshape(-1)
            p_nz = p[p > 0]
            entropy_nats = float(-(p_nz * np.log(p_nz)).sum())
            entropy_norm = float(entropy_nats / np.log(grid_size * grid_size))
        else:
            entropy_norm = 1.0

        pts = np.asarray(centroids[cname], dtype=np.float64) if centroids[cname] else np.zeros((0, 2))
        centroid_disp = float(np.sqrt(np.var(pts[:, 0]) + np.var(pts[:, 1]))) if len(pts) >= 2 else None

        ms = train_masks_sample[cname]
        pair_ious = []
        if len(ms) >= 2:
            n_pairs = min(500, len(ms) * (len(ms) - 1) // 2)
            for _ in range(n_pairs):
                i, j = rng.choice(len(ms), size=2, replace=False)
                val = _mask_iou(ms[i], ms[j])
                if np.isfinite(val):
                    pair_ious.append(val)
        mean_pair_iou = float(np.mean(pair_ious)) if pair_ious else None

        prior_map = occ / max(n_tr, 1)

        predictability[cname] = {
            "train_image_class_count": int(n_tr),
            "test_image_class_count": int(test_img_class_counts[cname]),
            "group": "fixed_mediastinal" if cname in FIXED_CLASSES else ("non_fixed_p6" if cname in NON_FIXED_P6 else "exploratory_6"),
            "centroid_dispersion_rms": centroid_disp,
            "spatial_occupancy_entropy_norm": entropy_norm,
            "mean_pairwise_box_iou": mean_pair_iou,
            "median_box_area_frac": float(np.median(areas[cname])) if areas[cname] else None,
            "prior_peak_prob": float(prior_map.max()),
        }

    result = {
        "split_counts": split_counts,
        "test_unique_box_images": len(test_pos_images),
        "test_total_image_class_instances": int(test_total_instances),
        "test_powered8_instances": int(sum(test_img_class_counts[c] for c in POWERED8_CLASSES if c in test_img_class_counts)),
        "test_fixed2_instances": int(sum(test_img_class_counts[c] for c in FIXED_CLASSES if c in test_img_class_counts)),
        "test_non_fixed_p6_instances": int(sum(test_img_class_counts[c] for c in NON_FIXED_P6 if c in test_img_class_counts)),
        "per_class_predictability": predictability,
    }

    csv_path = out_dir / "stage1_anatomical_predictability.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_name", "group", "train_n", "test_n", "centroid_disp", "entropy_norm", "mean_pair_iou", "median_area_frac"])
        for cname in class_list:
            r = predictability[cname]
            w.writerow([
                cname, r["group"], r["train_image_class_count"], r["test_image_class_count"],
                f"{r['centroid_dispersion_rms']:.4f}" if r["centroid_dispersion_rms"] is not None else "",
                f"{r['spatial_occupancy_entropy_norm']:.4f}",
                f"{r['mean_pairwise_box_iou']:.4f}" if r["mean_pairwise_box_iou"] is not None else "",
                f"{r['median_box_area_frac']:.5f}" if r["median_box_area_frac"] is not None else "",
            ])
    return result


# ---------------------------------------------------------------------------
# Checkpoint loader helper (matches SwinJDX v13 exact signatures)
# ---------------------------------------------------------------------------
def _load_model(ckpt_path: Path, cfg: dict[str, Any], num_classes: int, is_gain: bool, use_p5_ln: bool, device: torch.device) -> torch.nn.Module:
    rcfg = json.loads(json.dumps(cfg))
    rcfg["backbone"]["pretrained"] = False
    img_size = int(rcfg["backbone"]["img_size"])
    in_chans = int(rcfg["backbone"].get("in_chans", 1))

    if is_gain:
        model = GainSwinClassifier(
            backbone_name=str(rcfg["backbone"]["name"]),
            img_size=img_size,
            in_chans=in_chans,
            n_classes=num_classes,
            pretrained=False,
        )
    else:
        model = SwinJDXLite(rcfg, n_classes=num_classes)
        if not use_p5_ln:
            model.p5_norm = nn.Identity()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    else:
        sd = ckpt
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model


def _compute_p5_cam_map(model: torch.nn.Module, x: torch.Tensor, class_idx: int, is_gain: bool, out_hw: int = 56) -> np.ndarray:
    """
    Returns RAW signed bilinearly upsampled P5 CAM map [out_hw, out_hw] for x [1,C,H,W].
    Matches `block1_raopc_closure.py`, `block4_single_factor_ablations.py`, and
    `train_gain_baseline.py` verbatim (no ReLU truncation before ranking).
    """
    with torch.no_grad():
        if is_gain:
            _, cam_all = model(x)
            cam = cam_all[0, class_idx]
        else:
            out = model.forward_with_branches(x)
            cam = out["cam_p5"][0, class_idx] if "cam_p5" in out else out["m_p3"][0, class_idx]
        cam = F.interpolate(
            cam.float().unsqueeze(0).unsqueeze(0),
            size=(out_hw, out_hw),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        return cam.cpu().numpy().astype(np.float32)


def _make_thoracic_mask(img_np: np.ndarray) -> np.ndarray:
    """Lightweight intensity-based thoracic/lung-field proxy mask (avoids black padding/borders)."""
    h, w = img_np.shape
    mask = np.zeros((h, w), dtype=bool)
    y0, y1 = int(0.12 * h), int(0.86 * h)
    x0, x1 = int(0.10 * w), int(0.90 * w)
    mask[y0:y1, x0:x1] = True
    mask = mask & (img_np > (float(img_np.min()) + 1e-3))
    if mask.sum() < 0.1 * h * w:
        mask[y0:y1, x0:x1] = True
    return mask


def _deletion_curve_from_order(
    model: torch.nn.Module,
    x_orig: torch.Tensor,
    x_blur: torch.Tensor,
    pixel_order: np.ndarray,
    class_idx: int,
    is_gain: bool,
    steps: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> tuple[list[float], list[float]]:
    """Returns `(probs, logits)` across deletion fractions (matches aopc.py clip bounds)."""
    _, _, h, w = x_orig.shape
    n_pix = h * w
    batch_imgs = []
    for frac in steps:
        k = round(frac * n_pix)
        m = np.zeros(n_pix, dtype=np.float32)
        if k > 0:
            m[pixel_order[:k]] = 1.0
        mt = torch.from_numpy(m.reshape(1, 1, h, w)).to(x_orig.device)
        batch_imgs.append(x_orig * (1.0 - mt) + x_blur * mt)
    xb = torch.cat(batch_imgs, dim=0)
    with torch.no_grad():
        if is_gain:
            logits_all, _ = model(xb)
        else:
            logits_all = model.forward_with_branches(xb)["z_hat"]
        z_raw = logits_all[:, class_idx].float()
        z_clip = torch.clamp(z_raw, -60.0, 60.0)
        probs = torch.sigmoid(z_clip).cpu().numpy().tolist()
        logits = z_raw.cpu().numpy().tolist()
    return probs, logits


def _raopc_from_curve(probs: list[float], min_prob_floor: float = 0.05) -> float:
    """Relative confidence-normalized rAOPC matching `swinjdx.eval.aopc.compute_excess_aopc_from_logits`."""
    p0_raw = float(probs[0])
    denom = max(p0_raw, float(min_prob_floor))
    return float(np.mean([(p0_raw - float(p)) / denom for p in probs[1:]]))


def _aopc_logit_from_curve(logits: list[float]) -> float:
    """Raw logit-drop AOPC matching `swinjdx.eval.aopc.compute_excess_aopc_from_logits`."""
    z0 = float(logits[0])
    return float(np.mean([z0 - float(z) for z in logits[1:]]))


def _get_box_mask_array(item: dict[str, Any]) -> np.ndarray | None:
    """Safely extracts singular `box_mask` [C, H, W] from CXRDataset item."""
    bm = item.get("box_mask")
    if bm is None:
        return None
    return bm.numpy() if isinstance(bm, torch.Tensor) else np.asarray(bm)


# ---------------------------------------------------------------------------
# Stage 2: Cross-image attribution permutation + oracle-independent metrics
# ---------------------------------------------------------------------------
def run_stage2_permutation_and_oracle_free(
    test_ds: CXRDataset,
    ckpt_map: dict[str, tuple[Path, bool, bool]],
    cfg: dict[str, Any],
    class_list: list[str],
    device: torch.device,
    existing_out: dict[str, Any],
    save_fn: Any,
    n_perms: int = 20,
    eval_hw: int = 56,
) -> dict[str, Any]:
    out = existing_out

    for run_id, (ckpt_path, is_gain, use_ln) in ckpt_map.items():
        if run_id in out:
            print(f"[SKIP Stage 2] {run_id} already completed.", flush=True)
            continue
        if not ckpt_path.is_file():
            print(f"[WARN Stage 2] Checkpoint missing: {ckpt_path}", flush=True)
            continue
        print(f"[Stage 2] Evaluating {run_id} ({ckpt_path.name})...", flush=True)
        model = _load_model(ckpt_path, cfg, len(class_list), is_gain, use_ln, device)
        rng = np.random.default_rng(2026)

        by_cls_maps: dict[str, list[np.ndarray]] = defaultdict(list)
        by_cls_masks: dict[str, list[np.ndarray]] = defaultdict(list)
        by_cls_ids: dict[str, list[str]] = defaultdict(list)
        by_cls_areas: dict[str, list[float]] = defaultdict(list)

        for idx in range(len(test_ds)):
            item = test_ds[idx]
            img_id = str(item["image_id"])
            bm_np = _get_box_mask_array(item)
            if bm_np is None or bm_np.sum() <= 0:
                continue
            x = item["image"].unsqueeze(0).to(device)
            for c_idx, cname in enumerate(class_list):
                gt_full = bm_np[c_idx]
                if gt_full.sum() <= 0:
                    continue
                area_full = float((gt_full > 0.5).mean())
                gt_eval = _downsample_binary_mask_preserve(gt_full, eval_hw)
                if gt_eval.sum() <= 0:
                    continue
                amap = _compute_p5_cam_map(model, x, c_idx, is_gain, out_hw=eval_hw)
                by_cls_maps[cname].append(amap)
                by_cls_masks[cname].append(gt_eval)
                by_cls_ids[cname].append(img_id)
                by_cls_areas[cname].append(area_full)

        records = []
        for cname, amaps in by_cls_maps.items():
            n = len(amaps)
            masks = by_cls_masks[cname]
            for i in range(n):
                ai, yi = amaps[i], masks[i]
                iou_matched = float(miou_area_matched(ai, yi))
                pix_ap = float(pixel_auprc(ai, yi))
                energy = float(energy_in_box(ai, yi))
                iou_top10 = float(miou_top20(ai, yi, top_k_pct=0.10))
                iou_top20 = float(miou_top20(ai, yi, top_k_pct=0.20))
                iou_top30 = float(miou_top20(ai, yi, top_k_pct=0.30))
                ai_01 = _normalize_01(ai)
                iou_t50 = _mask_iou((ai_01 >= 0.50).astype(np.float32), yi)
                iou_t80 = _mask_iou((ai_01 >= 0.80).astype(np.float32), yi)

                candidates = [j for j in range(n) if by_cls_ids[cname][j] != by_cls_ids[cname][i]]
                perm_ious = []
                if candidates:
                    picks = rng.choice(candidates, size=min(n_perms, len(candidates)), replace=False)
                    for j in picks:
                        perm_ious.append(float(miou_area_matched(amaps[int(j)], yi)))
                iou_perm = float(np.nanmean(perm_ious)) if perm_ious else iou_matched
                g_inst = iou_matched - iou_perm
                records.append({
                    "class_name": cname,
                    "area_frac": by_cls_areas[cname][i],
                    "iou_matched": iou_matched,
                    "iou_perm": iou_perm,
                    "g_instance": g_inst,
                    "pixel_ap": pix_ap,
                    "energy_in_box": energy,
                    "iou_top10": iou_top10,
                    "iou_top20": iou_top20,
                    "iou_top30": iou_top30,
                    "iou_t50": iou_t50,
                    "iou_t80": iou_t80,
                })

        def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
            if not sub:
                return {"n": 0}
            keys = ["iou_matched", "iou_perm", "g_instance", "pixel_ap", "energy_in_box", "iou_top10", "iou_top20", "iou_top30", "iou_t50", "iou_t80"]
            return {"n": len(sub), **{k: _safe_mean([r[k] for r in sub]) for k in keys}}

        out[run_id] = {
            "eval_hw": eval_hw,
            "all14": _agg(records),
            "powered8": _agg([r for r in records if r["class_name"] in POWERED8_CLASSES]),
            "fixed_mediastinal": _agg([r for r in records if r["class_name"] in FIXED_CLASSES]),
            "non_fixed_p6": _agg([r for r in records if r["class_name"] in NON_FIXED_P6]),
            "tiny_lt1pct": _agg([r for r in records if r["area_frac"] < 0.01]),
        }
        save_fn()
        del model
        _clear_cuda()

    return out


# ---------------------------------------------------------------------------
# Stage 3: Anatomy-matched random deletion (identical masks across models)
# ---------------------------------------------------------------------------
def run_stage3_anatomy_matched_deletion(
    test_ds: CXRDataset,
    ckpt_map: dict[str, tuple[Path, bool, bool]],
    cfg: dict[str, Any],
    class_list: list[str],
    device: torch.device,
    existing_out: dict[str, Any],
    save_fn: Any,
    max_instances: int = 250,
) -> dict[str, Any]:
    """
    Compares 3 deletion orders using IDENTICAL random pixel masks across checkpoints
    and exact `aopc.py` RNG stream parity (both probability rAOPC and logit AOPC):
      - uniform_rand: uniform random permutation over the whole HxW frame
      - lung_rand:    random permutation restricted to the central thoracic/lung proxy mask
      - attr_cam:     model's own raw P5 CAM deletion order (with tie-breaking noise)
    """
    out = existing_out
    pending_runs = [
        (run_id, spec)
        for run_id, spec in ckpt_map.items()
        if run_id not in out and spec[0].is_file()
    ]
    if not pending_runs:
        print("[SKIP Stage 3] All available checkpoints already completed.", flush=True)
        return out

    img_sz = int(cfg["backbone"]["img_size"])
    blur_sigma = float(cfg["xai_eval"]["deletion_insertion"].get("baseline_blur_sigma_px", 9.0)) * (float(img_sz) / 448.0)
    n_pix = img_sz * img_sz

    selected = []
    for idx in range(len(test_ds)):
        item = test_ds[idx]
        bm_np = _get_box_mask_array(item)
        if bm_np is None or bm_np.sum() <= 0:
            continue
        for c_idx, cname in enumerate(class_list):
            if cname in POWERED8_CLASSES and bm_np[c_idx].sum() > 0:
                selected.append((idx, str(item["image_id"]), c_idx, cname))
    rng_sel = np.random.default_rng(42)
    if len(selected) > max_instances:
        keep_idx = sorted(rng_sel.choice(len(selected), size=max_instances, replace=False).tolist())
        selected = [selected[k] for k in keep_idx]

    print(f"[Stage 3] Precomputing blur & shared random masks for {len(selected)} Powered-8 instances...", flush=True)
    img_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    precomputed = []
    for idx, img_id, c_idx, cname in selected:
        if idx not in img_cache:
            img_2d = test_ds[idx]["image"][0].numpy()
            blur_2d = gaussian_blur_baseline(img_2d, sigma_px=blur_sigma)
            thoracic = _make_thoracic_mask(img_2d).reshape(-1)
            img_cache[idx] = (img_2d, blur_2d, thoracic)
        img_2d, blur_2d, thoracic = img_cache[idx]

        # Exact aopc.py RNG stream consumption order for paired parity
        seed = zlib.crc32(f"{img_id}:{c_idx}".encode()) & 0xFFFFFFFF
        rng_i = np.random.default_rng(seed)
        tie_noise = rng_i.random(n_pix)
        unif_order = rng_i.permutation(n_pix)
        in_idx = np.flatnonzero(thoracic)
        out_idx = np.flatnonzero(~thoracic)
        lung_order = np.concatenate([rng_i.permutation(in_idx), rng_i.permutation(out_idx)])
        precomputed.append((idx, img_id, c_idx, cname, tie_noise, unif_order, lung_order))

    for run_id, (ckpt_path, is_gain, use_ln) in ckpt_map.items():
        if run_id in out:
            print(f"[SKIP Stage 3] {run_id} already completed.", flush=True)
            continue
        if not ckpt_path.is_file():
            print(f"[WARN Stage 3] Checkpoint missing: {ckpt_path}", flush=True)
            continue
        print(f"[Stage 3] Evaluating {run_id} ({ckpt_path.name})...", flush=True)
        model = _load_model(ckpt_path, cfg, len(class_list), is_gain, use_ln, device)
        recs = []
        for idx, img_id, c_idx, cname, tie_noise, unif_order, lung_order in precomputed:
            img_2d, blur_2d, _ = img_cache[idx]
            x = torch.from_numpy(img_2d).float().unsqueeze(0).unsqueeze(0).to(device)
            x_blur = torch.from_numpy(blur_2d).float().unsqueeze(0).unsqueeze(0).to(device)

            cam_hw = _compute_p5_cam_map(model, x, c_idx, is_gain, out_hw=img_sz)
            attr_order = np.lexsort((tie_noise, -cam_hw.ravel()))

            p_attr, z_attr = _deletion_curve_from_order(model, x, x_blur, attr_order, c_idx, is_gain)
            p_unif, z_unif = _deletion_curve_from_order(model, x, x_blur, unif_order, c_idx, is_gain)
            p_lung, z_lung = _deletion_curve_from_order(model, x, x_blur, lung_order, c_idx, is_gain)
            # Align step 0% exactly across all 3 curves (matches aopc.py line 159)
            p_unif[0] = p_attr[0]
            p_lung[0] = p_attr[0]
            z_unif[0] = z_attr[0]
            z_lung[0] = z_attr[0]

            r_attr = _raopc_from_curve(p_attr, min_prob_floor=0.05)
            r_unif = _raopc_from_curve(p_unif, min_prob_floor=0.05)
            r_lung = _raopc_from_curve(p_lung, min_prob_floor=0.05)

            l_attr = _aopc_logit_from_curve(z_attr)
            l_unif = _aopc_logit_from_curve(z_unif)
            l_lung = _aopc_logit_from_curve(z_lung)

            recs.append({
                "class_name": cname,
                "raopc_attr": r_attr,
                "raopc_unif_rand": r_unif,
                "raopc_lung_rand": r_lung,
                "delta_vs_unif": r_attr - r_unif,
                "delta_vs_lung": r_attr - r_lung,
                "aopc_logit_attr": l_attr,
                "aopc_logit_unif_rand": l_unif,
                "aopc_logit_lung_rand": l_lung,
                "delta_logit_vs_unif": l_attr - l_unif,
                "delta_logit_vs_lung": l_attr - l_lung,
            })

        def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
            if not sub:
                return {"n": 0}
            keys = [
                "raopc_attr", "raopc_unif_rand", "raopc_lung_rand", "delta_vs_unif", "delta_vs_lung",
                "aopc_logit_attr", "aopc_logit_unif_rand", "aopc_logit_lung_rand", "delta_logit_vs_unif", "delta_logit_vs_lung",
            ]
            return {"n": len(sub), **{k: _safe_mean([r[k] for r in sub]) for k in keys}}

        out[run_id] = {
            "powered8": _agg(recs),
            "fixed_mediastinal": _agg([r for r in recs if r["class_name"] in FIXED_CLASSES]),
            "non_fixed_p6": _agg([r for r in recs if r["class_name"] in NON_FIXED_P6]),
        }
        save_fn()
        del model
        _clear_cuda()

    return out


# ---------------------------------------------------------------------------
# Stage 4: Backfill missing Block 4 metric (ablation_no_layernorm_s42)
# ---------------------------------------------------------------------------
def run_stage4_backfill_ablation(
    test_ds: CXRDataset,
    ckpt_path: Path,
    cfg: dict[str, Any],
    class_list: list[str],
    device: torch.device,
) -> dict[str, Any]:
    if not ckpt_path.is_file():
        return {"status": "skipped", "reason": f"missing {ckpt_path}"}
    model = _load_model(ckpt_path, cfg, len(class_list), is_gain=False, use_p5_ln=False, device=device)
    p3_mious, hrs = [], []
    with torch.no_grad():
        for idx in range(len(test_ds)):
            item = test_ds[idx]
            bm_np = _get_box_mask_array(item)
            if bm_np is None or bm_np.sum() <= 0:
                continue
            x = item["image"].unsqueeze(0).to(device)
            branches = model.forward_with_branches(x)
            mc = branches.get("m_p3")
            if mc is None:
                continue
            for c_idx in range(len(class_list)):
                gt = bm_np[c_idx]
                if gt.sum() <= 0:
                    continue
                # Upsample raw m_p3 to full 448x448 GT resolution (matches block4_single_factor_ablations.py)
                m_up = F.interpolate(
                    mc[0, c_idx].float().unsqueeze(0).unsqueeze(0),
                    size=gt.shape,
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].cpu().numpy()
                loc = evaluate_instance_localization(m_up, gt)
                p3_mious.append(float(loc["miou_area_matched"]))
                hrs.append(float(loc["pointing_hit_rate"]))
    del model
    _clear_cuda()
    return {
        "status": "completed",
        "run_id": "ablation_no_layernorm_s42",
        "eval_hw": int(cfg["backbone"]["img_size"]),
        "n_instances": len(p3_mious),
        "p3_mc_miou_area": _safe_mean(p3_mious),
        "p3_mc_pointing_hr": _safe_mean(hrs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/default.yaml")
    ap.add_argument("--taxonomy", type=Path, default=REPO_ROOT / "configs/class_taxonomy.yaml")
    ap.add_argument("--checkpoints-dir", type=Path, default=REPO_ROOT / "checkpoints")
    ap.add_argument("--local-img-dir", type=Path, default=Path("/content/local_data/images"))
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/cmpb_eval")
    ap.add_argument("--n-perms", type=int, default=20)
    ap.add_argument("--max-del-instances", type=int, default=250)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(args.config))
    tax = load_class_taxonomy(str(args.taxonomy))
    class_list = list(tax["local_classes"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    master_path = args.out_dir / "cmpb_master_metrics.json"
    master: dict[str, Any] = json.loads(master_path.read_text(encoding="utf-8")) if master_path.is_file() else {}
    master["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    master["device"] = str(device)

    def _save_master() -> None:
        master["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tmp = master_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(master, indent=2), encoding="utf-8")
        tmp.replace(master_path)

    train_m = REPO_ROOT / "data/processed/train_manifest.jsonl"
    val_m = REPO_ROOT / "data/processed/val_manifest.jsonl"
    test_m = REPO_ROOT / "data/processed/test_manifest.jsonl"
    box_coord_size = float(cfg["backbone"]["img_size"])

    # Stage 1
    if "stage1_manifest_predictability" not in master:
        print("=== Running Stage 1: Manifest Reconciliation & Anatomical Predictability ===", flush=True)
        master["stage1_manifest_predictability"] = run_stage1_manifest_and_predictability(
            train_m, val_m, test_m, class_list, args.out_dir, box_coord_size=box_coord_size
        )
        _save_master()

    local_cache = str(args.local_img_dir) if args.local_img_dir.exists() else None
    test_ds = CXRDataset(
        manifest_path=str(test_m),
        class_list=class_list,
        image_size=int(cfg["backbone"]["img_size"]),
        is_train=False,
        local_ssd_cache_dir=local_cache,
        normalize_imagenet=bool(cfg["data"].get("normalize_imagenet", True)),
    )

    def _find_ckpt(run_id: str) -> Path:
        for cand in [
            args.checkpoints_dir / run_id / "best.pt",
            args.checkpoints_dir / run_id / "last.pt",
            args.checkpoints_dir / run_id / f"{run_id}_best.pt",
        ]:
            if cand.is_file():
                return cand
        return args.checkpoints_dir / run_id / "best.pt"

    ckpt_map = {
        "m2_s42": (_find_ckpt("m2_s42"), False, True),
        "m3_s42": (_find_ckpt("m3_s42"), False, True),
        "gain_s42": (_find_ckpt("gain_s42"), True, True),
        "gain_s7": (_find_ckpt("gain_s7"), True, True),
        "gain_s99": (_find_ckpt("gain_s99"), True, True),
        "m3_shuffled_s42": (_find_ckpt("m3_shuffled_s42"), False, True),
    }

    # Stage 2 (resumable per run_id)
    print("=== Running Stage 2: Cross-Image Permutation & Oracle-Independent Metrics ===", flush=True)
    s2 = master.setdefault("stage2_permutation_and_oracle_free", {})
    run_stage2_permutation_and_oracle_free(
        test_ds, ckpt_map, cfg, class_list, device, existing_out=s2, save_fn=_save_master, n_perms=args.n_perms
    )

    # Stage 3 (resumable per run_id)
    print("=== Running Stage 3: Anatomy-Matched Random Deletion (Shared Masks) ===", flush=True)
    s3 = master.setdefault("stage3_anatomy_matched_deletion", {})
    run_stage3_anatomy_matched_deletion(
        test_ds, ckpt_map, cfg, class_list, device, existing_out=s3, save_fn=_save_master, max_instances=args.max_del_instances
    )

    # Stage 4
    if master.get("stage4_ablation_backfill", {}).get("status") != "completed":
        print("=== Running Stage 4: Backfill ablation_no_layernorm_s42 ===", flush=True)
        master["stage4_ablation_backfill"] = run_stage4_backfill_ablation(
            test_ds, _find_ckpt("ablation_no_layernorm_s42"), cfg, class_list, device
        )
        _save_master()

    print(f"\nDONE! Saved verified results to: {master_path}", flush=True)


if __name__ == "__main__":
    main()
