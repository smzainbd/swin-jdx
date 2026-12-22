#!/usr/bin/env python3
"""
scripts/eval_gate0.py — Validation-Only Gate Evaluator (Zero Test Leakage).

Evaluates `M2_s42` vs. `M3_s42` STRICTLY on:
1. VinDr `val_manifest.jsonl` (n=1,500):
   - 20-image Layer-IG completeness gate (`evaluate_smoke_ig_completeness_gate`, median delta_comp <= 0.05)
   - `P5-only Layer-IG` `miou_area_matched` gain (`M3_s42 > M2_s42`)
   - `powered-8` macro-AUROC non-inferiority (`delta >= -0.02`)
2. Official Stanford AIMI `CheXlocalize val` (`gt_segmentations_val.json`, frontal only):
   - Zero-shot `coupled` & `P5-only` Layer-IG `miou_area_matched` gain (`M3_s42 > M2_s42`)

Explicitly raises RuntimeError if any `test` split path is passed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def assert_validation_only_path(path: Path, label: str) -> None:
    low = str(path).lower().replace("\\", "/")
    forbidden_tokens = (
        "test_manifest",
        "official_test",
        "gt_segmentations_test",
        "hb_segmentations_test",
        "test_labels",
        "/test/",
    )
    if any(tok in low for tok in forbidden_tokens) or low.startswith("test/"):
        raise RuntimeError(
            f"ZERO-TEST-LEAKAGE VIOLATION: Gate 0 refused {label}={path}. "
            "Gate 0 must run strictly on val_manifest.jsonl and CheXlocalize val."
        )


def resolve_chexlocalize_val_json(path: Path) -> Path:
    """Resolve gt_segmentations_val.json across both flat and nested chexlocalize_dataset/ layouts."""
    assert_validation_only_path(path, "--chex-val-json")
    if path.is_file():
        return path
    candidates = [
        path.parent / "chexlocalize_dataset" / "chexlocalize" / "CheXlocalize" / path.name,
        path.parent / "chexlocalize_dataset" / path.name,
        Path("data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXlocalize/gt_segmentations_val.json"),
        Path("data/raw/chexlocalize/chexlocalize_dataset/gt_segmentations_val.json"),
        Path("data/raw/chexlocalize/gt_segmentations_val.json"),
    ]
    for cand in candidates:
        assert_validation_only_path(cand, "--chex-val-json")
        if cand.is_file():
            return cand
    # Recursive search under data/raw/chexlocalize or path.parent for arbitrary unzip depth
    for search_root in [path.parent, Path("data/raw/chexlocalize")]:
        if search_root.is_dir():
            for hit in sorted(search_root.rglob(path.name)):
                assert_validation_only_path(hit, "--chex-val-json")
                if hit.is_file():
                    return hit
    return path


def evaluate_gate0_decision(
    median_ig_delta_comp: float,
    val_p5_only_miou_m3: float,
    val_p5_only_miou_m2: float,
    val_powered8_auroc_m3: float,
    val_powered8_auroc_m2: float,
    chex_val_miou_m3: float,
    chex_val_miou_m2: float,
    max_comp_tol: float = 0.05,
    min_auroc_delta: float = -0.02,
    median_p5_ig_delta_comp: float = 0.0,
    val_p3_auroc_m3: float = 1.0,
    val_corr_p5_p3_m3: float = 1.0,
    min_p3_auroc: float = 0.80,
) -> dict[str, Any]:
    """Deterministic Gate 0 Go/No-Go decision rule."""
    p5_delta = float(val_p5_only_miou_m3 - val_p5_only_miou_m2)
    auroc_delta = float(val_powered8_auroc_m3 - val_powered8_auroc_m2)
    chex_val_delta = float(chex_val_miou_m3 - chex_val_miou_m2)

    ig_ok = bool(median_ig_delta_comp <= max_comp_tol and median_p5_ig_delta_comp <= max_comp_tol)
    p5_ok = bool(p5_delta > 0.0)
    auroc_ok = bool(auroc_delta >= min_auroc_delta)
    chex_ok = bool(chex_val_delta > 0.0)
    branch_ok = bool(val_p3_auroc_m3 >= min_p3_auroc and val_corr_p5_p3_m3 > 0.0)
    gate0_pass = bool(ig_ok and p5_ok and auroc_ok and chex_ok and branch_ok)

    return {
        "median_ig_completeness_delta": float(median_ig_delta_comp),
        "median_p5_ig_completeness_delta": float(median_p5_ig_delta_comp),
        "ig_completeness_pass": ig_ok,
        "val_p5_only_miou_m3": float(val_p5_only_miou_m3),
        "val_p5_only_miou_m2": float(val_p5_only_miou_m2),
        "val_p5_only_miou_delta": p5_delta,
        "val_p5_only_pass": p5_ok,
        "val_powered8_auroc_m3": float(val_powered8_auroc_m3),
        "val_powered8_auroc_m2": float(val_powered8_auroc_m2),
        "val_powered8_auroc_delta": auroc_delta,
        "val_powered8_auroc_pass": auroc_ok,
        "chexlocalize_val_miou_m3": float(chex_val_miou_m3),
        "chexlocalize_val_miou_m2": float(chex_val_miou_m2),
        "chexlocalize_val_miou_delta": chex_val_delta,
        "chexlocalize_val_pass": chex_ok,
        "val_p3_auroc_m3": float(val_p3_auroc_m3),
        "val_corr_p5_p3_m3": float(val_corr_p5_p3_m3),
        "branch_health_pass": branch_ok,
        "gate0_pass": gate0_pass,
        "recommendation": (
            "GO: Validation gate passed; proceed to multi-seed, held-out, and cross-architecture runs."
            if gate0_pass
            else "NO-GO / PIVOT: Halt full scaling; diagnose P5/loss on val splits or pivot to TMLR/MELBA Outcome C."
        ),
    }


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
    parser = argparse.ArgumentParser(description="Gate 0 validation-only Go/No-Go evaluator (zero test leakage)")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/class_taxonomy.yaml"))
    parser.add_argument("--train-manifest", type=Path, default=Path("data/processed/train_manifest.jsonl"))
    parser.add_argument("--val-manifest", type=Path, default=Path("data/processed/val_manifest.jsonl"))
    parser.add_argument("--local-img-dir", type=Path, default=None)
    parser.add_argument(
        "--chex-val-json",
        type=Path,
        default=Path("data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXlocalize/gt_segmentations_val.json"),
    )
    parser.add_argument("--chex-img-root", type=Path, default=Path("data/raw/chexpert"))
    parser.add_argument("--m2-ckpt", type=Path, default=Path("checkpoints/m2_s42/best.pt"))
    parser.add_argument("--m3-ckpt", type=Path, default=Path("checkpoints/m3_s42/best.pt"))
    parser.add_argument("--backbone", type=str, default=None, help="Optional backbone override (e.g. convnext_tiny...)")
    parser.add_argument("--ig-internal-bs", type=int, default=16)
    parser.add_argument("--mean-p3-samples", type=int, default=256)
    parser.add_argument("--max-val-images", type=int, default=0, help="If >0, limit VinDr val images (for smoke tests)")
    parser.add_argument("--max-chex-images", type=int, default=0, help="If >0, limit CheXlocalize val images (for smoke tests)")
    parser.add_argument("--out-json", type=Path, default=Path("results/gate0_val_summary.json"))
    args = parser.parse_args()

    # Hard zero-test-leakage guard
    assert_validation_only_path(args.train_manifest, "--train-manifest")
    assert_validation_only_path(args.val_manifest, "--val-manifest")
    chex_val_json = resolve_chexlocalize_val_json(args.chex_val_json)

    import torch

    from swinjdx.data.chexlocalize import CheXlocalizeDataset
    from swinjdx.data.dataset import CXRDataset
    from swinjdx.eval.attribution import (
        compute_branch_attribution_decomposition,
        compute_grad_cam_p3,
        compute_layer_ig,
        evaluate_smoke_ig_completeness_gate,
    )
    from swinjdx.eval.localization import miou_area_matched
    from swinjdx.models.swin_jdx import SwinJDXLite
    from swinjdx.training.trainer import compute_powered8_macro_auroc
    from swinjdx.utils.config import load_class_taxonomy, load_config

    cfg = load_config(str(args.config))
    cfg["backbone"]["pretrained"] = False
    if args.backbone:
        cfg["backbone"]["name"] = args.backbone
    tax = load_class_taxonomy(str(args.taxonomy))
    class_list = list(tax["local_classes"])
    img_size = int(cfg["backbone"]["img_size"])
    local_img_dir = str(args.local_img_dir) if args.local_img_dir else cfg["data"].get(
        "local_ssd_cache_dir_local", "data/local_images"
    )
    normalize_imagenet = bool(cfg.get("data", {}).get("normalize_imagenet", True))

    powered_names = set(tax.get("powered_8_classes", [
        "Aortic enlargement", "Cardiomegaly", "Pulmonary fibrosis", "Pleural thickening",
        "Pleural effusion", "Lung Opacity", "Nodule/Mass", "Other lesion",
    ]))
    powered_indices = [i for i, c in enumerate(class_list) if c in powered_names]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m2 = SwinJDXLite(cfg, n_classes=len(class_list)).to(device).eval()
    m3 = SwinJDXLite(cfg, n_classes=len(class_list)).to(device).eval()
    m2.load_state_dict(torch.load(args.m2_ckpt, map_location=device, weights_only=False)["model_state_dict"])
    m3.load_state_dict(torch.load(args.m3_ckpt, map_location=device, weights_only=False)["model_state_dict"])

    # Compute spatial train_mean_p3_feature per checkpoint strictly on train split
    train_ds = CXRDataset(
        str(args.train_manifest),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=local_img_dir,
        normalize_imagenet=normalize_imagenet,
        max_samples=int(args.mean_p3_samples),
    )
    mean_p3_m2 = _compute_spatial_mean_p3(m2, train_ds, device=device)
    mean_p3_m3 = _compute_spatial_mean_p3(m3, train_ds, device=device)

    # 1. VinDr val_manifest.jsonl (n=1,500)
    val_ds = CXRDataset(
        str(args.val_manifest),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=local_img_dir,
        normalize_imagenet=normalize_imagenet,
        max_samples=int(args.max_val_images),
    )

    y_true_all, p_m2_all, p_m3_all = [], [], []
    p5_m2_all, p5_m3_all, p3_m2_all, p3_m3_all = [], [], [], []
    z5_m2_all, z5_m3_all, z3_m2_all, z3_m3_all = [], [], [], []

    coupled_miou_m2, coupled_miou_m3 = [], []
    p5_miou_m2, p5_miou_m3 = [], []
    p3_miou_m2, p3_miou_m3 = [], []
    mc_miou_m2, mc_miou_m3 = [], []
    gc_miou_m2, gc_miou_m3 = [], []
    ig_comp_deltas, p5_comp_deltas = [], []
    deltas_zero_20, deltas_mean_20 = [], []

    for idx in range(len(val_ds)):
        item = val_ds[idx]
        x = item["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            _, _, p3_2 = m2(x)
            _, _, p3_3 = m3(x)
            b2 = m2.forward_branches_from_p3(p3_2)
            b3 = m3.forward_branches_from_p3(p3_3)
        p3_2 = p3_2.detach().clone()
        p3_3 = p3_3.detach().clone()

        y_true_all.append(item["multi_hot"].numpy())
        p_m2_all.append(torch.sigmoid(b2["z_hat"].float()).squeeze(0).cpu().numpy())
        p_m3_all.append(torch.sigmoid(b3["z_hat"].float()).squeeze(0).cpu().numpy())
        p5_m2_all.append(torch.sigmoid(b2["z_p5"].float()).squeeze(0).cpu().numpy())
        p5_m3_all.append(torch.sigmoid(b3["z_p5"].float()).squeeze(0).cpu().numpy())
        p3_m2_all.append(torch.sigmoid(b2["z_p3"].float()).squeeze(0).cpu().numpy())
        p3_m3_all.append(torch.sigmoid(b3["z_p3"].float()).squeeze(0).cpu().numpy())
        z5_m2_all.append(b2["z_p5"].float().squeeze(0).cpu().numpy())
        z5_m3_all.append(b3["z_p5"].float().squeeze(0).cpu().numpy())
        z3_m2_all.append(b2["z_p3"].float().squeeze(0).cpu().numpy())
        z3_m3_all.append(b3["z_p3"].float().squeeze(0).cpu().numpy())

        has_box = item["has_box"].numpy()
        box_mask = item["box_mask"].numpy()
        pos_cs = np.where(has_box > 0.5)[0]
        recorded_smoke_img = False

        for c in pos_cs:
            c_int = int(c)
            d2 = compute_branch_attribution_decomposition(
                m2, p3_2, class_idx=c_int, steps=24, internal_batch_size=args.ig_internal_bs,
                target_size=img_size, baseline_mode="train_mean_p3_feature", mean_p3_baseline=mean_p3_m2,
            )
            d3 = compute_branch_attribution_decomposition(
                m3, p3_3, class_idx=c_int, steps=24, internal_batch_size=args.ig_internal_bs,
                target_size=img_size, baseline_mode="train_mean_p3_feature", mean_p3_baseline=mean_p3_m3,
            )
            coupled_miou_m2.append(float(miou_area_matched(d2["coupled_ig"]["heatmap"], box_mask[c_int])))
            coupled_miou_m3.append(float(miou_area_matched(d3["coupled_ig"]["heatmap"], box_mask[c_int])))
            p5_miou_m2.append(float(miou_area_matched(d2["p5_only_ig"]["heatmap"], box_mask[c_int])))
            p5_miou_m3.append(float(miou_area_matched(d3["p5_only_ig"]["heatmap"], box_mask[c_int])))
            p3_miou_m2.append(float(miou_area_matched(d2["p3_only_ig"]["heatmap"], box_mask[c_int])))
            p3_miou_m3.append(float(miou_area_matched(d3["p3_only_ig"]["heatmap"], box_mask[c_int])))
            mc_miou_m2.append(float(miou_area_matched(d2["intrinsic_mc"], box_mask[c_int])))
            mc_miou_m3.append(float(miou_area_matched(d3["intrinsic_mc"], box_mask[c_int])))
            gc_miou_m2.append(float(miou_area_matched(
                compute_grad_cam_p3(m2, p3_2, class_idx=c_int, target_size=img_size), box_mask[c_int]
            )))
            gc_miou_m3.append(float(miou_area_matched(
                compute_grad_cam_p3(m3, p3_3, class_idx=c_int, target_size=img_size), box_mask[c_int]
            )))

            ig_comp_deltas.append(float(d3["coupled_ig"]["completeness_delta"]))
            p5_comp_deltas.append(float(d3["p5_only_ig"]["completeness_delta"]))

            if (not recorded_smoke_img) and len(deltas_mean_20) < 20:
                recorded_smoke_img = True
                deltas_mean_20.append(float(d3["coupled_ig"]["completeness_delta"]))
                z_res = compute_layer_ig(
                    m3, p3_3, class_idx=c_int, steps=48, max_tol=0.05, max_steps=48,
                    baseline_mode="zero", internal_batch_size=args.ig_internal_bs,
                    target_size=img_size, branch="coupled",
                )
                deltas_zero_20.append(float(z_res["completeness_delta"]))

    y_val_arr = np.asarray(y_true_all)
    pow8_m2, _ = compute_powered8_macro_auroc(y_val_arr, np.asarray(p_m2_all), powered_indices)
    pow8_m3, _ = compute_powered8_macro_auroc(y_val_arr, np.asarray(p_m3_all), powered_indices)
    p5_pow8_m2, _ = compute_powered8_macro_auroc(y_val_arr, np.asarray(p5_m2_all), powered_indices)
    p5_pow8_m3, _ = compute_powered8_macro_auroc(y_val_arr, np.asarray(p5_m3_all), powered_indices)
    p3_pow8_m2, _ = compute_powered8_macro_auroc(y_val_arr, np.asarray(p3_m2_all), powered_indices)
    p3_pow8_m3, _ = compute_powered8_macro_auroc(y_val_arr, np.asarray(p3_m3_all), powered_indices)

    z5_m2_f, z3_m2_f = np.asarray(z5_m2_all).ravel(), np.asarray(z3_m2_all).ravel()
    z5_m3_f, z3_m3_f = np.asarray(z5_m3_all).ravel(), np.asarray(z3_m3_all).ravel()
    corr_m2 = float(np.corrcoef(z5_m2_f, z3_m2_f)[0, 1]) if np.std(z5_m2_f) > 1e-8 and np.std(z3_m2_f) > 1e-8 else 0.0
    corr_m3 = float(np.corrcoef(z5_m3_f, z3_m3_f)[0, 1]) if np.std(z5_m3_f) > 1e-8 and np.std(z3_m3_f) > 1e-8 else 0.0

    smoke_gate = None
    if deltas_zero_20:
        smoke_gate = evaluate_smoke_ig_completeness_gate(
            deltas_zero_s48=deltas_zero_20,
            deltas_mean_s48=deltas_mean_20,
            max_median_tol=0.05,
        )

    # 2. Official Stanford AIMI CheXlocalize val (frontal only)
    chex_ds = CheXlocalizeDataset(
        gt_seg_json_path=chex_val_json,
        image_roots=[
            args.chex_img_root,
            args.chex_img_root / "valid",
            Path("data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXpert"),
        ],
        taxonomy=tax,
        image_size=img_size,
        frontal_only=True,
        include_candidates=False,
        box_to_box=False,
        normalize_imagenet=normalize_imagenet,
    )
    chex_limit = len(chex_ds) if int(args.max_chex_images) <= 0 else min(len(chex_ds), int(args.max_chex_images))
    chex_m2_scores, chex_m3_scores = [], []
    chex_p5_m2, chex_p5_m3 = [], []
    chex_mc_m2, chex_mc_m3 = [], []
    chex_comp_deltas = []

    for idx in range(chex_limit):
        item = chex_ds[idx]
        has_mask = item["has_mask"].numpy()
        pos_classes = np.where(has_mask > 0.5)[0]
        if len(pos_classes) == 0:
            continue
        x = item["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            _, _, p3_2 = m2(x)
            _, _, p3_3 = m3(x)
        p3_2 = p3_2.detach().clone()
        p3_3 = p3_3.detach().clone()
        gt_mask = item["gt_mask"].numpy()

        for c in pos_classes:
            c_int = int(c)
            d2 = compute_branch_attribution_decomposition(
                m2, p3_2, class_idx=c_int, steps=24, internal_batch_size=args.ig_internal_bs,
                target_size=img_size, baseline_mode="train_mean_p3_feature", mean_p3_baseline=mean_p3_m2,
            )
            d3 = compute_branch_attribution_decomposition(
                m3, p3_3, class_idx=c_int, steps=24, internal_batch_size=args.ig_internal_bs,
                target_size=img_size, baseline_mode="train_mean_p3_feature", mean_p3_baseline=mean_p3_m3,
            )
            chex_m2_scores.append(float(miou_area_matched(d2["coupled_ig"]["heatmap"], gt_mask[c_int])))
            chex_m3_scores.append(float(miou_area_matched(d3["coupled_ig"]["heatmap"], gt_mask[c_int])))
            chex_p5_m2.append(float(miou_area_matched(d2["p5_only_ig"]["heatmap"], gt_mask[c_int])))
            chex_p5_m3.append(float(miou_area_matched(d3["p5_only_ig"]["heatmap"], gt_mask[c_int])))
            chex_mc_m2.append(float(miou_area_matched(d2["intrinsic_mc"], gt_mask[c_int])))
            chex_mc_m3.append(float(miou_area_matched(d3["intrinsic_mc"], gt_mask[c_int])))
            chex_comp_deltas.append(float(d3["coupled_ig"]["completeness_delta"]))

    if not chex_m3_scores:
        raise RuntimeError(
            f'Gate 0 evaluated 0 CheXlocalize val mask instances from {chex_val_json}. '
            'Verify CheXpert valid images and gt_segmentations_val.json are extracted.'
        )

    summary = evaluate_gate0_decision(
        median_ig_delta_comp=float(np.median(ig_comp_deltas)) if ig_comp_deltas else 1.0,
        val_p5_only_miou_m3=float(np.mean(p5_miou_m3)) if p5_miou_m3 else 0.0,
        val_p5_only_miou_m2=float(np.mean(p5_miou_m2)) if p5_miou_m2 else 0.0,
        val_powered8_auroc_m3=pow8_m3,
        val_powered8_auroc_m2=pow8_m2,
        chex_val_miou_m3=float(np.mean(chex_m3_scores)) if chex_m3_scores else 0.0,
        chex_val_miou_m2=float(np.mean(chex_m2_scores)) if chex_m2_scores else 0.0,
        median_p5_ig_delta_comp=float(np.median(p5_comp_deltas)) if p5_comp_deltas else 1.0,
        val_p3_auroc_m3=p3_pow8_m3,
        val_corr_p5_p3_m3=corr_m3,
    )
    summary.update({
        "baseline_mode": "train_mean_p3_feature",
        "mean_p3_samples": int(args.mean_p3_samples),
        "val_p5_auroc_m2": p5_pow8_m2,
        "val_p5_auroc_m3": p5_pow8_m3,
        "val_p3_auroc_m2": p3_pow8_m2,
        "val_corr_p5_p3_m2": corr_m2,
        "val_coupled_miou_m2": float(np.mean(coupled_miou_m2)) if coupled_miou_m2 else 0.0,
        "val_coupled_miou_m3": float(np.mean(coupled_miou_m3)) if coupled_miou_m3 else 0.0,
        "val_coupled_miou_delta": (float(np.mean(coupled_miou_m3)) - float(np.mean(coupled_miou_m2))) if coupled_miou_m3 else 0.0,
        "val_p3_only_miou_m2": float(np.mean(p3_miou_m2)) if p3_miou_m2 else 0.0,
        "val_p3_only_miou_m3": float(np.mean(p3_miou_m3)) if p3_miou_m3 else 0.0,
        "val_mc_miou_m2": float(np.mean(mc_miou_m2)) if mc_miou_m2 else 0.0,
        "val_mc_miou_m3": float(np.mean(mc_miou_m3)) if mc_miou_m3 else 0.0,
        "val_gradcam_miou_m2": float(np.mean(gc_miou_m2)) if gc_miou_m2 else 0.0,
        "val_gradcam_miou_m3": float(np.mean(gc_miou_m3)) if gc_miou_m3 else 0.0,
        "chexlocalize_val_p5_only_miou_m2": float(np.mean(chex_p5_m2)) if chex_p5_m2 else 0.0,
        "chexlocalize_val_p5_only_miou_m3": float(np.mean(chex_p5_m3)) if chex_p5_m3 else 0.0,
        "chexlocalize_val_mc_miou_m2": float(np.mean(chex_mc_m2)) if chex_mc_m2 else 0.0,
        "chexlocalize_val_mc_miou_m3": float(np.mean(chex_mc_m3)) if chex_mc_m3 else 0.0,
        "median_chex_ig_completeness_delta": float(np.median(chex_comp_deltas)) if chex_comp_deltas else 1.0,
        "n_vindr_val_box_instances": len(p5_miou_m3),
        "n_chexlocalize_val_mask_instances": len(chex_m3_scores),
        "chex_val_json_resolved": str(chex_val_json),
        "normalize_imagenet": normalize_imagenet,
    })
    if smoke_gate is not None:
        summary["smoke_ig_completeness_gate"] = smoke_gate

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
