#!/usr/bin/env python3
"""
GAIN Comparison Evaluator & Publication Figure Generator.

Runs inference on saved 3-seed checkpoints to compute GAIN vs. Dual-Scale Guided
comparisons, lesion-size strata, Platt recalibration curves, and publication figures:

1. GAIN+SoftDice vs. Swin-T (Dual-Scale Guided) Parity & Significance (3 seeds: 42, 1337, 2025):
   - VinDr test (n=896 across 438 radiographs) ranked-pixel deletion faithfulness
     (Delta-rAOPC excess over paired random ranking, 11 steps 0%-100%, blur sigma=9 px,
     exact eval_full.py crc32(image_id:class_idx) paired random seed, fp32 parity)
     for GAIN+SoftDice (CAM_P5) and Swin-T Dual-Scale Guided (CAM_P5 + saved Coupled IG).
   - VinDr test lesion-size stratification (Tiny <1%, Small 1-2%, Medium 2-5%, Large >=5%)
     comparing Swin-T Dual-Scale Guided vs. GAIN+SoftDice on CAM_P5 mIoU, Delta-rAOPC,
     and GT-box occlusion specificity.
   - Paired image-clustered bootstrap/permutation significance tests (n=9,999 resamples)
     for Swin-T Dual-Scale Guided vs. GAIN+SoftDice on:
       * VinDr test CAM_P5 mIoU (overall, non-fixed ex-Cardiomegaly/Aorta, and 4 size bins)
       * VinDr test Delta-rAOPC
       * External CheXlocalize CAM_P5 mIoU (pixel_mask all & ex-Cardiomegaly, box2box)

2. Publication Figures (300 DPI PDF + PNG):
   - fig6_calibration_and_size_stratification_jiim.pdf/.png:
       (a) 3-seed Powered-8 reliability diagram with Uncalibrated, Temperature-Scaled,
           AND validation-only per-class Platt recalibration curves.
       (b) Lesion-size-stratified VinDr mIoU (CLS-Only vs. Dual-Scale Guided vs. Prior).
   - fig3_per_class_and_external_jiim.pdf/.png:
       (a) Per-class Powered-8 VinDr mIoU with large 84 mm-legible fonts.
       (b) External CheXlocalize pixel-mask benchmark with explicit radiologist binary IoU line.
   - fig5_qualitative_overlays_jiim.pdf/.png:
       5x5 qualitative panel with per-class labels and metric overlays.

Usage (from SwinJDX repo root):
    PYTHONPATH=src python3 scripts/eval_gain_and_figures.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from swinjdx.data.chexlocalize import CheXlocalizeDataset
from swinjdx.data.dataset import CXRDataset
from swinjdx.eval.aopc import evaluate_instance_deletion_aopc
from swinjdx.eval.attribution import (
    compute_branch_attribution_decomposition,
    extract_intrinsic_occurrence_map,
)
from swinjdx.eval.localization import (
    evaluate_instance_localization,
    miou_area_matched,
    pointing_hit_rate,
)
from swinjdx.eval.stats import cluster_paired_ci_and_pvalue
from swinjdx.models.swin_jdx import SwinJDXLite
from swinjdx.utils.config import load_class_taxonomy, load_config

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_full import fit_temperature_on_val  # noqa: E402
from eval_controls import sample_outside_mask  # noqa: E402
from make_paper_artifacts import _norm_heatmap, compute_spatial_mean_p3  # noqa: E402
from eval_calibration_and_strata import compute_ece, format_p_floor  # noqa: E402
from train_gain_baseline import GainSwinClassifier  # noqa: E402

OKABE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#6E6E6E",
    "dark": "#222222",
}

SEEDS = (42, 1337, 2025)
SIZE_BINS = [
    ("Tiny (<1%)", 0.0, 0.01),
    ("Small (1-2%)", 0.01, 0.02),
    ("Medium (2-5%)", 0.02, 0.05),
    ("Large (>=5%)", 0.05, 1.01),
]
CANONICAL_POWERED8_NAMES = {
    "Aortic enlargement",
    "Cardiomegaly",
    "Pulmonary fibrosis",
    "Pleural thickening",
    "Pleural effusion",
    "Lung Opacity",
    "Nodule/Mass",
    "Other lesion",
}


def _seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _clear_gpu_cache() -> None:
    """Trigger GC and release cached CUDA blocks after caller unbinds model refs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _first_not_none(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def _resolve_powered8_indices(tax: dict[str, Any]) -> list[int]:
    """Resolve the exact 8 powered class indices from class_taxonomy.yaml."""
    class_list = list(tax["local_classes"])
    split_meta = tax.get("vindr_train15k_consensus_box_images", {})
    if isinstance(split_meta, dict) and split_meta:
        idx = [
            i
            for i, name in enumerate(class_list)
            if bool(split_meta.get(name, {}).get("powered_10pct_split", False))
        ]
        if len(idx) == 8:
            return idx
    powered_names = set(tax.get("powered_8_classes", CANONICAL_POWERED8_NAMES))
    idx = [i for i, name in enumerate(class_list) if name in powered_names]
    if not idx:
        raise ValueError("Failed to resolve Powered-8 class indices from taxonomy.")
    return idx


def _resolve_chex_json(root: Path) -> Path:
    default_p = root / "data/raw/chexlocalize/gt_segmentations_test.json"
    if default_p.is_file():
        return default_p
    for hit in sorted((root / "data/raw/chexlocalize").rglob("gt_segmentations_test.json")):
        if hit.is_file():
            return hit
    raise FileNotFoundError("Could not locate gt_segmentations_test.json under data/raw/chexlocalize")


def _load_model(
    cfg: dict[str, Any],
    ckpt_path: Path,
    n_classes: int,
    is_gain: bool,
    device: torch.device,
) -> torch.nn.Module:
    rcfg = json.loads(json.dumps(cfg))
    rcfg["backbone"]["pretrained"] = False
    img_size = int(rcfg["backbone"]["img_size"])
    if is_gain:
        model: torch.nn.Module = GainSwinClassifier(
            backbone_name=str(rcfg["backbone"]["name"]),
            img_size=img_size,
            in_chans=int(rcfg["backbone"].get("in_chans", 1)),
            n_classes=n_classes,
            pretrained=False,
        ).to(device).eval()
    else:
        model = SwinJDXLite(rcfg, n_classes=n_classes).to(device).eval()

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


def _extract_cam_p5(
    model: torch.nn.Module,
    x: torch.Tensor,
    img_size: int,
    is_gain: bool,
) -> tuple[torch.Tensor, np.ndarray]:
    if is_gain:
        z, cam_p5 = model(x)
    else:
        out = model.forward_with_branches(x)
        z = out["z_hat"]
        cam_p5 = out["cam_p5"]
    cam_up = (
        F.interpolate(cam_p5.float(), size=(img_size, img_size), mode="bilinear", align_corners=False)[0]
        .detach()
        .cpu()
        .numpy()
    )
    return z, cam_up


def _forward_logits(model: torch.nn.Module, x: torch.Tensor, is_gain: bool) -> torch.Tensor:
    """Fast logits-only forward pass without CAM upsampling or CPU copies."""
    if is_gain:
        z, _ = model(x)
    else:
        z, _, _ = model(x)
    return z


def _predict_logits_batch(
    model: torch.nn.Module,
    batch_np: np.ndarray,
    is_gain: bool,
    device: torch.device,
) -> np.ndarray:
    """Run fp32 batched inference matching eval_full.py precision parity."""
    with torch.inference_mode():
        xt = torch.from_numpy(np.asarray(batch_np, dtype=np.float32)).to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        z = _forward_logits(model, xt, is_gain)
        return z.float().detach().cpu().numpy()


def _fit_platt_1d(z_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    """Fit 1D logistic recalibration sigmoid(a * z + b) on validation logits only."""
    z_arr = np.asarray(z_val, dtype=np.float64)
    y_arr = np.asarray(y_val, dtype=np.float64)
    uniq = np.unique(y_arr)
    if len(uniq) < 2:
        return 1.0, 0.0
    try:
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        clf.fit(z_arr.reshape(-1, 1), y_arr.astype(int))
        return float(clf.coef_[0, 0]), float(clf.intercept_[0])
    except Exception:
        from scipy.optimize import minimize

        def nll(params: np.ndarray) -> float:
            a, b = params[0], params[1]
            p = 1.0 / (1.0 + np.exp(-np.clip(a * z_arr + b, -40.0, 40.0)))
            p = np.clip(p, 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y_arr * np.log(p) + (1.0 - y_arr) * np.log(1.0 - p)))

        res = minimize(nll, x0=np.array([1.0, 0.0]), method="BFGS")
        return float(res.x[0]), float(res.x[1])


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _safe_cluster_stat(
    df: pd.DataFrame,
    col_on: str,
    col_off: str,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    if len(df) == 0 or df["image_id"].nunique() < 2:
        return {
            "delta": round(float((df[col_on] - df[col_off]).mean()), 5) if len(df) else None,
            "ci95_low": None,
            "ci95_high": None,
            "p_value": None,
            "p_formatted": "N/A",
        }
    res = cluster_paired_ci_and_pvalue(df, col_on=col_on, col_off=col_off, n_resamples=n_resamples, seed=seed)
    return {
        "delta": round(float(res["delta"]), 5),
        "ci95_low": round(float(res["ci95_low"]), 5),
        "ci95_high": round(float(res["ci95_high"]), 5),
        "p_value": round(float(res["p_value"]), 5),
        "p_formatted": format_p_floor(float(res["p_value"]), n_resamples=n_resamples),
    }


def run_gain_vs_m3_parity(
    root: Path,
    cfg: dict[str, Any],
    tax: dict[str, Any],
    device: torch.device,
    n_resamples: int = 9999,
) -> dict[str, Any]:
    t0 = time.time()
    class_list = list(tax["local_classes"])
    img_size = int(cfg["backbone"]["img_size"])
    norm_img = bool(cfg["data"].get("normalize_imagenet", True))
    base_sigma = float(
        cfg.get("xai_eval", {}).get("deletion_insertion", {}).get("baseline_blur_sigma_px", 9.0)
    )
    blur_sigma = base_sigma * (float(img_size) / 448.0)
    mask_steps = tuple(
        cfg.get("xai_eval", {})
        .get("deletion_insertion", {})
        .get("mask_steps_pct", [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    )

    ds_val = CXRDataset(
        str(root / "data/processed/val_manifest.jsonl"),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=str(root / "data/local_images"),
        normalize_imagenet=norm_img,
    )
    ds_test = CXRDataset(
        str(root / "data/processed/test_manifest.jsonl"),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=str(root / "data/local_images"),
        normalize_imagenet=norm_img,
    )

    chex_json = _resolve_chex_json(root)
    chex_roots = [
        root / "data/raw/chexpert",
        root / "data/raw/chexpert/test",
        root / "data/raw/chexpert/valid",
        root / "data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXpert",
    ]
    ds_chex_px = CheXlocalizeDataset(
        gt_seg_json_path=chex_json,
        image_roots=chex_roots,
        taxonomy=tax,
        image_size=img_size,
        frontal_only=True,
        box_to_box=False,
        normalize_imagenet=norm_img,
    )
    ds_chex_bx = CheXlocalizeDataset(
        gt_seg_json_path=chex_json,
        image_roots=chex_roots,
        taxonomy=tax,
        image_size=img_size,
        frontal_only=True,
        box_to_box=True,
        normalize_imagenet=norm_img,
    )

    vindr_rows_by_run: dict[str, pd.DataFrame] = {}
    chex_px_by_run: dict[str, pd.DataFrame] = {}
    chex_bx_by_run: dict[str, pd.DataFrame] = {}
    per_seed_summary: dict[str, Any] = {}

    run_specs = [(f"gain_s{s}", s, True) for s in SEEDS] + [(f"m3_s{s}", s, False) for s in SEEDS]

    for rid, seed, is_gain in run_specs:
        ckpt_path = root / "checkpoints" / rid / "best.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Required checkpoint not found: {ckpt_path}")

        print(f"\n[EVAL] Loading {rid} ({'GAIN+SoftDice' if is_gain else 'Swin-T Dual-Scale Guided'})...", flush=True)
        model = _load_model(cfg, ckpt_path, len(class_list), is_gain=is_gain, device=device)

        # Fit validation temperature T_val strictly on val split
        val_logits, val_y = [], []
        with torch.inference_mode():
            for i in range(len(ds_val)):
                item = ds_val[i]
                z = _forward_logits(model, torch.as_tensor(item["image"]).unsqueeze(0).to(device), is_gain)
                val_logits.append(z.float().squeeze(0).detach().cpu().numpy())
                val_y.append(np.asarray(item["multi_hot"], dtype=np.float64))
        t_val = float(fit_temperature_on_val(np.asarray(val_logits), np.asarray(val_y)))
        print(f"  [{rid}] val T_val = {t_val:.4f}", flush=True)

        # 1A. VinDr Test: CAM_P5 mIoU, HR, Deletion Delta-rAOPC, and GT-box Occlusion Specificity
        v_rows: list[dict[str, Any]] = []
        rng_occ = np.random.default_rng(42)

        def _pred_fn(batch_np: np.ndarray, _m: torch.nn.Module = model, _g: bool = is_gain) -> np.ndarray:
            return _predict_logits_batch(_m, batch_np, is_gain=_g, device=device)

        n_pos_imgs = 0
        for i in range(len(ds_test)):
            item = ds_test[i]
            has_box = item["has_box"].numpy() if hasattr(item["has_box"], "numpy") else np.asarray(item["has_box"])
            pos = np.where(has_box > 0.5)[0]
            if len(pos) == 0:
                continue
            n_pos_imgs += 1
            if n_pos_imgs % 100 == 0 or n_pos_imgs == 1:
                print(f"  [{rid}] VinDr positive image {n_pos_imgs} (elapsed {time.time()-t0:.1f}s)", flush=True)

            img_id = str(item["image_id"])
            img_t = torch.as_tensor(item["image"])
            x = img_t.unsqueeze(0).to(device)
            img_2d = img_t[0].detach().cpu().numpy()
            fill_val = float(x.mean().item())
            bm = item["box_mask"].numpy() if hasattr(item["box_mask"], "numpy") else np.asarray(item["box_mask"])

            with torch.inference_mode():
                z0_all, cam_up = _extract_cam_p5(model, x, img_size, is_gain)
                p0_all = torch.sigmoid(z0_all)

            for c in pos:
                c = int(c)
                gt_mask = bm[c]
                gt_bool = gt_mask > 0.5
                area_frac = float(gt_bool.mean())

                loc = evaluate_instance_localization(cam_up[c], gt_mask)
                # Exact eval_full.py paired per-instance seed for random deletion control
                paired_seed = zlib.crc32(f"{img_id}:{c}".encode("utf-8")) & 0xFFFFFFFF
                aopc = evaluate_instance_deletion_aopc(
                    image_2d=img_2d,
                    heatmap_2d=cam_up[c],
                    predict_logits_fn=_pred_fn,
                    class_idx=c,
                    temperature_val=t_val,
                    blur_sigma_px=blur_sigma,
                    mask_steps_pct=mask_steps,
                    seed=paired_seed,
                )

                # Paired GT-box vs. area-matched outside occlusion specificity
                out_m = sample_outside_mask(gt_mask, rng_occ)
                x_in = x.clone()
                x_in[0, 0, torch.from_numpy(gt_bool).to(device)] = fill_val
                x_out = x.clone()
                x_out[0, 0, torch.from_numpy(out_m).to(device)] = fill_val
                with torch.inference_mode():
                    z_in = _forward_logits(model, x_in, is_gain)
                    z_out = _forward_logits(model, x_out, is_gain)
                p0 = float(p0_all[0, c].item())
                p_in = float(torch.sigmoid(z_in[0, c]).item())
                p_out = float(torch.sigmoid(z_out[0, c]).item())
                occ_spec = (p0 - p_in) - (p0 - p_out)

                v_rows.append({
                    "image_id": img_id,
                    "class_idx": c,
                    "class_name": class_list[c],
                    "relative_box_area": area_frac,
                    "cam_p5_miou": float(loc["miou_area_matched"]),
                    "cam_p5_hr": float(loc["pointing_hit_rate"]),
                    "cam_p5_delta_raopc": float(aopc["delta_raopc_excess"]),
                    "cam_p5_delta_aopc_logit": float(aopc["delta_aopc_logit_excess"]),
                    "occ_spec": float(occ_spec),
                })

        df_v = pd.DataFrame(v_rows)
        vindr_rows_by_run[rid] = df_v

        # 1B. External CheXlocalize (pixel_mask and box2box)
        for ds_c, store in (
            (ds_chex_px, chex_px_by_run),
            (ds_chex_bx, chex_bx_by_run),
        ):
            c_rows: list[dict[str, Any]] = []
            with torch.inference_mode():
                for i in range(len(ds_c)):
                    item = ds_c[i]
                    hm = np.asarray(item["has_mask"])
                    pos = np.where(hm > 0.5)[0]
                    if len(pos) == 0:
                        continue
                    x = torch.as_tensor(item["image"]).unsqueeze(0).to(device)
                    _, cam_up = _extract_cam_p5(model, x, img_size, is_gain)
                    gm = np.asarray(item["gt_mask"])
                    for c in pos:
                        c = int(c)
                        loc = evaluate_instance_localization(cam_up[c], gm[c])
                        c_rows.append({
                            "image_id": str(item["image_id"]),
                            "class_idx": c,
                            "class_name": class_list[c],
                            "cam_p5_miou": float(loc["miou_area_matched"]),
                            "cam_p5_hr": float(loc["pointing_hit_rate"]),
                        })
            store[rid] = pd.DataFrame(c_rows)

        per_seed_summary[rid] = {
            "t_val": round(t_val, 5),
            "vindr_cam_p5_miou": round(float(df_v["cam_p5_miou"].mean()), 5) if len(df_v) else None,
            "vindr_cam_p5_hr": round(float(df_v["cam_p5_hr"].mean()), 5) if len(df_v) else None,
            "vindr_cam_p5_delta_raopc": round(float(df_v["cam_p5_delta_raopc"].mean()), 5) if len(df_v) else None,
            "vindr_occ_spec": round(float(df_v["occ_spec"].mean()), 5) if len(df_v) else None,
            "chex_pixel_cam_p5_miou": round(float(chex_px_by_run[rid]["cam_p5_miou"].mean()), 5) if len(chex_px_by_run[rid]) else None,
            "chex_pixel_cam_p5_hr": round(float(chex_px_by_run[rid]["cam_p5_hr"].mean()), 5) if len(chex_px_by_run[rid]) else None,
            "chex_box2box_cam_p5_miou": round(float(chex_bx_by_run[rid]["cam_p5_miou"].mean()), 5) if len(chex_bx_by_run[rid]) else None,
        }
        print(
            f"  [DONE {rid}] VinDr CAM_P5 mIoU={per_seed_summary[rid]['vindr_cam_p5_miou']} | "
            f"Delta-rAOPC={per_seed_summary[rid]['vindr_cam_p5_delta_raopc']} | "
            f"OccSpec={per_seed_summary[rid]['vindr_occ_spec']} | "
            f"CheX px={per_seed_summary[rid]['chex_pixel_cam_p5_miou']}",
            flush=True,
        )
        del _pred_fn, model
        _clear_gpu_cache()

    # Merge 3-seed instance means on (image_id, class_idx) for paired cluster bootstrap/permutation tests
    def _pool_3seed(store: dict[str, pd.DataFrame], prefix: str, cols: list[str]) -> pd.DataFrame:
        keys = ["image_id", "class_idx"]
        s0 = SEEDS[0]
        meta_cols = [c for c in ["class_name", "relative_box_area"] if c in store[f"{prefix}_s{s0}"].columns]
        merged = store[f"{prefix}_s{s0}"][keys + meta_cols + cols].rename(
            columns={c: f"{c}__s{s0}" for c in cols}
        )
        for s in SEEDS[1:]:
            nxt = store[f"{prefix}_s{s}"][keys + cols].rename(columns={c: f"{c}__s{s}" for c in cols})
            merged = merged.merge(nxt, on=keys, how="inner")
        for c in cols:
            merged[f"{prefix}_{c}"] = merged[[f"{c}__s{s}" for s in SEEDS]].mean(axis=1)
        return merged[keys + meta_cols + [f"{prefix}_{c}" for c in cols]]

    v_cols = ["cam_p5_miou", "cam_p5_hr", "cam_p5_delta_raopc", "cam_p5_delta_aopc_logit", "occ_spec"]
    v_gain = _pool_3seed(vindr_rows_by_run, "gain", v_cols)
    v_m3 = _pool_3seed(vindr_rows_by_run, "m3", v_cols)
    v_merged = v_m3.merge(
        v_gain[["image_id", "class_idx"] + [f"gain_{c}" for c in v_cols]],
        on=["image_id", "class_idx"],
        how="inner",
    )

    # Attach saved M3 Coupled-IG Delta-rAOPC (3-seed mean) from results/per_image_loc_scores_m3_s*_test_manifest.csv
    m3_ig_raopc_list = []
    for s in SEEDS:
        p_csv = root / f"results/per_image_loc_scores_m3_s{s}_test_manifest.csv"
        if p_csv.is_file():
            df_s = pd.read_csv(p_csv)[["image_id", "class_idx", "delta_raopc_excess"]].rename(
                columns={"delta_raopc_excess": f"m3_ig_raopc_s{s}"}
            )
            m3_ig_raopc_list.append(df_s)
    if len(m3_ig_raopc_list) == len(SEEDS):
        ig_df = m3_ig_raopc_list[0]
        for nxt in m3_ig_raopc_list[1:]:
            ig_df = ig_df.merge(nxt, on=["image_id", "class_idx"], how="inner")
        ig_df["m3_coupled_ig_delta_raopc"] = ig_df[[f"m3_ig_raopc_s{s}" for s in SEEDS]].mean(axis=1)
        v_merged = v_merged.merge(
            ig_df[["image_id", "class_idx", "m3_coupled_ig_delta_raopc"]],
            on=["image_id", "class_idx"],
            how="left",
        )

    (root / "results").mkdir(parents=True, exist_ok=True)
    v_merged.to_csv(root / "results/jiim_polish_gain_vs_m3_vindr.csv", index=False)

    print(f"\n[STATS] Running image-clustered paired bootstrap/permutation tests (n={n_resamples})...", flush=True)
    v_non_fixed = v_merged[~v_merged["class_name"].isin(["Cardiomegaly", "Aortic enlargement"])].copy()

    vindr_paired = {
        "all_n896": {
            "n_instances": int(len(v_merged)),
            "n_clusters": int(v_merged["image_id"].nunique()),
            "m3_cam_p5_miou": round(float(v_merged["m3_cam_p5_miou"].mean()), 5) if len(v_merged) else None,
            "gain_cam_p5_miou": round(float(v_merged["gain_cam_p5_miou"].mean()), 5) if len(v_merged) else None,
            "cam_p5_miou_m3_minus_gain": _safe_cluster_stat(v_merged, "m3_cam_p5_miou", "gain_cam_p5_miou", n_resamples, 101),
            "m3_cam_p5_delta_raopc": round(float(v_merged["m3_cam_p5_delta_raopc"].mean()), 5) if len(v_merged) else None,
            "gain_cam_p5_delta_raopc": round(float(v_merged["gain_cam_p5_delta_raopc"].mean()), 5) if len(v_merged) else None,
            "cam_p5_delta_raopc_m3_minus_gain": _safe_cluster_stat(
                v_merged, "m3_cam_p5_delta_raopc", "gain_cam_p5_delta_raopc", n_resamples, 102
            ),
            "m3_occ_spec": round(float(v_merged["m3_occ_spec"].mean()), 5) if len(v_merged) else None,
            "gain_occ_spec": round(float(v_merged["gain_occ_spec"].mean()), 5) if len(v_merged) else None,
            "occ_spec_m3_minus_gain": _safe_cluster_stat(v_merged, "m3_occ_spec", "gain_occ_spec", n_resamples, 103),
        },
        "non_fixed_ex_cardio_aorta": {
            "n_instances": int(len(v_non_fixed)),
            "n_clusters": int(v_non_fixed["image_id"].nunique()),
            "m3_cam_p5_miou": round(float(v_non_fixed["m3_cam_p5_miou"].mean()), 5) if len(v_non_fixed) else None,
            "gain_cam_p5_miou": round(float(v_non_fixed["gain_cam_p5_miou"].mean()), 5) if len(v_non_fixed) else None,
            "cam_p5_miou_m3_minus_gain": _safe_cluster_stat(
                v_non_fixed, "m3_cam_p5_miou", "gain_cam_p5_miou", n_resamples, 104
            ),
            "m3_cam_p5_delta_raopc": round(float(v_non_fixed["m3_cam_p5_delta_raopc"].mean()), 5) if len(v_non_fixed) else None,
            "gain_cam_p5_delta_raopc": round(float(v_non_fixed["gain_cam_p5_delta_raopc"].mean()), 5) if len(v_non_fixed) else None,
            "cam_p5_delta_raopc_m3_minus_gain": _safe_cluster_stat(
                v_non_fixed, "m3_cam_p5_delta_raopc", "gain_cam_p5_delta_raopc", n_resamples, 105
            ),
        },
    }

    if "m3_coupled_ig_delta_raopc" in v_merged.columns and v_merged["m3_coupled_ig_delta_raopc"].notna().all() and len(v_merged):
        vindr_paired["all_n896"]["m3_coupled_ig_delta_raopc"] = round(
            float(v_merged["m3_coupled_ig_delta_raopc"].mean()), 5
        )
        vindr_paired["all_n896"]["m3_coupled_ig_vs_gain_cam_p5_delta_raopc"] = _safe_cluster_stat(
            v_merged, "m3_coupled_ig_delta_raopc", "gain_cam_p5_delta_raopc", n_resamples, 106
        )

    size_strata_gain_vs_m3: list[dict[str, Any]] = []
    for idx_b, (label, lo, hi) in enumerate(SIZE_BINS):
        sub = v_merged[(v_merged["relative_box_area"] >= lo) & (v_merged["relative_box_area"] < hi)].copy()
        size_strata_gain_vs_m3.append({
            "size_bin": label,
            "n_instances": int(len(sub)),
            "n_clusters": int(sub["image_id"].nunique()) if len(sub) else 0,
            "m3_cam_p5_miou": round(float(sub["m3_cam_p5_miou"].mean()), 4) if len(sub) else None,
            "gain_cam_p5_miou": round(float(sub["gain_cam_p5_miou"].mean()), 4) if len(sub) else None,
            "cam_p5_miou_m3_minus_gain": _safe_cluster_stat(sub, "m3_cam_p5_miou", "gain_cam_p5_miou", n_resamples, 200 + idx_b),
            "m3_cam_p5_delta_raopc": round(float(sub["m3_cam_p5_delta_raopc"].mean()), 4) if len(sub) else None,
            "gain_cam_p5_delta_raopc": round(float(sub["gain_cam_p5_delta_raopc"].mean()), 4) if len(sub) else None,
            "cam_p5_delta_raopc_m3_minus_gain": _safe_cluster_stat(
                sub, "m3_cam_p5_delta_raopc", "gain_cam_p5_delta_raopc", n_resamples, 210 + idx_b
            ),
            "m3_occ_spec": round(float(sub["m3_occ_spec"].mean()), 4) if len(sub) else None,
            "gain_occ_spec": round(float(sub["gain_occ_spec"].mean()), 4) if len(sub) else None,
            "occ_spec_m3_minus_gain": _safe_cluster_stat(sub, "m3_occ_spec", "gain_occ_spec", n_resamples, 220 + idx_b),
        })

    c_cols = ["cam_p5_miou", "cam_p5_hr"]
    c_px = _pool_3seed(chex_px_by_run, "m3", c_cols).merge(
        _pool_3seed(chex_px_by_run, "gain", c_cols)[["image_id", "class_idx", "gain_cam_p5_miou", "gain_cam_p5_hr"]],
        on=["image_id", "class_idx"],
        how="inner",
    )
    c_px_exc = c_px[c_px["class_name"] != "Cardiomegaly"].copy()
    c_bx = _pool_3seed(chex_bx_by_run, "m3", c_cols).merge(
        _pool_3seed(chex_bx_by_run, "gain", c_cols)[["image_id", "class_idx", "gain_cam_p5_miou", "gain_cam_p5_hr"]],
        on=["image_id", "class_idx"],
        how="inner",
    )

    chex_paired = {
        "pixel_mask_all": {
            "n_instances": int(len(c_px)),
            "n_clusters": int(c_px["image_id"].nunique()),
            "m3_cam_p5_miou": round(float(c_px["m3_cam_p5_miou"].mean()), 5) if len(c_px) else None,
            "gain_cam_p5_miou": round(float(c_px["gain_cam_p5_miou"].mean()), 5) if len(c_px) else None,
            "cam_p5_miou_m3_minus_gain": _safe_cluster_stat(c_px, "m3_cam_p5_miou", "gain_cam_p5_miou", n_resamples, 301),
            "m3_cam_p5_hr": round(float(c_px["m3_cam_p5_hr"].mean()), 5) if len(c_px) else None,
            "gain_cam_p5_hr": round(float(c_px["gain_cam_p5_hr"].mean()), 5) if len(c_px) else None,
            "cam_p5_hr_m3_minus_gain": _safe_cluster_stat(c_px, "m3_cam_p5_hr", "gain_cam_p5_hr", n_resamples, 302),
        },
        "pixel_mask_ex_cardiomegaly": {
            "n_instances": int(len(c_px_exc)),
            "n_clusters": int(c_px_exc["image_id"].nunique()),
            "m3_cam_p5_miou": round(float(c_px_exc["m3_cam_p5_miou"].mean()), 5) if len(c_px_exc) else None,
            "gain_cam_p5_miou": round(float(c_px_exc["gain_cam_p5_miou"].mean()), 5) if len(c_px_exc) else None,
            "cam_p5_miou_m3_minus_gain": _safe_cluster_stat(
                c_px_exc, "m3_cam_p5_miou", "gain_cam_p5_miou", n_resamples, 303
            ),
        },
        "box2box_all": {
            "n_instances": int(len(c_bx)),
            "n_clusters": int(c_bx["image_id"].nunique()),
            "m3_cam_p5_miou": round(float(c_bx["m3_cam_p5_miou"].mean()), 5) if len(c_bx) else None,
            "gain_cam_p5_miou": round(float(c_bx["gain_cam_p5_miou"].mean()), 5) if len(c_bx) else None,
            "cam_p5_miou_m3_minus_gain": _safe_cluster_stat(c_bx, "m3_cam_p5_miou", "gain_cam_p5_miou", n_resamples, 304),
        },
    }

    summary = {
        "n_resamples": n_resamples,
        "per_seed": per_seed_summary,
        "vindr_paired_m3_vs_gain": vindr_paired,
        "vindr_size_strata_m3_vs_gain": size_strata_gain_vs_m3,
        "chexlocalize_paired_m3_vs_gain": chex_paired,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_json = root / "results/jiim_polish_gain_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_json}", flush=True)
    return summary


def compute_platt_reliability_3seed(
    root: Path,
    cfg: dict[str, Any],
    tax: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Fit validation-only per-class Platt recalibration across 3 Swin-T Guided seeds and collect test reliability bins."""
    class_list = list(tax["local_classes"])
    powered8_idx = _resolve_powered8_indices(tax)
    img_size = int(cfg["backbone"]["img_size"])
    norm_img = bool(cfg["data"].get("normalize_imagenet", True))

    ds_val = CXRDataset(
        str(root / "data/processed/val_manifest.jsonl"),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=str(root / "data/local_images"),
        normalize_imagenet=norm_img,
    )
    ds_test = CXRDataset(
        str(root / "data/processed/test_manifest.jsonl"),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=str(root / "data/local_images"),
        normalize_imagenet=norm_img,
    )

    all_y_true, all_p_raw, all_p_temp, all_p_platt = [], [], [], []
    macro_ece_raw, macro_ece_temp, macro_ece_platt = [], [], []
    t_vals = []

    for s in SEEDS:
        rid = f"m3_s{s}"
        ckpt = root / "checkpoints" / rid / "best.pt"
        model = _load_model(cfg, ckpt, len(class_list), is_gain=False, device=device)

        z_val_list, y_val_list = [], []
        with torch.inference_mode():
            for i in range(len(ds_val)):
                item = ds_val[i]
                z, _, _ = model(torch.as_tensor(item["image"]).unsqueeze(0).to(device))
                z_val_list.append(z.float().squeeze(0).detach().cpu().numpy())
                y_val_list.append(np.asarray(item["multi_hot"], dtype=np.float64))
        z_val = np.asarray(z_val_list, dtype=np.float64)
        y_val = np.asarray(y_val_list, dtype=np.float64)

        t_val = float(fit_temperature_on_val(z_val, y_val))
        t_vals.append(t_val)

        platt_params = {c: _fit_platt_1d(z_val[:, c], y_val[:, c]) for c in powered8_idx}

        z_test_list, y_test_list = [], []
        with torch.inference_mode():
            for i in range(len(ds_test)):
                item = ds_test[i]
                z, _, _ = model(torch.as_tensor(item["image"]).unsqueeze(0).to(device))
                z_test_list.append(z.float().squeeze(0).detach().cpu().numpy())
                y_test_list.append(np.asarray(item["multi_hot"], dtype=np.float64))
        z_test = np.asarray(z_test_list, dtype=np.float64)
        y_test = np.asarray(y_test_list, dtype=np.float64)

        p_raw = _sigmoid_np(z_test)
        p_temp = _sigmoid_np(z_test / t_val)
        p_platt = np.zeros_like(p_raw)
        for c in powered8_idx:
            a, b = platt_params[c]
            p_platt[:, c] = _sigmoid_np(a * z_test[:, c] + b)

        ece_r_c, ece_t_c, ece_p_c = [], [], []
        for c in powered8_idx:
            er, _ = compute_ece(y_test[:, c], p_raw[:, c], n_bins=10)
            et, _ = compute_ece(y_test[:, c], p_temp[:, c], n_bins=10)
            ep, _ = compute_ece(y_test[:, c], p_platt[:, c], n_bins=10)
            ece_r_c.append(er)
            ece_t_c.append(et)
            ece_p_c.append(ep)
        macro_ece_raw.append(float(np.mean(ece_r_c)))
        macro_ece_temp.append(float(np.mean(ece_t_c)))
        macro_ece_platt.append(float(np.mean(ece_p_c)))

        all_y_true.append(y_test[:, powered8_idx].ravel())
        all_p_raw.append(p_raw[:, powered8_idx].ravel())
        all_p_temp.append(p_temp[:, powered8_idx].ravel())
        all_p_platt.append(p_platt[:, powered8_idx].ravel())
        print(
            f"  [PLATT {rid}] Powered-8 (n={len(powered8_idx)}) macro ECE: uncal={macro_ece_raw[-1]:.4f}, "
            f"temp(T={t_val:.3f})={macro_ece_temp[-1]:.4f}, platt={macro_ece_platt[-1]:.4f}",
            flush=True,
        )
        del model
        _clear_gpu_cache()

    yt_pool = np.concatenate(all_y_true)
    _, bins_raw = compute_ece(yt_pool, np.concatenate(all_p_raw), n_bins=10)
    _, bins_temp = compute_ece(yt_pool, np.concatenate(all_p_temp), n_bins=10)
    _, bins_platt = compute_ece(yt_pool, np.concatenate(all_p_platt), n_bins=10)

    return {
        "powered8_indices": powered8_idx,
        "mean_t_val": round(float(np.mean(t_vals)), 4),
        "macro_ece_uncal_3s": round(float(np.mean(macro_ece_raw)), 5),
        "macro_ece_temp_3s": round(float(np.mean(macro_ece_temp)), 5),
        "macro_ece_platt_3s": round(float(np.mean(macro_ece_platt)), 5),
        "bins_uncal": bins_raw,
        "bins_temp": bins_temp,
        "bins_platt": bins_platt,
    }


def _set_jiim_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11.0,
        "axes.labelsize": 11.5,
        "axes.titlesize": 12.0,
        "xtick.labelsize": 10.2,
        "ytick.labelsize": 10.2,
        "legend.fontsize": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_fig6_jiim(
    platt_rel: dict[str, Any],
    size_rows: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    """Regenerate Fig. 6 with Uncalibrated + Temp-Scaled + Validation-Only Platt curves and 84 mm legibility."""
    _set_jiim_rcparams()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))

    b_uncal = [r for r in platt_rel["bins_uncal"] if r["count"] > 0]
    b_temp = [r for r in platt_rel["bins_temp"] if r["count"] > 0]
    b_platt = [r for r in platt_rel["bins_platt"] if r["count"] > 0]

    ax1.plot([0, 1], [0, 1], ":", color="#222222", linewidth=1.6, label="Perfect calibration")
    ax1.plot(
        [r["mean_pred"] for r in b_uncal],
        [r["emp_rate"] for r in b_uncal],
        "o--",
        color=OKABE["grey"],
        linewidth=2.0,
        markersize=6.2,
        label=f"Uncalibrated (ECE={platt_rel['macro_ece_uncal_3s']:.4f})",
    )
    ax1.plot(
        [r["mean_pred"] for r in b_temp],
        [r["emp_rate"] for r in b_temp],
        "s-.",
        color=OKABE["orange"],
        linewidth=2.1,
        markersize=6.2,
        label=f"Temp-scaled (ECE={platt_rel['macro_ece_temp_3s']:.4f})",
    )
    ax1.plot(
        [r["mean_pred"] for r in b_platt],
        [r["emp_rate"] for r in b_platt],
        "D-",
        color=OKABE["blue"],
        linewidth=2.5,
        markersize=6.6,
        label=f"Platt recalibrated (ECE={platt_rel['macro_ece_platt_3s']:.4f})",
    )
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Mean Predicted Probability (Powered-8, VinDr Test)")
    ax1.set_ylabel("Empirical Positive Rate")
    ax1.text(-0.14, 1.04, "(a)", transform=ax1.transAxes, fontsize=13.5, fontweight="bold", va="bottom")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95)
    ax1.grid(True, linestyle=":", alpha=0.45)

    x = np.arange(len(size_rows))
    w = 0.26
    m2_v = [r["m2_coupled_miou"] for r in size_rows]
    m3_v = [r["m3_coupled_miou"] for r in size_rows]
    pr_v = [r["prior_miou"] for r in size_rows]

    ax2.bar(x - w, m2_v, width=w, color="#999999", label="CLS-Only Baseline (Coupled IG)")
    ax2.bar(x, m3_v, width=w, color=OKABE["blue"], label="Dual-Scale Guided (Coupled IG)")
    ax2.bar(x + w, pr_v, width=w, color=OKABE["orange"], label="Static Class-Mean Prior")

    for i in range(len(size_rows)):
        ax2.text(x[i] - w, m2_v[i] + 0.012, f"{m2_v[i]:.2f}", ha="center", va="bottom", fontsize=9.2)
        ax2.text(x[i], m3_v[i] + 0.012, f"{m3_v[i]:.2f}", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=OKABE["blue"])
        ax2.text(x[i] + w, pr_v[i] + 0.012, f"{pr_v[i]:.2f}", ha="center", va="bottom", fontsize=9.2, color=OKABE["orange"])

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{r['size_bin'].replace('>=', chr(8805))}\n(n={r['n_instances']})" for r in size_rows])
    ax2.set_ylim(0.0, 0.56)
    ax2.set_ylabel("Mean Area-Matched mIoU (VinDr Test)")
    ax2.text(-0.14, 1.04, "(b)", transform=ax2.transAxes, fontsize=13.5, fontweight="bold", va="bottom")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig6_calibration_and_size_stratification_jiim.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[FIG] Saved fig6_calibration_and_size_stratification_jiim.pdf/.png", flush=True)


def plot_fig3_jiim(root: Path, fig_dir: Path, gain_summary: dict[str, Any] | None = None) -> None:
    """Regenerate Fig. 3 (per-class Powered-8 + external CheXlocalize) with 84 mm-legible fonts and clean names."""
    _set_jiim_rcparams()
    results_dir = root / "results"
    per_class_df = pd.read_csv(results_dir / "per_class_summary.csv")
    table3_df = pd.read_csv(results_dir / "table3_m7_chexlocalize.csv")
    ctrl_summary = json.loads((results_dir / "control_summary.json").read_text(encoding="utf-8"))

    p8 = per_class_df[(per_class_df["dataset"] == "vindr_test") & (per_class_df["powered8"])].copy()
    p8 = p8.sort_values("m3_coupled_miou", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.0, 1.32]})

    y = np.arange(len(p8))
    h = 0.37
    ax1.barh(y - h / 2, p8["m2_coupled_miou"], height=h, color="#999999", label="CLS-Only Baseline")
    ax1.barh(y + h / 2, p8["m3_coupled_miou"], height=h, color=OKABE["blue"], label="Dual-Scale Guided")
    for yi, (_, r) in enumerate(p8.iterrows()):
        ax1.text(r["m3_coupled_miou"] + 0.008, yi + h / 2, f"{r['m3_coupled_miou']:.3f}", va="center", fontsize=9.2, color=OKABE["blue"], fontweight="bold")
        ax1.text(r["m2_coupled_miou"] + 0.008, yi - h / 2, f"{r['m2_coupled_miou']:.3f}", va="center", fontsize=9.0, color="#444444")

    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r['class_name']} (n={int(r['n_instances'])})" for _, r in p8.iterrows()], fontsize=10.2)
    ax1.set_xlim(0, 0.52)
    ax1.set_xlabel("Area-Matched Coupled Layer-IG mIoU (VinDr Test)")
    ax1.text(-0.22, 1.03, "(a)", transform=ax1.transAxes, fontsize=13.5, fontweight="bold", va="bottom")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    t3p = table3_df[table3_df["mode"] == "pixel_mask"]
    m2_sw = t3p[t3p["run_id"].isin(["m2_s42", "m2_s1337", "m2_s2025"])]
    m3_sw = t3p[t3p["run_id"].isin(["m3_s42", "m3_s1337", "m3_s2025"])]
    m3_cn = t3p[t3p["run_id"].isin(["m3_cnn_s42", "m3_cnn_s1337", "m3_cnn_s2025"])]
    xrv_p = ctrl_summary["xrv_baseline"]["pixel_mask"]
    pr_p = ctrl_summary["spatial_priors"]["chexlocalize_pixel__class_mean"]
    hb = ctrl_summary["human_benchmark"]
    cam_par = ctrl_summary.get("cam_p5_parity", {})
    yolo_p = ctrl_summary.get("yolo_baseline", {}).get("chexlocalize_pixel_mask", {})

    # Prefer freshly computed CAM_P5 parity from gain_summary using explicit is-not-None checks
    chex_gs = (gain_summary or {}).get("chexlocalize_paired_m3_vs_gain", {}).get("pixel_mask_all", {})
    m3_cam_miou = _first_not_none(
        chex_gs.get("m3_cam_p5_miou"),
        cam_par.get("m3", {}).get("chex_pixel_cam_p5_miou_mean"),
        float(m3_sw["mean_mc_miou_area"].mean()),
    )
    m3_cam_hr = _first_not_none(
        chex_gs.get("m3_cam_p5_hr"),
        cam_par.get("m3", {}).get("chex_pixel_cam_p5_hr_mean"),
        float("nan"),
    )
    gain_cam_miou = _first_not_none(
        chex_gs.get("gain_cam_p5_miou"),
        cam_par.get("gain", {}).get("chex_pixel_cam_p5_miou_mean"),
        ctrl_summary.get("gain_baseline", {}).get("aggregate", {}).get("chex_pixel_miou_mean"),
        float("nan"),
    )
    gain_cam_hr = _first_not_none(
        chex_gs.get("gain_cam_p5_hr"),
        cam_par.get("gain", {}).get("chex_pixel_cam_p5_hr_mean"),
        ctrl_summary.get("gain_baseline", {}).get("aggregate", {}).get("chex_pixel_hr_mean"),
        float("nan"),
    )

    methods = [
        ("CLS-Only\nSwin-T (IG)", float(m2_sw["mean_coupled_miou_area"].mean()), float(m2_sw["mean_coupled_pointing_hr"].mean())),
        ("Guided\nSwin-T (IG)", float(m3_sw["mean_coupled_miou_area"].mean()), float(m3_sw["mean_coupled_pointing_hr"].mean())),
        ("Guided\nConvNeXt (IG)", float(m3_cn["mean_coupled_miou_area"].mean()), float(m3_cn["mean_coupled_pointing_hr"].mean())),
        ("Guided\nSwin-T (CAM_P5)", float(m3_cam_miou), float(m3_cam_hr)),
        ("GAIN+SoftDice\n(CAM_P5)", float(gain_cam_miou), float(gain_cam_hr)),
        ("YOLOv8s\n(Center-Peak)", float(yolo_p.get("mean_miou_area", np.nan)), float(yolo_p.get("mean_pointing_hr", np.nan))),
        ("XRV DenseNet\n(Grad-CAM)*", float(xrv_p["mean_miou_area"]), float(xrv_p["mean_pointing_hr"])),
        ("Static Box\nPrior", float(pr_p["mean_miou_area"]), float(pr_p["mean_pointing_hr"])),
    ]

    x = np.arange(len(methods))
    w = 0.36
    mious = [m[1] for m in methods]
    hrs = [0.0 if np.isnan(m[2]) else m[2] for m in methods]

    ax2.bar(x - w / 2, mious, width=w, color=OKABE["blue"], label="Area-Matched mIoU")
    b2 = ax2.bar(x + w / 2, hrs, width=w, color=OKABE["orange"], label="Pointing Hit Rate")
    for idx, val in enumerate(mious):
        if np.isfinite(val):
            ax2.text(x[idx] - w / 2, val + 0.014, f"{val:.3f}", ha="center", va="bottom", fontsize=8.4, color=OKABE["blue"], fontweight="bold")
    for idx, val in enumerate(hrs):
        if np.isnan(methods[idx][2]):
            b2[idx].set_visible(False)
            continue
        ax2.text(x[idx] + w / 2, val + 0.014, f"{val:.3f}", ha="center", va="bottom", fontsize=8.4, color=OKABE["orange"])

    ax2.axhline(
        float(hb["overall_mean_pixel_iou"]),
        color=OKABE["blue"],
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        label=f"Radiologist Binary IoU ({hb['overall_mean_pixel_iou']:.3f}, unassisted)",
    )
    ax2.axhline(
        float(hb["overall_mean_pointing_hr"]),
        color=OKABE["orange"],
        linestyle=":",
        linewidth=1.7,
        alpha=0.9,
        label=f"Radiologist EDT Hit Rate ({hb['overall_mean_pointing_hr']:.3f})",
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in methods], fontsize=9.0, rotation=20, ha="right")
    ax2.set_ylim(0, 0.92)
    ax2.set_ylabel("CheXlocalize Test Score (Pixel Mask, n=725)")
    ax2.text(-0.12, 1.03, "(b)", transform=ax2.transAxes, fontsize=13.5, fontweight="bold", va="bottom")
    ax2.legend(loc="upper left", ncol=2, fontsize=8.6, frameon=True, framealpha=0.95)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig3_per_class_and_external_jiim.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[FIG] Saved fig3_per_class_and_external_jiim.pdf/.png", flush=True)


def plot_fig5_qualitative_jiim(
    root: Path,
    cfg: dict[str, Any],
    tax: dict[str, Any],
    fig_dir: Path,
    device: torch.device,
) -> None:
    """Regenerate Fig. 5 qualitative overlays with clean academic labels, corrected Row 5 tag, and large legible text."""
    _set_jiim_rcparams()
    results_dir = root / "results"
    class_list = list(tax["local_classes"])
    img_size = int(cfg["backbone"]["img_size"])
    norm_img = bool(cfg.get("data", {}).get("normalize_imagenet", True))

    m2_v = pd.read_csv(results_dir / "per_image_loc_scores_m2_s42_test_manifest.csv")
    m3_v = pd.read_csv(results_dir / "per_image_loc_scores_m3_s42_test_manifest.csv")
    v_join = m3_v.merge(m2_v[["image_id", "class_idx", "coupled_miou_area"]], on=["image_id", "class_idx"], suffixes=("_m3", "_m2"))
    v_join["gain"] = v_join["coupled_miou_area_m3"] - v_join["coupled_miou_area_m2"]

    row1_cand = v_join[
        (v_join["relative_box_area"] >= 0.03)
        & (v_join["relative_box_area"] <= 0.22)
        & (v_join["coupled_miou_area_m3"] >= 0.38)
        & (v_join["class_name"].isin(["Cardiomegaly", "Pleural effusion", "Aortic enlargement"]))
    ].sort_values("gain", ascending=False).iloc[0]

    row2_cand = v_join[
        (v_join["relative_box_area"] >= 0.015)
        & (v_join["relative_box_area"] <= 0.12)
        & (v_join["coupled_miou_area_m3"] >= 0.30)
        & (v_join["class_name"].isin(["Lung Opacity", "Consolidation", "Pulmonary fibrosis", "Nodule/Mass"]))
    ].sort_values("gain", ascending=False).iloc[0]

    m3b_v = pd.read_csv(results_dir / "per_image_loc_scores_m3b_cardio_s42_test_manifest.csv")
    hb_join = m3b_v.merge(m2_v[["image_id", "class_idx", "coupled_miou_area"]], on=["image_id", "class_idx"], suffixes=("_m3b", "_m2"))
    hb_join["gain"] = hb_join["coupled_miou_area_m3b"] - hb_join["coupled_miou_area_m2"]
    row3_cand = hb_join[hb_join["class_name"] == "Cardiomegaly"].sort_values("gain", ascending=False).iloc[0]

    m2_c = pd.read_csv(results_dir / "per_image_m7_scores_m2_s42_pixel_mask.csv")
    m3_c = pd.read_csv(results_dir / "per_image_m7_scores_m3_s42_pixel_mask.csv")
    c_join = m3_c.merge(m2_c[["image_id", "class_idx", "coupled_miou_area"]], on=["image_id", "class_idx"], suffixes=("_m3", "_m2"))
    c_join["gain"] = c_join["coupled_miou_area_m3"] - c_join["coupled_miou_area_m2"]
    row4_cand = c_join[(c_join["coupled_miou_area_m3"] >= 0.35) & (c_join["relative_box_area"] >= 0.03)].sort_values("gain", ascending=False).iloc[0]

    worst30 = pd.read_csv(results_dir / "error_analysis_worst30.csv")
    row5_cand = worst30[worst30["relative_box_area"] >= 0.004].iloc[0]
    row5_tag = f"Failure Case\n({row5_cand['class_name']})"

    vindr_ds = CXRDataset(
        str(root / "data/processed/test_manifest.jsonl"),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=str(root / "data/local_images"),
        normalize_imagenet=norm_img,
    )
    vindr_idx_by_id = {vindr_ds.records[i]["image_id"]: i for i in range(len(vindr_ds))}

    chex_json = _resolve_chex_json(root)
    chex_roots = [
        root / "data/raw/chexpert",
        root / "data/raw/chexpert/test",
        root / "data/raw/chexpert/valid",
        root / "data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXpert",
    ]
    chex_ds = CheXlocalizeDataset(
        gt_seg_json_path=chex_json,
        image_roots=chex_roots,
        taxonomy=tax,
        image_size=img_size,
        frontal_only=True,
        box_to_box=False,
        normalize_imagenet=norm_img,
    )
    chex_idx_by_id = {chex_ds[i]["image_id"]: i for i in range(len(chex_ds))}

    m2_model = _load_model(cfg, root / "checkpoints/m2_s42/best.pt", len(class_list), False, device)
    m3_model = _load_model(cfg, root / "checkpoints/m3_s42/best.pt", len(class_list), False, device)
    m3b_model = _load_model(cfg, root / "checkpoints/m3b_cardio_s42/best.pt", len(class_list), False, device)

    train_manifest = root / "data/processed/train_manifest.jsonl"
    m2_base = compute_spatial_mean_p3(m2_model, train_manifest, class_list, img_size, norm_img, device)
    m3_base = compute_spatial_mean_p3(m3_model, train_manifest, class_list, img_size, norm_img, device)
    m3b_base = compute_spatial_mean_p3(m3b_model, train_manifest, class_list, img_size, norm_img, device)

    cases = [
        ("VinDr Test\n(Major Anatomy)", "vindr", str(row1_cand["image_id"]), int(row1_cand["class_idx"]), str(row1_cand["class_name"]), m3_model, m3_base),
        ("VinDr Test\n(Focal Lesion)", "vindr", str(row2_cand["image_id"]), int(row2_cand["class_idx"]), str(row2_cand["class_name"]), m3_model, m3_base),
        ("Zero-Box Transfer\n(Held-Out Cardio.)", "vindr", str(row3_cand["image_id"]), int(row3_cand["class_idx"]), str(row3_cand["class_name"]), m3b_model, m3b_base),
        ("CheXlocalize\n(External Eval.)", "chex", str(row4_cand["image_id"]), int(row4_cand["class_idx"]), str(row4_cand["class_name"]), m3_model, m3_base),
        (row5_tag, "vindr", str(row5_cand["image_id"]), int(row5_cand["class_idx"]), str(row5_cand["class_name"]), m3_model, m3_base),
    ]

    fig, axes = plt.subplots(5, 5, figsize=(13.8, 14.5))
    col_titles = [
        "Input CXR + GT",
        "CLS-Only\nCoupled IG",
        "Dual-Scale\nCoupled IG",
        "Dual-Scale\nP5-Only IG",
        "Dual-Scale\nIntrinsic $M_c$",
    ]
    last_hm = None

    for r_idx, (row_tag, ds_kind, img_id, c_idx, c_name, guided_mod, guided_base) in enumerate(cases):
        if ds_kind == "vindr":
            item = vindr_ds[vindr_idx_by_id[img_id]]
            gt_mask = np.asarray(item["box_mask"])[c_idx]
        else:
            item = chex_ds[chex_idx_by_id[img_id]]
            gt_mask = np.asarray(item["gt_mask"])[c_idx]

        x_t = torch.as_tensor(item["image"]).unsqueeze(0).to(device)
        img_disp = x_t[0, 0].detach().cpu().numpy()
        if norm_img:
            img_disp = img_disp * 0.226 + 0.449
        img_disp = np.clip(img_disp, 0.0, 1.0)

        with torch.no_grad():
            _, _, p3_m2 = m2_model(x_t)
            _, m_p3_g, p3_g = guided_mod(x_t)

        dec_m2 = compute_branch_attribution_decomposition(
            m2_model, p3_m2, class_idx=c_idx, steps=24, baseline_mode="train_mean_p3_feature",
            mean_p3_baseline=m2_base, target_size=img_size,
        )
        dec_g = compute_branch_attribution_decomposition(
            guided_mod, p3_g, class_idx=c_idx, steps=24, baseline_mode="train_mean_p3_feature",
            mean_p3_baseline=guided_base, target_size=img_size,
        )
        mc_map = extract_intrinsic_occurrence_map(m_p3_g, class_idx=c_idx, target_size=img_size)
        hmaps = [None, dec_m2["coupled_ig"]["heatmap"], dec_g["coupled_ig"]["heatmap"], dec_g["p5_only_ig"]["heatmap"], mc_map]

        for c_col in range(5):
            ax = axes[r_idx, c_col]
            ax.imshow(img_disp, cmap="gray", vmin=0.0, vmax=1.0)
            ax.contour(gt_mask > 0.5, levels=[0.5], colors=["#00FF7F"], linewidths=1.8)
            if hmaps[c_col] is not None:
                hm_raw = np.asarray(hmaps[c_col], dtype=np.float32)
                hm_norm = _norm_heatmap(hm_raw)
                alpha = np.where(hm_norm > 0.12, 0.55 * hm_norm + 0.15, 0.0)
                last_hm = ax.imshow(hm_norm, cmap="inferno", alpha=alpha, vmin=0.0, vmax=1.0)
                iou_v = miou_area_matched(hm_raw, gt_mask)
                hr_v = int(round(pointing_hit_rate(hm_raw, gt_mask)))
                ax.text(
                    0.5,
                    0.03,
                    f"mIoU={iou_v:.3f} | HR={hr_v}",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=10.0,
                    fontweight="bold",
                    color="#111111",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.86),
                )
            else:
                ax.text(
                    0.5,
                    0.03,
                    c_name,
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=10.2,
                    fontweight="bold",
                    color="#111111",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.86),
                )
            ax.set_xticks([])
            ax.set_yticks([])

        axes[r_idx, 0].set_ylabel(row_tag, fontsize=10.8, fontweight="bold")
        if r_idx == 0:
            for c_col, ct in enumerate(col_titles):
                axes[0, c_col].text(
                    0.5,
                    1.06,
                    ct,
                    transform=axes[0, c_col].transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=11.5,
                    fontweight="bold",
                )

    fig.tight_layout(rect=[0.0, 0.055, 1.0, 0.96])
    if last_hm is not None:
        cax = fig.add_axes([0.22, 0.024, 0.32, 0.015])
        cb = fig.colorbar(last_hm, cax=cax, orientation="horizontal")
        cb.set_label("Normalized Attribution Intensity (0 to 99.5th pct.)", fontsize=10.5)
        cb.ax.tick_params(labelsize=9.5)
    fig.text(
        0.57,
        0.028,
        "Green contour: Radiologist GT box/mask   |   HR: Pointing Hit Rate (0 or 1)",
        fontsize=10.5,
        color="#1A7A3A",
        fontweight="bold",
        va="center",
    )
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig5_qualitative_overlays_jiim.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    del cases, m2_model, m3_model, m3b_model
    _clear_gpu_cache()
    print("[FIG] Saved fig5_qualitative_overlays_jiim.pdf/.png", flush=True)


def main() -> None:
    _seed_everything(42)
    parser = argparse.ArgumentParser(description="JIIM zero-retraining GAIN parity eval & figure polish.")
    parser.add_argument("--skip-gain-eval", action="store_true", help="Skip Part 1 (GAIN vs M3 inference & stats).")
    parser.add_argument("--skip-figures", action="store_true", help="Skip Part 2 (regenerating Figs 3, 5, 6).")
    parser.add_argument("--n-resamples", type=int, default=9999, help="Bootstrap/permutation resamples (default: 9999).")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    # Ensure repo root is CWD so sibling helpers using relative data/local_images resolve cleanly
    os.chdir(root)

    cfg = load_config(str(root / "configs/default.yaml"))
    tax = load_class_taxonomy(str(root / "configs/class_taxonomy.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fig_dir = root / "results/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== JIIM Polish Script | Device: {device} | Repo: {root} ===", flush=True)

    gain_summary: dict[str, Any] | None = None
    if not args.skip_gain_eval:
        gain_summary = run_gain_vs_m3_parity(root, cfg, tax, device, n_resamples=args.n_resamples)
    else:
        existing_gs = root / "results/jiim_polish_gain_summary.json"
        if existing_gs.is_file():
            gain_summary = json.loads(existing_gs.read_text(encoding="utf-8"))

    if not args.skip_figures:
        print("\n[FIGURES] Computing 3-seed validation-only Platt reliability curves...", flush=True)
        platt_rel = compute_platt_reliability_3seed(root, cfg, tax, device)
        (root / "results/jiim_polish_platt_reliability.json").write_text(
            json.dumps(platt_rel, indent=2), encoding="utf-8"
        )

        # Upstream eval_calibration_and_strata.py writes results/phase1_reviewer_audit.json
        p1_path = root / "results/phase1_reviewer_audit.json"
        if not p1_path.is_file():
            raise FileNotFoundError(f"Missing {p1_path}; run scripts/eval_calibration_and_strata.py first.")
        size_rows = json.loads(p1_path.read_text(encoding="utf-8"))["size_stratified_vindr"]

        plot_fig6_jiim(platt_rel, size_rows, fig_dir)
        plot_fig3_jiim(root, fig_dir, gain_summary=gain_summary)
        plot_fig5_qualitative_jiim(root, cfg, tax, fig_dir, device)

    print("\n=== ALL JIIM POLISH TASKS COMPLETE ===", flush=True)
    print("Upload these 4 files to Google Drive -> SwinJDX/results/ (and results/figures/):", flush=True)
    print("  1. results/jiim_polish_gain_summary.json", flush=True)
    print("  2. results/figures/fig6_calibration_and_size_stratification_jiim.pdf", flush=True)
    print("  3. results/figures/fig3_per_class_and_external_jiim.pdf", flush=True)
    print("  4. results/figures/fig5_qualitative_overlays_jiim.pdf", flush=True)


if __name__ == "__main__":
    main()
