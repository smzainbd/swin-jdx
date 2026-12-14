#!/usr/bin/env python3
"""
Generate error analysis, efficiency benchmarks, 300 DPI publication figures,
and booktabs LaTeX tables from SwinJDX confirmatory results.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from swinjdx.data.chexlocalize import CheXlocalizeDataset
from swinjdx.data.dataset import CXRDataset
from swinjdx.eval.attribution import (
    compute_branch_attribution_decomposition,
    extract_intrinsic_occurrence_map,
)
from swinjdx.eval.localization import miou_area_matched, pointing_hit_rate
from swinjdx.models.swin_jdx import SwinJDXLite
from swinjdx.utils.config import load_class_taxonomy, load_config

OKABE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#E69F00",
    "grey": "#666666",
    "dark": "#222222",
}


def setup_mpl_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def resolve_chex_test_json(default_path: Path) -> Path:
    if default_path.is_file():
        return default_path
    root = Path("data/raw/chexlocalize")
    for hit in sorted(root.rglob("gt_segmentations_test.json")):
        if hit.is_file():
            return hit
    raise FileNotFoundError("Could not locate CheXlocalize gt_segmentations_test.json")


def compute_spatial_mean_p3(
    model: SwinJDXLite,
    train_manifest: Path,
    class_list: list[str],
    img_size: int,
    norm_img: bool,
    device: torch.device,
    max_samples: int = 256,
    batch_size: int = 16,
) -> np.ndarray:
    train_ds = CXRDataset(
        str(train_manifest),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir="data/local_images",
        normalize_imagenet=norm_img,
        max_samples=max_samples,
    )
    acc = None
    n_seen = 0
    with torch.inference_mode():
        for start in range(0, len(train_ds), batch_size):
            end = min(start + batch_size, len(train_ds))
            imgs = torch.stack([train_ds[i]["image"] for i in range(start, end)]).to(device)
            _, _, p3 = model(imgs)
            bsum = p3.detach().double().sum(dim=0, keepdim=True)
            acc = bsum if acc is None else (acc + bsum)
            n_seen += imgs.shape[0]
    if acc is None or n_seen == 0:
        raise RuntimeError("Empty train dataset for mean P3 computation")
    return (acc / float(n_seen)).float().cpu().numpy()


def load_model(cfg: dict[str, Any], ckpt_path: Path, n_classes: int, backbone: str | None, device: torch.device) -> SwinJDXLite:
    run_cfg = json.loads(json.dumps(cfg))
    run_cfg["backbone"]["pretrained"] = False
    if backbone:
        run_cfg["backbone"]["name"] = backbone
    model = SwinJDXLite(run_cfg, n_classes=n_classes).to(device).eval()
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    return model


# ---------------------------------------------------------------------------
# 1. Error Analysis & Per-Class Breakdowns
# ---------------------------------------------------------------------------
def build_error_analysis(
    results_dir: Path,
    taxonomy: dict[str, Any],
    stats_summary: dict[str, Any],
    ctrl_summary: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    class_list = list(taxonomy["local_classes"])
    powered8_idx = set(stats_summary["tier1_h2_auroc_ni"]["primary_class_indices"])
    per_cls_delong = stats_summary["tier1_h2_auroc_ni"]["per_class_delong"]

    seeds = ("42", "1337", "2025")
    m2_files = [results_dir / f"per_image_loc_scores_m2_s{s}_test_manifest.csv" for s in seeds if (results_dir / f"per_image_loc_scores_m2_s{s}_test_manifest.csv").is_file()]
    m3_files = [results_dir / f"per_image_loc_scores_m3_s{s}_test_manifest.csv" for s in seeds if (results_dir / f"per_image_loc_scores_m3_s{s}_test_manifest.csv").is_file()]
    m3c_files = [results_dir / f"per_image_loc_scores_m3_cnn_s{s}_test_manifest.csv" for s in seeds if (results_dir / f"per_image_loc_scores_m3_cnn_s{s}_test_manifest.csv").is_file()]
    n_m3_seeds = len(m3_files)

    m2_loc = pd.concat([pd.read_csv(f) for f in m2_files], ignore_index=True)
    m3_loc = pd.concat([pd.read_csv(f) for f in m3_files], ignore_index=True)
    m3c_loc = pd.concat([pd.read_csv(f) for f in m3c_files], ignore_index=True) if m3c_files else pd.DataFrame()

    summary_rows: list[dict[str, Any]] = []
    for c_idx, c_name in enumerate(class_list):
        sub_m2 = m2_loc[m2_loc["class_idx"] == c_idx]
        sub_m3 = m3_loc[m3_loc["class_idx"] == c_idx]
        sub_m3c = m3c_loc[m3c_loc["class_idx"] == c_idx] if len(m3c_loc) else pd.DataFrame()
        dl = per_cls_delong.get(str(c_idx), {})
        n_inst = int(len(sub_m3) // max(1, n_m3_seeds)) if len(sub_m3) > 0 else 0
        m2_c = float(sub_m2["coupled_miou_area"].mean()) if len(sub_m2) else np.nan
        m3_c = float(sub_m3["coupled_miou_area"].mean()) if len(sub_m3) else np.nan
        summary_rows.append({
            "dataset": "vindr_test",
            "class_idx": c_idx,
            "class_name": c_name,
            "powered8": c_idx in powered8_idx,
            "n_instances": n_inst,
            "auc_m2": dl.get("auc_off", np.nan),
            "auc_m3": dl.get("auc_on", np.nan),
            "auc_delta": dl.get("delta", np.nan),
            "p_delong": dl.get("p_delong", np.nan),
            "m2_coupled_miou": m2_c,
            "m3_coupled_miou": m3_c,
            "delta_coupled_miou": (m3_c - m2_c) if np.isfinite(m2_c) and np.isfinite(m3_c) else np.nan,
            "m2_p5_miou": float(sub_m2["p5_miou_area"].mean()) if len(sub_m2) else np.nan,
            "m3_p5_miou": float(sub_m3["p5_miou_area"].mean()) if len(sub_m3) else np.nan,
            "m3_mc_miou": float(sub_m3["mc_miou_area"].mean()) if len(sub_m3) else np.nan,
            "m3_pointing_hr": float(sub_m3["coupled_pointing_hr"].mean()) if len(sub_m3) else np.nan,
            "m3_delta_raopc": float(sub_m3["delta_raopc_excess"].mean()) if len(sub_m3) else np.nan,
            "m3c_coupled_miou": float(sub_m3c["coupled_miou_area"].mean()) if len(sub_m3c) else np.nan,
            "xrv_miou": np.nan,
            "prior_miou": np.nan,
            "human_iou": np.nan,
        })

    # CheXlocalize per-class breakdowns (3-seed)
    xrv_df = pd.read_csv(results_dir / "control_xrv_chexlocalize.csv")
    priors_df = pd.read_csv(results_dir / "control_spatial_priors.csv")
    hb_per_cls = ctrl_summary["human_benchmark"]["per_class"]

    for mode, prior_ds in (("pixel_mask", "chexlocalize_pixel"), ("box2box", "chexlocalize_box2box")):
        m2_m7_files = [results_dir / f"per_image_m7_scores_m2_s{s}_{mode}.csv" for s in seeds if (results_dir / f"per_image_m7_scores_m2_s{s}_{mode}.csv").is_file()]
        m3_m7_files = [results_dir / f"per_image_m7_scores_m3_s{s}_{mode}.csv" for s in seeds if (results_dir / f"per_image_m7_scores_m3_s{s}_{mode}.csv").is_file()]
        m3c_m7_files = [results_dir / f"per_image_m7_scores_m3_cnn_s{s}_{mode}.csv" for s in seeds if (results_dir / f"per_image_m7_scores_m3_cnn_s{s}_{mode}.csv").is_file()]
        n_m3_m7 = len(m3_m7_files)
        m2_m7 = pd.concat([pd.read_csv(f) for f in m2_m7_files], ignore_index=True)
        m3_m7 = pd.concat([pd.read_csv(f) for f in m3_m7_files], ignore_index=True)
        m3c_m7 = pd.concat([pd.read_csv(f) for f in m3c_m7_files], ignore_index=True)
        xrv_m = xrv_df[xrv_df["mode"] == mode]
        pr_m = priors_df[priors_df["dataset"] == prior_ds]

        for c_idx in sorted(m3_m7["class_idx"].unique()):
            c_idx = int(c_idx)
            c_name = class_list[c_idx]
            sm2 = m2_m7[m2_m7["class_idx"] == c_idx]
            sm3 = m3_m7[m3_m7["class_idx"] == c_idx]
            sm3c = m3c_m7[m3c_m7["class_idx"] == c_idx]
            sxrv = xrv_m[xrv_m["class_idx"] == c_idx]
            spr = pr_m[pr_m["class_idx"] == c_idx]
            hb = hb_per_cls.get(c_name, {})
            hb_key = "mean_pixel_iou" if mode == "pixel_mask" else "mean_box2box_iou"

            m2_v = float(sm2["coupled_miou_area"].mean())
            m3_v = float(sm3["coupled_miou_area"].mean())
            summary_rows.append({
                "dataset": f"chexlocalize_{mode}",
                "class_idx": c_idx,
                "class_name": c_name,
                "powered8": c_idx in powered8_idx,
                "n_instances": int(len(sm3) // max(1, n_m3_m7)),
                "auc_m2": np.nan,
                "auc_m3": np.nan,
                "auc_delta": np.nan,
                "p_delong": np.nan,
                "m2_coupled_miou": m2_v,
                "m3_coupled_miou": m3_v,
                "delta_coupled_miou": m3_v - m2_v,
                "m2_p5_miou": float(sm2["p5_miou_area"].mean()),
                "m3_p5_miou": float(sm3["p5_miou_area"].mean()),
                "m3_mc_miou": float(sm3["mc_miou_area"].mean()),
                "m3_pointing_hr": float(sm3["coupled_pointing_hr"].mean()),
                "m3_delta_raopc": np.nan,
                "m3c_coupled_miou": float(sm3c["coupled_miou_area"].mean()),
                "xrv_miou": float(sxrv["miou_area"].mean()) if len(sxrv) else np.nan,
                "prior_miou": float(spr["miou_area"].mean()) if len(spr) else np.nan,
                "human_iou": hb.get(hb_key, np.nan),
            })

    per_class_df = pd.DataFrame(summary_rows)
    per_class_df.to_csv(results_dir / "per_class_summary.csv", index=False)

    # Worst-30 failures across Swin M3 (averaged across all available seeds via image_id+class_idx merge)
    keys = ["image_id", "class_idx"]
    m3_dfs = {s: pd.read_csv(results_dir / f"per_image_loc_scores_m3_s{s}_test_manifest.csv") for s in seeds if (results_dir / f"per_image_loc_scores_m3_s{s}_test_manifest.csv").is_file()}
    m2_dfs = {s: pd.read_csv(results_dir / f"per_image_loc_scores_m2_s{s}_test_manifest.csv") for s in seeds if (results_dir / f"per_image_loc_scores_m2_s{s}_test_manifest.csv").is_file()}
    m3_keys_sorted = sorted(m3_dfs.keys())
    m2_keys_sorted = sorted(m2_dfs.keys())
    merged = m3_dfs[m3_keys_sorted[0]][keys + ["class_name", "relative_box_area"]].copy()
    m3_cols = ["coupled_miou_area", "p5_miou_area", "mc_miou_area", "coupled_pointing_hr", "delta_raopc_excess"]
    for sk in m3_keys_sorted:
        merged = merged.merge(
            m3_dfs[sk][keys + m3_cols].rename(columns={c: f"{c}__m3_{sk}" for c in m3_cols}),
            on=keys,
        )
    for sk in m2_keys_sorted:
        merged = merged.merge(
            m2_dfs[sk][keys + ["coupled_miou_area"]].rename(columns={"coupled_miou_area": f"coupled_miou_area__m2_{sk}"}),
            on=keys,
        )
    merged["m3_coupled_miou"] = merged[[f"coupled_miou_area__m3_{sk}" for sk in m3_keys_sorted]].mean(axis=1)
    merged["m2_coupled_miou"] = merged[[f"coupled_miou_area__m2_{sk}" for sk in m2_keys_sorted]].mean(axis=1)
    merged["m3_p5_miou"] = merged[[f"p5_miou_area__m3_{sk}" for sk in m3_keys_sorted]].mean(axis=1)
    merged["m3_mc_miou"] = merged[[f"mc_miou_area__m3_{sk}" for sk in m3_keys_sorted]].mean(axis=1)
    merged["m3_pointing_hr"] = merged[[f"coupled_pointing_hr__m3_{sk}" for sk in m3_keys_sorted]].mean(axis=1)
    merged["m3_delta_raopc_excess"] = merged[[f"delta_raopc_excess__m3_{sk}" for sk in m3_keys_sorted]].mean(axis=1)

    worst30 = merged.sort_values("m3_coupled_miou", ascending=True).head(30)[
        ["image_id", "class_idx", "class_name", "relative_box_area", "m3_coupled_miou", "m2_coupled_miou", "m3_p5_miou", "m3_mc_miou", "m3_pointing_hr", "m3_delta_raopc_excess"]
    ].reset_index(drop=True)
    worst30.to_csv(results_dir / "error_analysis_worst30.csv", index=False)

    err_summary = {
        "worst30_stats": {
            "n_failures": int(len(worst30)),
            "class_counts": {str(k): int(v) for k, v in worst30["class_name"].value_counts().items()},
            "median_box_area_worst30": float(worst30["relative_box_area"].median()),
            "mean_box_area_worst30": float(worst30["relative_box_area"].mean()),
            "median_box_area_all896": float(merged["relative_box_area"].median()),
            "mean_box_area_all896": float(merged["relative_box_area"].mean()),
            "frac_small_box_lt_0_02_worst30": float((worst30["relative_box_area"] < 0.02).mean()),
            "frac_small_box_lt_0_02_all896": float((merged["relative_box_area"] < 0.02).mean()),
            "mean_m3_coupled_miou_worst30": float(worst30["m3_coupled_miou"].mean()),
            "mean_m2_coupled_miou_worst30": float(worst30["m2_coupled_miou"].mean()),
            "mean_m3_mc_miou_worst30": float(worst30["m3_mc_miou"].mean()),
            "mean_m3_pointing_hr_worst30": float(worst30["m3_pointing_hr"].mean()),
        },
        "vindr_per_class": per_class_df[per_class_df["dataset"] == "vindr_test"].to_dict(orient="records"),
        "chexlocalize_pixel_per_class": per_class_df[per_class_df["dataset"] == "chexlocalize_pixel_mask"].to_dict(orient="records"),
        "chexlocalize_box2box_per_class": per_class_df[per_class_df["dataset"] == "chexlocalize_box2box"].to_dict(orient="records"),
    }
    (results_dir / "error_analysis_summary.json").write_text(json.dumps(err_summary, indent=2), encoding="utf-8")
    return per_class_df, worst30, err_summary


# ---------------------------------------------------------------------------
# 2. Efficiency Benchmark
# ---------------------------------------------------------------------------
def parse_metrics_jsonl(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    vrams = [float(r["peak_vram_gb"]) for r in rows]
    times = [float(r["t_epoch_sec"]) for r in rows]
    return {
        "epochs": len(rows),
        "mean_peak_vram_gb": round(float(np.mean(vrams)), 4),
        "max_peak_vram_gb": round(float(np.max(vrams)), 4),
        "mean_t_epoch_sec": round(float(np.mean(times)), 2),
        "total_train_min": round(float(np.sum(times)) / 60.0, 2),
        "gpu_name": rows[0].get("gpu_name", "unknown"),
        "amp_dtype": rows[0].get("amp_dtype", "unknown"),
    }


def benchmark_model_efficiency(cfg: dict[str, Any], results_dir: Path, device: torch.device) -> dict[str, Any]:
    specs = [
        ("swin_tiny", str(cfg["backbone"]["name"]), "m3_s42"),
        ("convnext_tiny", str(cfg.get("cnn_control", {}).get("backbone_name", "convnext_tiny.fb_in22k_ft_in1k")), "m3_cnn_s42"),
    ]
    out: dict[str, Any] = {}
    img_size = int(cfg["backbone"]["img_size"])
    in_chans = int(cfg["backbone"].get("in_chans", 1))

    for key, backbone_name, run_id in specs:
        run_cfg = json.loads(json.dumps(cfg))
        run_cfg["backbone"]["pretrained"] = False
        run_cfg["backbone"]["name"] = backbone_name
        model = SwinJDXLite(run_cfg, n_classes=14).to(device).eval()

        total_params = sum(p.numel() for p in model.parameters())
        train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        x = torch.randn(1, in_chans, img_size, img_size, device=device)
        with FlopCounterMode(display=False) as fc:
            with torch.inference_mode():
                _ = model(x)
        gflops = float(fc.get_total_flops()) / 1e9

        latencies: dict[str, dict[str, float]] = {}
        for mode_name, use_bf16 in (("bf16", True), ("fp32", False)):
            if device.type != "cuda" and use_bf16:
                continue
            with torch.inference_mode():
                for _ in range(30):
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _ = model(x)
                    else:
                        _ = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_ms = []
                for _ in range(150):
                    t0 = time.perf_counter()
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _ = model(x)
                    else:
                        _ = model(x)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t_ms.append((time.perf_counter() - t0) * 1000.0)
            arr = np.asarray(t_ms, dtype=np.float64)
            latencies[mode_name] = {
                "median_ms": round(float(np.median(arr)), 3),
                "mean_ms": round(float(np.mean(arr)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "throughput_img_s": round(float(1000.0 / np.mean(arr)), 1),
            }

        train_stats = parse_metrics_jsonl(results_dir / "runs" / run_id / "metrics.jsonl")
        out[key] = {
            "backbone": backbone_name,
            "input_shape": [1, in_chans, img_size, img_size],
            "total_params": int(total_params),
            "total_params_m": round(total_params / 1e6, 3),
            "trainable_params": int(train_params),
            "gflops_forward": round(gflops, 3),
            "latency": latencies,
            "training": train_stats,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (results_dir / "efficiency_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 3. Figures 1 - 4 (300 DPI PDF + PNG)
# ---------------------------------------------------------------------------
def save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1(stats_summary: dict[str, Any], fig_dir: Path) -> None:
    h1 = stats_summary["tier1_h1_vindr_loc"]
    h2 = stats_summary["tier1_h2_auroc_ni"]
    h3 = stats_summary["tier2_h3_m3b_transfer"]
    h4 = stats_summary["tier2_h4_chexlocalize"]
    m3c = stats_summary["m3c_cnn_control"]

    rows = [
        ("H1: VinDr Coupled IG (Swin-T)", h1["coupled_miou_area"], OKABE["blue"]),
        ("H1: VinDr P5-only IG (Swin-T)", h1["p5_miou_area"], OKABE["blue"]),
        (r"H1: VinDr Intrinsic $M_c$ (Swin-T)", h1["mc_miou_area"], OKABE["sky"]),
        ("H3: Held-out Cardiomegaly (M3b)", h3["cardiomegaly_coupled"], OKABE["green"]),
        ("H3: Held-out Pleural Eff. (M3b)", h3["pleural_effusion_coupled"], OKABE["green"]),
        ("H4: CheXlocalize Pixel (Swin-T)", h4["pixel_mask"]["coupled_miou_area"], OKABE["orange"]),
        ("H4: CheXlocalize Box2Box (Swin-T)", h4["box2box"]["coupled_miou_area"], OKABE["orange"]),
        ("M3c: VinDr Coupled IG (ConvNeXt-T)", m3c["vindr_coupled_miou_area"], OKABE["purple"]),
        ("M3c: CheXlocalize Pixel (ConvNeXt-T)", m3c["chexlocalize_pixel_coupled_miou_area"], OKABE["purple"]),
    ][::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})

    ys = np.arange(len(rows))
    for y, (label, d, col) in zip(ys, rows):
        delta = float(d["delta"])
        lo = float(d["ci95_low"])
        hi = float(d["ci95_high"])
        ax1.errorbar(
            delta,
            y,
            xerr=[[delta - lo], [hi - delta]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.0,
            capsize=4,
            markersize=6.5,
        )
        ax1.text(hi + 0.008, y, f"{delta:+.4f} [{lo:.3f}, {hi:.3f}]", va="center", fontsize=8.0, color=OKABE["dark"])

    ax1.axvline(0.0, color="#444444", linestyle="--", linewidth=1.1)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([r[0] for r in rows])
    ax1.set_xlim(-0.015, 0.56)
    ax1.set_xlabel(r"$\Delta$ Area-Matched mIoU (Guided $-$ Baseline, 95% Cluster Bootstrap CI)")
    ax1.set_title("(A) Confirmatory Localization Effect Sizes (H1, H3, H4, M3c)")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    cls_rows = [
        (
            f"All-14 Macro AUROC\n(DeLong p = {h2['all_classes_p_delong']:.4f})",
            h2["all_classes_macro_auroc_delta"],
            h2["all_classes_ci95_low"],
            h2["all_classes_ci95_high"],
            OKABE["sky"],
        ),
        (
            f"Powered-8 Macro AUROC\n(DeLong p = {h2['macro_p_delong']:.4f}; NI margin -0.020)",
            h2["macro_auroc_delta"],
            h2["ci95_low"],
            h2["ci95_high"],
            OKABE["blue"],
        ),
    ]
    y2 = np.arange(len(cls_rows))
    for y, (lbl, d, lo, hi, col) in zip(y2, cls_rows):
        ax2.errorbar(
            d,
            y,
            xerr=[[d - lo], [hi - d]],
            fmt="s",
            color=col,
            ecolor=col,
            elinewidth=2.2,
            capsize=5,
            markersize=7,
        )
        ax2.text(
            d,
            y + 0.16,
            f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=OKABE["dark"],
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.88),
        )

    ax2.axvline(-0.02, color="#B22222", linestyle="--", linewidth=1.5, label="NI Margin (-0.020)")
    ax2.axvline(0.0, color="#444444", linestyle=":", linewidth=1.1, label="No change (0.000)")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in cls_rows])
    ax2.set_ylim(-0.6, 1.7)
    ax2.set_xlim(-0.024, 0.015)
    ax2.set_xticks([-0.02, -0.01, 0.00, 0.01])
    ax2.set_xlabel(r"$\Delta$ Macro AUROC (M3 $-$ M2, 95% CI)")
    ax2.set_title("(B) H2 Classification Non-Inferiority & Gain")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_confirmatory_forest")


def plot_fig2(
    per_class_df: pd.DataFrame,
    table3_df: pd.DataFrame,
    ctrl_summary: dict[str, Any],
    fig_dir: Path,
) -> None:
    p8 = per_class_df[(per_class_df["dataset"] == "vindr_test") & (per_class_df["powered8"])].copy()
    p8 = p8.sort_values("m3_coupled_miou", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), gridspec_kw={"width_ratios": [1.05, 1.25]})

    y = np.arange(len(p8))
    h = 0.36
    ax1.barh(y - h / 2, p8["m2_coupled_miou"], height=h, color="#999999", label="M2 Baseline (Swin-T)")
    ax1.barh(y + h / 2, p8["m3_coupled_miou"], height=h, color=OKABE["blue"], label="M3 Guided (Swin-T)")
    for yi, (_, r) in enumerate(p8.iterrows()):
        ax1.text(r["m3_coupled_miou"] + 0.006, yi + h / 2, f"{r['m3_coupled_miou']:.3f}", va="center", fontsize=7.8, color=OKABE["blue"], fontweight="bold")
        ax1.text(r["m2_coupled_miou"] + 0.006, yi - h / 2, f"{r['m2_coupled_miou']:.3f}", va="center", fontsize=7.6, color="#444444")

    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r['class_name']} (n={int(r['n_instances'])})" for _, r in p8.iterrows()])
    ax1.set_xlim(0, 0.50)
    ax1.set_xlabel("Mean Area-Matched Coupled Layer-IG mIoU (VinDr Test)")
    ax1.set_title("(A) Per-Class Powered-8 Localization (Swin-T)")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # Panel B: External CheXlocalize Pixel-Mask benchmark comparison (3-seed + parity baselines)
    t3p = table3_df[table3_df["mode"] == "pixel_mask"]
    m2_sw = t3p[t3p["run_id"].isin(["m2_s42", "m2_s1337", "m2_s2025"])]
    m3_sw = t3p[t3p["run_id"].isin(["m3_s42", "m3_s1337", "m3_s2025"])]
    m3_cn = t3p[t3p["run_id"].isin(["m3_cnn_s42", "m3_cnn_s1337", "m3_cnn_s2025"])]

    xrv_p = ctrl_summary["xrv_baseline"]["pixel_mask"]
    pr_p = ctrl_summary["spatial_priors"]["chexlocalize_pixel__class_mean"]
    hb = ctrl_summary["human_benchmark"]
    cam_par = ctrl_summary.get("cam_p5_parity", {})
    yolo_p = ctrl_summary.get("yolo_baseline", {}).get("chexlocalize_pixel_mask", {})

    methods = [
        ("M2 Swin-T (IG)", float(m2_sw["mean_coupled_miou_area"].mean()), float(m2_sw["mean_coupled_pointing_hr"].mean())),
        ("M3 Swin-T (IG)", float(m3_sw["mean_coupled_miou_area"].mean()), float(m3_sw["mean_coupled_pointing_hr"].mean())),
        ("M3 ConvNeXt-T (IG)", float(m3_cn["mean_coupled_miou_area"].mean()), float(m3_cn["mean_coupled_pointing_hr"].mean())),
        (r"M3 Swin-T ($\mathrm{CAM}_{P5}$)", float(cam_par["m3"]["chex_pixel_cam_p5_miou_mean"]) if "m3" in cam_par else float(m3_sw["mean_mc_miou_area"].mean()), float(cam_par["m3"]["chex_pixel_cam_p5_hr_mean"]) if "m3" in cam_par else np.nan),
        (r"GAIN Baseline ($\mathrm{CAM}_{P5}$)", float(cam_par["gain"]["chex_pixel_cam_p5_miou_mean"]) if "gain" in cam_par else float(ctrl_summary["gain_baseline"]["aggregate"]["chex_pixel_miou_mean"]), float(cam_par["gain"]["chex_pixel_cam_p5_hr_mean"]) if "gain" in cam_par else float(ctrl_summary["gain_baseline"]["aggregate"]["chex_pixel_hr_mean"])),
        ("YOLOv8s (Center-Peak)", float(yolo_p.get("mean_miou_area", np.nan)), float(yolo_p.get("mean_pointing_hr", np.nan))),
        ("XRV DenseNet (Grad-CAM)*", float(xrv_p["mean_miou_area"]), float(xrv_p["mean_pointing_hr"])),
        ("VinDr Train Box Prior", float(pr_p["mean_miou_area"]), float(pr_p["mean_pointing_hr"])),
    ]

    x = np.arange(len(methods))
    w = 0.34
    mious = [m[1] for m in methods]
    hrs = [0.0 if np.isnan(m[2]) else m[2] for m in methods]

    b1 = ax2.bar(x - w / 2, mious, width=w, color=OKABE["blue"], label="Area-Matched mIoU")
    b2 = ax2.bar(x + w / 2, hrs, width=w, color=OKABE["orange"], label="Pointing Hit Rate")
    for idx, val in enumerate(mious):
        if np.isfinite(val):
            ax2.text(x[idx] - w / 2 - 0.03, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=6.8, color=OKABE["blue"])
    for idx, val in enumerate(hrs):
        if np.isnan(methods[idx][2]):
            b2[idx].set_visible(False)
            continue
        ax2.text(x[idx] + w / 2 + 0.03, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=6.8, color=OKABE["orange"])

    ax2.axhline(float(hb["overall_mean_pixel_iou"]), color=OKABE["blue"], linestyle="--", linewidth=1.2, alpha=0.8, label=f"Radiologist Unassisted IoU ({hb['overall_mean_pixel_iou']:.3f})")
    ax2.axhline(float(hb["overall_mean_pointing_hr"]), color=OKABE["orange"], linestyle=":", linewidth=1.4, alpha=0.9, label=f"Radiologist Pointing HR ({hb['overall_mean_pointing_hr']:.3f})")

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in methods], fontsize=7.6, rotation=18, ha="right")
    ax2.set_ylim(0, 0.88)
    ax2.set_ylabel("Score on CheXlocalize Test (Pixel Mask, n=725)")
    ax2.set_title("(B) Zero-Shot External CheXlocalize vs. Controls (*XRV trained on CheXpert)")
    ax2.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig2_per_class_and_external")


def plot_fig3(ctrl_summary: dict[str, Any], table2_df: pd.DataFrame, fig_dir: Path) -> None:
    occ = ctrl_summary["gt_box_occlusion"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Panel A: GT-box Occlusion Prob Specificity (all 3 seeds)
    seeds = ("42", "1337", "2025")
    groups = ["Swin-T (3s)", "ConvNeXt-T (3s)"]
    m2_occ_vals = [
        [occ[f"m2_s{s}"]["mean_prob_specificity"] for s in seeds if f"m2_s{s}" in occ],
        [occ[f"m2_cnn_s{s}"]["mean_prob_specificity"] for s in seeds if f"m2_cnn_s{s}" in occ],
    ]
    m3_occ_vals = [
        [occ[f"m3_s{s}"]["mean_prob_specificity"] for s in seeds if f"m3_s{s}" in occ],
        [occ[f"m3_cnn_s{s}"]["mean_prob_specificity"] for s in seeds if f"m3_cnn_s{s}" in occ],
    ]
    xg = np.arange(len(groups))
    w = 0.34
    m2_means = [float(np.mean(v)) if v else 0.0 for v in m2_occ_vals]
    m3_means = [float(np.mean(v)) if v else 0.0 for v in m3_occ_vals]

    ax1.bar(xg - w / 2, m2_means, width=w, color="#999999", label="CLS-Only Baseline")
    ax1.bar(xg + w / 2, m3_means, width=w, color=OKABE["blue"], label="Guided (Dual-Scale)")
    for i in range(len(groups)):
        for pt in m2_occ_vals[i]:
            ax1.scatter(xg[i] - w / 2, pt, color="black", s=26, zorder=5)
        for pt in m3_occ_vals[i]:
            ax1.scatter(xg[i] + w / 2, pt, color="black", s=26, zorder=5)
        top_m2 = max(m2_occ_vals[i]) if m2_occ_vals[i] else 0.0
        top_m3 = max(m3_occ_vals[i]) if m3_occ_vals[i] else 0.0
        ax1.text(xg[i] - w / 2, top_m2 + 0.018, f"{m2_means[i]:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax1.text(xg[i] + w / 2, top_m3 + 0.018, f"{m3_means[i]:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=OKABE["blue"])

    ax1.set_xticks(xg)
    ax1.set_xticklabels(groups)
    ax1.set_ylim(0, 0.72)
    ax1.set_ylabel(r"Prob. Occlusion Specificity ($\Delta P_{\mathrm{in}} - \Delta P_{\mathrm{out}}$)")
    ax1.set_title("(A) Input-Space GT-Box Occlusion Specificity (n=896)")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: Deletion ΔrAOPC Excess (all 3 seeds)
    t2 = table2_df.set_index("run_id")
    m2_aopc = [
        [float(t2.loc[f"m2_s{s}", "mean_delta_raopc_excess"]) for s in seeds if f"m2_s{s}" in t2.index],
        [float(t2.loc[f"m2_cnn_s{s}", "mean_delta_raopc_excess"]) for s in seeds if f"m2_cnn_s{s}" in t2.index],
    ]
    m3_aopc = [
        [float(t2.loc[f"m3_s{s}", "mean_delta_raopc_excess"]) for s in seeds if f"m3_s{s}" in t2.index],
        [float(t2.loc[f"m3_cnn_s{s}", "mean_delta_raopc_excess"]) for s in seeds if f"m3_cnn_s{s}" in t2.index],
    ]
    m2_am = [float(np.mean(v)) if v else 0.0 for v in m2_aopc]
    m3_am = [float(np.mean(v)) if v else 0.0 for v in m3_aopc]

    ax2.bar(xg - w / 2, m2_am, width=w, color="#999999", label="CLS-Only Baseline")
    ax2.bar(xg + w / 2, m3_am, width=w, color=OKABE["blue"], label="Guided (Dual-Scale)")
    for i in range(len(groups)):
        for pt in m2_aopc[i]:
            ax2.scatter(xg[i] - w / 2, pt, color="black", s=26, zorder=5)
        for pt in m3_aopc[i]:
            ax2.scatter(xg[i] + w / 2, pt, color="black", s=26, zorder=5)
        top_a2 = max(m2_aopc[i]) if m2_aopc[i] else 0.0
        top_a3 = max(m3_aopc[i]) if m3_aopc[i] else 0.0
        ax2.text(xg[i] - w / 2, top_a2 + 0.022, f"{m2_am[i]:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax2.text(xg[i] + w / 2, top_a3 + 0.022, f"{m3_am[i]:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=OKABE["blue"])

    ax2.set_xticks(xg)
    ax2.set_xticklabels(groups)
    ax2.set_ylim(0, 0.72)
    ax2.set_ylabel(r"Deletion Faithfulness ($\Delta$rAOPC Excess over Random)")
    ax2.set_title("(B) Ranked-Pixel Deletion Perturbation Faithfulness (n=896)")
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_faithfulness_controls")


def _norm_heatmap(h: np.ndarray) -> np.ndarray:
    arr = np.maximum(np.asarray(h, dtype=np.float32), 0.0)
    hi = float(np.percentile(arr, 99.5))
    if hi <= 1e-8:
        hi = float(np.max(arr))
    if hi <= 1e-8:
        return np.zeros_like(arr)
    return np.clip(arr / hi, 0.0, 1.0)


def plot_fig4_qualitative(
    cfg: dict[str, Any],
    taxonomy: dict[str, Any],
    results_dir: Path,
    worst30: pd.DataFrame,
    fig_dir: Path,
    device: torch.device,
) -> None:
    class_list = list(taxonomy["local_classes"])
    img_size = int(cfg["backbone"]["img_size"])
    norm_img = bool(cfg.get("data", {}).get("normalize_imagenet", True))

    # Deterministic selection of 5 illustrative real test cases from saved CSVs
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

    # Pick worst failure that still has box area >= 0.004 so GT contour is visible to readers
    row5_cand = worst30[worst30["relative_box_area"] >= 0.004].iloc[0]

    # Load datasets once
    vindr_ds = CXRDataset(
        "data/processed/test_manifest.jsonl",
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir="data/local_images",
        normalize_imagenet=norm_img,
    )
    vindr_idx_by_id = {vindr_ds.records[i]["image_id"]: i for i in range(len(vindr_ds))}

    chex_json = resolve_chex_test_json(Path("data/raw/chexlocalize/gt_segmentations_test.json"))
    chex_roots = [
        Path("data/raw/chexpert"),
        Path("data/raw/chexpert/test"),
        Path("data/raw/chexpert/valid"),
        Path("data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXpert"),
    ]
    chex_ds = CheXlocalizeDataset(
        gt_seg_json_path=chex_json,
        image_roots=chex_roots,
        taxonomy=taxonomy,
        image_size=img_size,
        frontal_only=True,
        box_to_box=False,
        normalize_imagenet=norm_img,
    )
    chex_idx_by_id = {chex_ds[i]["image_id"]: i for i in range(len(chex_ds))}

    # Load models once & cache spatial mean P3 baselines
    m2_model = load_model(cfg, Path("checkpoints/m2_s42/best.pt"), len(class_list), None, device)
    m3_model = load_model(cfg, Path("checkpoints/m3_s42/best.pt"), len(class_list), None, device)
    m3b_model = load_model(cfg, Path("checkpoints/m3b_cardio_s42/best.pt"), len(class_list), None, device)

    m2_base = compute_spatial_mean_p3(m2_model, Path("data/processed/train_manifest.jsonl"), class_list, img_size, norm_img, device)
    m3_base = compute_spatial_mean_p3(m3_model, Path("data/processed/train_manifest.jsonl"), class_list, img_size, norm_img, device)
    m3b_base = compute_spatial_mean_p3(m3b_model, Path("data/processed/train_manifest.jsonl"), class_list, img_size, norm_img, device)

    cases = [
        ("VinDr Test\n(Major Anatomy)", "vindr", str(row1_cand["image_id"]), int(row1_cand["class_idx"]), str(row1_cand["class_name"]), m3_model, m3_base, "M3"),
        ("VinDr Test\n(Focal Lesion)", "vindr", str(row2_cand["image_id"]), int(row2_cand["class_idx"]), str(row2_cand["class_name"]), m3_model, m3_base, "M3"),
        ("Zero-Box Transfer\n(M3b Held-Out)", "vindr", str(row3_cand["image_id"]), int(row3_cand["class_idx"]), str(row3_cand["class_name"]), m3b_model, m3b_base, "M3b"),
        ("CheXlocalize\n(Zero-Shot External)", "chex", str(row4_cand["image_id"]), int(row4_cand["class_idx"]), str(row4_cand["class_name"]), m3_model, m3_base, "M3"),
        ("Failure Case\n(Small Target)", "vindr", str(row5_cand["image_id"]), int(row5_cand["class_idx"]), str(row5_cand["class_name"]), m3_model, m3_base, "M3"),
    ]

    fig, axes = plt.subplots(5, 5, figsize=(13.8, 14.1))
    col_titles = ["Input CXR + GT", "M2 Coupled IG", "Guided Coupled IG", "Guided P5-only IG", r"Guided Intrinsic $M_c$"]
    last_hm = None

    for r_idx, (row_tag, ds_kind, img_id, c_idx, c_name, guided_mod, guided_base, g_label) in enumerate(cases):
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

        # Run M2 and guided model decomposition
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

        hmaps = [
            None,
            dec_m2["coupled_ig"]["heatmap"],
            dec_g["coupled_ig"]["heatmap"],
            dec_g["p5_only_ig"]["heatmap"],
            mc_map,
        ]

        for c_col in range(5):
            ax = axes[r_idx, c_col]
            ax.imshow(img_disp, cmap="gray", vmin=0.0, vmax=1.0)
            ax.contour(gt_mask > 0.5, levels=[0.5], colors=["#00FF7F"], linewidths=1.5)
            if hmaps[c_col] is not None:
                hm_raw = np.asarray(hmaps[c_col], dtype=np.float32)
                hm_norm = _norm_heatmap(hm_raw)
                alpha = np.where(hm_norm > 0.12, 0.55 * hm_norm + 0.15, 0.0)
                last_hm = ax.imshow(hm_norm, cmap="inferno", alpha=alpha, vmin=0.0, vmax=1.0)
                iou_v = miou_area_matched(hm_raw, gt_mask)
                hr_v = pointing_hit_rate(hm_raw, gt_mask)
                prefix = "M2 " if c_col == 1 else ("" if c_col == 0 else f"{g_label} ")
                ax.set_title(f"{prefix}mIoU={iou_v:.3f} | HR={int(round(hr_v))}", fontsize=8.3, pad=3)
            else:
                ax.set_title(f"{c_name}", fontsize=8.5, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])

        axes[r_idx, 0].set_ylabel(row_tag, fontsize=8.6, fontweight="bold")
        if r_idx == 0:
            for c_col, ct in enumerate(col_titles):
                axes[0, c_col].text(0.5, 1.18, ct, transform=axes[0, c_col].transAxes, ha="center", va="bottom", fontsize=9.8, fontweight="bold")

    fig.tight_layout(rect=[0.0, 0.055, 1.0, 1.0])
    if last_hm is not None:
        cax = fig.add_axes([0.30, 0.025, 0.34, 0.014])
        cb = fig.colorbar(last_hm, cax=cax, orientation="horizontal")
        cb.set_label("Normalized Attribution Intensity (0 to 99.5th pct.)", fontsize=8.5)
        cb.ax.tick_params(labelsize=7.8)
    fig.text(
        0.67,
        0.026,
        "Green outline: Radiologist GT box / mask   |   HR: Pointing Hit Rate (0 or 1)",
        fontsize=8.5,
        color="#1A7A3A",
        fontweight="bold",
        va="center",
    )
    save_fig(fig, fig_dir, "fig4_qualitative_overlays")


# ---------------------------------------------------------------------------
# 4. Booktabs LaTeX Tables
# ---------------------------------------------------------------------------
def write_latex_tables(
    latex_dir: Path,
    table1_df: pd.DataFrame,
    table2_df: pd.DataFrame,
    table3_df: pd.DataFrame,
    stats_summary: dict[str, Any],
    ctrl_summary: dict[str, Any],
    gate0_v40: dict[str, Any],
    gate0_v41: dict[str, Any],
    eff: dict[str, Any],
) -> None:
    latex_dir.mkdir(parents=True, exist_ok=True)
    h1 = stats_summary["tier1_h1_vindr_loc"]
    h2 = stats_summary["tier1_h2_auroc_ni"]
    h3 = stats_summary["tier2_h3_m3b_transfer"]
    h4 = stats_summary["tier2_h4_chexlocalize"]
    m3c = stats_summary["m3c_cnn_control"]
    occ = ctrl_summary["gt_box_occlusion"]
    priors = ctrl_summary["spatial_priors"]
    xrv = ctrl_summary["xrv_baseline"]
    hb = ctrl_summary["human_benchmark"]

    def _fmt_p(pv: float, n_res: int = 9999) -> str:
        floor = 1.0 / (n_res + 1)
        return f"\\le {floor:.4f}" if pv <= floor + 1e-12 else f"= {pv:.4f}"

    # Table 1: Classification (all 3-seed runs + 640px + GAIN + YOLO)
    t1_rows = []
    label_map = {
        "m2_s42": ("M2 (Swin-T, CLS-only)", "42"),
        "m2_s1337": ("M2 (Swin-T, CLS-only)", "1337"),
        "m2_s2025": ("M2 (Swin-T, CLS-only)", "2025"),
        "m3_s42": ("M3 (Swin-T, Guided)", "42"),
        "m3_s1337": ("M3 (Swin-T, Guided)", "1337"),
        "m3_s2025": ("M3 (Swin-T, Guided)", "2025"),
        "m3b_cardio_s42": ("M3b (No Cardiomegaly Boxes)", "42"),
        "m3b_cardio_s1337": ("M3b (No Cardiomegaly Boxes)", "1337"),
        "m3b_cardio_s2025": ("M3b (No Cardiomegaly Boxes)", "2025"),
        "m3b_pleural_s42": ("M3b (No Pleural Eff. Boxes)", "42"),
        "m3b_pleural_s1337": ("M3b (No Pleural Eff. Boxes)", "1337"),
        "m3b_pleural_s2025": ("M3b (No Pleural Eff. Boxes)", "2025"),
        "m2_cnn_s42": ("M2c (ConvNeXt-T, CLS-only)", "42"),
        "m2_cnn_s1337": ("M2c (ConvNeXt-T, CLS-only)", "1337"),
        "m2_cnn_s2025": ("M2c (ConvNeXt-T, CLS-only)", "2025"),
        "m3_cnn_s42": ("M3c (ConvNeXt-T, Guided)", "42"),
        "m3_cnn_s1337": ("M3c (ConvNeXt-T, Guided)", "1337"),
        "m3_cnn_s2025": ("M3c (ConvNeXt-T, Guided)", "2025"),
        "m2_cnn640_s42": ("M2c-640 (ConvNeXt-T, 640px)", "42"),
        "m3_cnn640_s42": ("M3c-640 (ConvNeXt-T, 640px)", "42"),
        "gain_s42": ("GAIN+SoftDice (Swin-T P5)", "42"),
        "gain_s1337": ("GAIN+SoftDice (Swin-T P5)", "1337"),
        "gain_s2025": ("GAIN+SoftDice (Swin-T P5)", "2025"),
    }
    t1 = table1_df.set_index("run_id")
    for rid, (lbl, sd) in label_map.items():
        if rid not in t1.index:
            continue
        r = t1.loc[rid]
        t1_rows.append(f"{lbl} & {sd} & {r['t_val']:.4f} & {r['powered8_macro_auroc']:.4f} & {r['all14_macro_auroc']:.4f} \\\\")
    if "yolo_baseline" in ctrl_summary:
        yb = ctrl_summary["yolo_baseline"]["vindr_test"]
        t1_rows.append(f"YOLOv8s Detector (max conf) & 42 & --- & {yb['powered8_macro_auroc']:.4f} & {yb['all14_macro_auroc']:.4f} \\\\")

    tex1 = "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{VinDr-CXR test classification performance ($n=1{,}500$). Scalar temperature $T_{\mathrm{val}}$ is fit strictly on validation. Pooled 3-seed H2 comparison (M3 vs.\ M2, Swin-T): Powered-8 $\Delta = " + f"{h2['macro_auroc_delta']:+.4f}" + r"$ (95\% CI $[" + f"{h2['ci95_low']:.4f}, {h2['ci95_high']:.4f}" + r"]$, non-inferior at $-0.02$ margin, superiority DeLong $p = " + f"{h2['macro_p_delong']:.4f}" + r"$); All-14 $\Delta = " + f"{h2['all_classes_macro_auroc_delta']:+.4f}" + r"$ ($p = " + f"{h2['all_classes_p_delong']:.4f}" + r"$).}",
        r"\label{tab:classification}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model Configuration & Seed & $T_{\mathrm{val}}$ & Powered-8 AUROC & All-14 AUROC \\",
        r"\midrule",
        *t1_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (latex_dir / "table1_classification.tex").write_text(tex1 + "\n", encoding="utf-8")

    # Table 2: VinDr Test Localization & Faithfulness (3-seed + 640px + cam_p5 + YOLO + GAIN)
    t2 = table2_df.set_index("run_id")
    t2_rows = []
    for rid in [
        "m2_s42", "m2_s1337", "m2_s2025",
        "m3_s42", "m3_s1337", "m3_s2025",
        "m2_cnn_s42", "m2_cnn_s1337", "m2_cnn_s2025",
        "m3_cnn_s42", "m3_cnn_s1337", "m3_cnn_s2025",
    ]:
        if rid not in t2.index:
            continue
        r = t2.loc[rid]
        lbl, sd = label_map[rid]
        occ_spec = occ[rid]["mean_prob_specificity"] if rid in occ else float("nan")
        occ_str = f"{occ_spec:.3f}" if np.isfinite(occ_spec) else "---"
        t2_rows.append(
            f"{lbl} & {sd} & {r['mean_coupled_miou_area']:.4f} & {r['mean_p5_miou_area']:.4f} & {r['mean_mc_miou_area']:.4f} & {r['mean_coupled_pointing_hr']:.3f} & {r['mean_delta_raopc_excess']:.3f} & {occ_str} \\\\"
        )
    cam_par = ctrl_summary.get("cam_p5_parity", {})
    if "m3" in cam_par:
        _occ_m3 = [occ[f"m3_s{s}"]["mean_prob_specificity"] for s in ("42", "1337", "2025") if f"m3_s{s}" in occ]
        _occ_m3_str = f"{np.mean(_occ_m3):.3f}" if _occ_m3 else "---"
        t2_rows.append(
            f"M3 Swin-T (direct $\\mathrm{{CAM}}_{{P5}}$) & 3s & \\multicolumn{{3}}{{c}}{{{cam_par['m3']['vindr_cam_p5_miou_mean']:.4f}}} & {cam_par['m3']['vindr_cam_p5_hr_mean']:.3f} & --- & {_occ_m3_str} \\\\"
        )
    if "m3_cnn" in cam_par:
        _occ_cn = [occ[f"m3_cnn_s{s}"]["mean_prob_specificity"] for s in ("42", "1337", "2025") if f"m3_cnn_s{s}" in occ]
        _occ_cn_str = f"{np.mean(_occ_cn):.3f}" if _occ_cn else "---"
        t2_rows.append(
            f"M3c ConvNeXt-T (direct $\\mathrm{{CAM}}_{{P5}}$) & 3s & \\multicolumn{{3}}{{c}}{{{cam_par['m3_cnn']['vindr_cam_p5_miou_mean']:.4f}}} & {cam_par['m3_cnn']['vindr_cam_p5_hr_mean']:.3f} & --- & {_occ_cn_str} \\\\"
        )
    if "gain" in cam_par:
        _occ_g = ctrl_summary.get("gain_baseline", {}).get("aggregate", {}).get("vindr_occ_spec_mean")
        _occ_g_str = f"{float(_occ_g):.3f}" if _occ_g is not None else "---"
        t2_rows.append(
            f"GAIN+SoftDice (direct $\\mathrm{{CAM}}_{{P5}}$) & 3s & \\multicolumn{{3}}{{c}}{{{cam_par['gain']['vindr_cam_p5_miou_mean']:.4f}}} & {cam_par['gain']['vindr_cam_p5_hr_mean']:.3f} & --- & {_occ_g_str} \\\\"
        )
    if "yolo_baseline" in ctrl_summary:
        yb = ctrl_summary["yolo_baseline"]["vindr_test"]
        t2_rows.append(
            f"YOLOv8s Box Detector (center-peak) & 42 & \\multicolumn{{3}}{{c}}{{{yb['mean_miou_area']:.4f}}} & {yb['mean_pointing_hr']:.3f} & --- & --- \\\\"
        )
    sp_v = priors["vindr_test__class_mean"]
    t2_rows.append(
        f"Static Class-Mean Box Prior (no image) & --- & \\multicolumn{{3}}{{c}}{{{sp_v['mean_miou_area']:.4f}}} & {sp_v['mean_pointing_hr']:.3f} & --- & --- \\\\"
    )
    tex2 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{VinDr-CXR test lesion localization and perturbation faithfulness ($n=896$ positive box instances across 438 radiographs). Swin-T 3-seed H1 gains (M3 vs.\ M2, cluster bootstrap): Coupled IG $\Delta = " + f"{h1['coupled_miou_area']['delta']:+.4f}" + r"$ ($p " + _fmt_p(h1["coupled_miou_area"]["p_value"]) + r"$), P5-only IG $\Delta = " + f"{h1['p5_miou_area']['delta']:+.4f}" + r"$ ($p " + _fmt_p(h1["p5_miou_area"]["p_value"]) + r"$), and Deletion $\Delta\mathrm{rAOPC}$ $\Delta = " + f"{h1['delta_raopc_excess']['delta']:+.4f}" + r"$ ($p " + _fmt_p(h1["delta_raopc_excess"]["p_value"]) + r"$).}",
        r"\label{tab:localization}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Model & Seed & Coupled IG mIoU & P5-only IG mIoU & $M_c$ mIoU & Pointing HR & $\Delta$rAOPC & Box Occl. Spec. \\",
        r"\midrule",
        *t2_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (latex_dir / "table2_localization_faithfulness.tex").write_text(tex2 + "\n", encoding="utf-8")

    # Table 3: Transfer (H3) & External CheXlocalize (H4) across all 3 seeds + parity baselines
    t3p = table3_df[table3_df["mode"] == "pixel_mask"].set_index("run_id")
    t3b = table3_df[table3_df["mode"] == "box2box"].set_index("run_id")
    sw_seeds = [f"m2_s{s}" for s in ("42", "1337", "2025") if f"m2_s{s}" in t3p.index]
    sw3_seeds = [f"m3_s{s}" for s in ("42", "1337", "2025") if f"m3_s{s}" in t3p.index]
    cn3_seeds = [f"m3_cnn_s{s}" for s in ("42", "1337", "2025") if f"m3_cnn_s{s}" in t3p.index]

    m2p_miou = float(t3p.loc[sw_seeds, "mean_coupled_miou_area"].mean())
    m2p_hr = float(t3p.loc[sw_seeds, "mean_coupled_pointing_hr"].mean())
    m3p_miou = float(t3p.loc[sw3_seeds, "mean_coupled_miou_area"].mean())
    m3p_mc = float(t3p.loc[sw3_seeds, "mean_mc_miou_area"].mean())
    m3p_hr = float(t3p.loc[sw3_seeds, "mean_coupled_pointing_hr"].mean())
    m2b_miou = float(t3b.loc[sw_seeds, "mean_coupled_miou_area"].mean())
    m2b_hr = float(t3b.loc[sw_seeds, "mean_coupled_pointing_hr"].mean())
    m3b_miou = float(t3b.loc[sw3_seeds, "mean_coupled_miou_area"].mean())
    m3b_mc = float(t3b.loc[sw3_seeds, "mean_mc_miou_area"].mean())
    m3b_hr = float(t3b.loc[sw3_seeds, "mean_coupled_pointing_hr"].mean())
    cn3p_miou = float(t3p.loc[cn3_seeds, "mean_coupled_miou_area"].mean())
    cn3b_miou = float(t3b.loc[cn3_seeds, "mean_coupled_miou_area"].mean())
    cn3p_hr = float(t3p.loc[cn3_seeds, "mean_coupled_pointing_hr"].mean())
    cn3b_hr = float(t3b.loc[cn3_seeds, "mean_coupled_pointing_hr"].mean())

    h4_px_p = h4["pixel_mask"]["coupled_miou_area"]["p_value"]
    m3c_px_p = m3c["chexlocalize_pixel_coupled_miou_area"]["p_value"]

    extra_t3_rows = []
    if "m3" in cam_par:
        ft_m3 = cam_par["m3"].get("chex_pixel_fixed_thr_binary_iou_mean")
        ft_str = f" (fixed-thr IoU {ft_m3:.4f})" if ft_m3 is not None else ""
        extra_t3_rows.append(
            f"H4 CheXlocalize ($n=725$) & M3 Swin-T (direct $\\mathrm{{CAM}}_{{P5}}$) & {cam_par['m3']['chex_pixel_cam_p5_miou_mean']:.4f} & {cam_par['m3']['chex_box2box_cam_p5_miou_mean']:.4f} & {cam_par['m3']['chex_pixel_cam_p5_hr_mean']:.3f} & Direct P5 readout{ft_str} \\\\"
        )
    if "m3_cnn" in cam_par:
        ft_cn = cam_par["m3_cnn"].get("chex_pixel_fixed_thr_binary_iou_mean")
        ft_str = f" (fixed-thr IoU {ft_cn:.4f})" if ft_cn is not None else ""
        extra_t3_rows.append(
            f"H4 CheXlocalize ($n=725$) & M3c ConvNeXt-T (direct $\\mathrm{{CAM}}_{{P5}}$) & {cam_par['m3_cnn']['chex_pixel_cam_p5_miou_mean']:.4f} & {cam_par['m3_cnn']['chex_box2box_cam_p5_miou_mean']:.4f} & {cam_par['m3_cnn']['chex_pixel_cam_p5_hr_mean']:.3f} & Direct P5 readout{ft_str} \\\\"
        )
    if "gain" in cam_par:
        ft_g = cam_par["gain"].get("chex_pixel_fixed_thr_binary_iou_mean")
        ft_str = f" (fixed-thr IoU {ft_g:.4f})" if ft_g is not None else ""
        extra_t3_rows.append(
            f"External Model Baseline & GAIN+SoftDice (direct $\\mathrm{{CAM}}_{{P5}}$) & {cam_par['gain']['chex_pixel_cam_p5_miou_mean']:.4f} & {cam_par['gain']['chex_box2box_cam_p5_miou_mean']:.4f} & {cam_par['gain']['chex_pixel_cam_p5_hr_mean']:.3f} & 3-seed Swin P5{ft_str} \\\\"
        )
    if "yolo_baseline" in ctrl_summary:
        yp = ctrl_summary["yolo_baseline"]["chexlocalize_pixel_mask"]
        yb2 = ctrl_summary["yolo_baseline"]["chexlocalize_box2box"]
        extra_t3_rows.append(
            f"External Model Baseline & YOLOv8s Detector (center-peak) & {yp['mean_miou_area']:.4f} & {yb2['mean_miou_area']:.4f} & {yp['mean_pointing_hr']:.3f} / {yb2['mean_pointing_hr']:.3f} & Box-supervised VinDr \\\\"
        )

    tex3 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Zero-box anatomy transfer (H3, VinDr test, 3-seed) and external zero-shot generalization (H4, CheXlocalize test frontal, $n=725$).}",
        r"\label{tab:transfer_external}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Evaluation Track & Method & mIoU / Pixel IoU & Box2Box IoU & Pointing HR & Significance / Note \\",
        r"\midrule",
        f"H3 Held-Out Cardiomegaly ($n=190$) & LOCO 13-Class Prior & {priors['vindr_test__loco_13class_mean__Cardiomegaly']['mean_miou_area']:.4f} & --- & {priors['vindr_test__loco_13class_mean__Cardiomegaly']['mean_pointing_hr']:.3f} & Static prior \\\\",
        f"H3 Held-Out Cardiomegaly ($n=190$) & M2 Swin-T Baseline (3s) & {h3['cardiomegaly_coupled']['mean_off']:.4f} & --- & --- & Zero boxes \\\\",
        f"H3 Held-Out Cardiomegaly ($n=190$) & M3b Swin-T (No Cardio Boxes, 3s) & {h3['cardiomegaly_coupled']['mean_on']:.4f} & --- & --- & $\\Delta={h3['cardiomegaly_coupled']['delta']:+.4f}$, $p_{{\\mathrm{{Holm}}}}^{{(m=2,\\mathrm{{gated}})}}={h3['holm_dual_anatomy']['cardio_p_holm']:.4f}$ \\\\",
        f"H3 Held-Out Pleural Eff. ($n=73$) & LOCO 13-Class Prior & {priors['vindr_test__loco_13class_mean__Pleural effusion']['mean_miou_area']:.4f} & --- & {priors['vindr_test__loco_13class_mean__Pleural effusion']['mean_pointing_hr']:.3f} & Static prior \\\\",
        f"H3 Held-Out Pleural Eff. ($n=73$) & M2 Swin-T Baseline (3s) & {h3['pleural_effusion_coupled']['mean_off']:.4f} & --- & --- & Zero boxes \\\\",
        f"H3 Held-Out Pleural Eff. ($n=73$) & M3b Swin-T (No Pleural Boxes, 3s) & {h3['pleural_effusion_coupled']['mean_on']:.4f} & --- & --- & $\\Delta={h3['pleural_effusion_coupled']['delta']:+.4f}$, $p_{{\\mathrm{{Holm}}}}^{{(m=2,\\mathrm{{gated}})}}={h3['holm_dual_anatomy']['pleural_p_holm']:.4f}$ (seed gate) \\\\",
        r"\midrule",
        f"H4 CheXlocalize ($n=725$) & M2 Swin-T (Coupled IG, 3s) & {m2p_miou:.4f} & {m2b_miou:.4f} & {m2p_hr:.3f} / {m2b_hr:.3f} & Zero-shot VinDr \\\\",
        f"H4 CheXlocalize ($n=725$) & M3 Swin-T (Coupled IG, 3s) & {m3p_miou:.4f} & {m3b_miou:.4f} & {m3p_hr:.3f} / {m3b_hr:.3f} & $p {_fmt_p(h4_px_p)}$ vs.\\ M2 \\\\",
        f"H4 CheXlocalize ($n=725$) & M3 Swin-T (Intrinsic $M_c$, 3s) & {m3p_mc:.4f} & {m3b_mc:.4f} & --- & Direct P3 map \\\\",
        f"H4 CheXlocalize ($n=725$) & M3c ConvNeXt-T (Coupled IG, 3s) & {cn3p_miou:.4f} & {cn3b_miou:.4f} & {cn3p_hr:.3f} / {cn3b_hr:.3f} & $p {_fmt_p(m3c_px_p)}$ vs.\\ M2c \\\\",
        *extra_t3_rows,
        f"External Model Baseline & XRV DenseNet-121 (Grad-CAM) & {xrv['pixel_mask']['mean_miou_area']:.4f} & {xrv['box2box']['mean_miou_area']:.4f} & {xrv['pixel_mask']['mean_pointing_hr']:.3f} / {xrv['box2box']['mean_pointing_hr']:.3f} & Trained on CheXpert \\\\",
        f"Static Anatomy Prior & VinDr Class-Mean Box Prior & {priors['chexlocalize_pixel__class_mean']['mean_miou_area']:.4f} & {priors['chexlocalize_box2box__class_mean']['mean_miou_area']:.4f} & {priors['chexlocalize_pixel__class_mean']['mean_pointing_hr']:.3f} / {priors['chexlocalize_box2box__class_mean']['mean_pointing_hr']:.3f} & Image-agnostic \\\\",
        f"Human Reference & CheXlocalize Radiologists & {hb['overall_mean_pixel_iou']:.4f} & {hb['overall_mean_box2box_iou']:.4f} & {hb['overall_mean_pointing_hr']:.3f} & Unassisted binary IoU; EDT peak HR \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    (latex_dir / "table3_transfer_external.tex").write_text(tex3 + "\n", encoding="utf-8")

    # Table 4: Validation Ablation (Initial vs. Normalized Dual-Scale)
    v40_p3 = f"{gate0_v40['val_p3_auroc_m3']:.4f}" if "val_p3_auroc_m3" in gate0_v40 else "--- (not logged)"
    v40_corr = f"{gate0_v40['val_corr_p5_p3_m3']:.4f}" if "val_corr_p5_p3_m3" in gate0_v40 else "--- (not logged)"
    tex4 = "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Validation ablation comparing the unnormalized baseline architecture (no P5 normalization, coupled-only head loss, zero-baseline IG) against the normalized dual-scale architecture (P3/P5 LayerNorm, balanced dual-head loss, dual-level guidance, spatial mean-P3 IG baseline) on seed 42.}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Validation Metric (Seed 42) & Unnormalized Baseline & Normalized Dual-Scale \\",
        r"\midrule",
        f"VinDr Val Powered-8 AUROC (M3 / M2) & {gate0_v40['val_powered8_auroc_m3']:.4f} / {gate0_v40['val_powered8_auroc_m2']:.4f} & {gate0_v41['val_powered8_auroc_m3']:.4f} / {gate0_v41['val_powered8_auroc_m2']:.4f} \\\\",
        f"VinDr Val P5-only IG mIoU (M3 vs.\\ M2) & {gate0_v40['val_p5_only_miou_m3']:.4f} vs.\\ {gate0_v40['val_p5_only_miou_m2']:.4f} & {gate0_v41['val_p5_only_miou_m3']:.4f} vs.\\ {gate0_v41['val_p5_only_miou_m2']:.4f} \\\\",
        f"CheXlocalize Val mIoU (M3 vs.\\ M2) & {gate0_v40['chexlocalize_val_miou_m3']:.4f} vs.\\ {gate0_v40['chexlocalize_val_miou_m2']:.4f} & {gate0_v41['chexlocalize_val_miou_m3']:.4f} vs.\\ {gate0_v41['chexlocalize_val_miou_m2']:.4f} \\\\",
        f"Median Layer-IG $\\delta_{{\\mathrm{{comp}}}}$ & {gate0_v40['median_ig_completeness_delta']:.4f} & {gate0_v41['median_ig_completeness_delta']:.5f} \\\\",
        f"M3 P3-Head Val AUROC & {v40_p3} & {gate0_v41['val_p3_auroc_m3']:.4f} \\\\",
        f"M3 Logit Branch Corr.\\ $\\rho(z_{{P5}}, z_{{P3}})$ & {v40_corr} & ${gate0_v41['val_corr_p5_p3_m3']:+.4f}$ \\\\",
        f"Pre-Registered Gate-0 Verdict & NO-GO & GO (5/5 passed) \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (latex_dir / "table4_ablation_v40_v41.tex").write_text(tex4 + "\n", encoding="utf-8")

    # Table 5: Compute & Efficiency
    sw = eff["swin_tiny"]
    cn = eff["convnext_tiny"]
    sw_bf16 = sw["latency"].get("bf16", {}).get("median_ms")
    cn_bf16 = cn["latency"].get("bf16", {}).get("median_ms")
    sw_bf16_str = f"{sw_bf16:.2f}" if sw_bf16 is not None else "---"
    cn_bf16_str = f"{cn_bf16:.2f}" if cn_bf16 is not None else "---"
    tex5 = "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Model complexity, inference latency (batch size 1, $448\times448$ grayscale input), and 25-epoch training compute on a single RTX 5060 Laptop GPU (8 GB VRAM, \texttt{bf16}).}",
        r"\label{tab:efficiency}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Backbone & Params (M) & GFLOPs & Latency bf16 / fp32 (ms) & Peak VRAM (GB) & Train Time (min) \\",
        r"\midrule",
        f"Swin-Tiny & {sw['total_params_m']:.2f} & {sw['gflops_forward']:.2f} & {sw_bf16_str} / {sw['latency']['fp32']['median_ms']:.2f} & {sw['training']['max_peak_vram_gb']:.2f} & {sw['training']['total_train_min']:.1f} \\\\",
        f"ConvNeXt-Tiny & {cn['total_params_m']:.2f} & {cn['gflops_forward']:.2f} & {cn_bf16_str} / {cn['latency']['fp32']['median_ms']:.2f} & {cn['training']['max_peak_vram_gb']:.2f} & {cn['training']['total_train_min']:.1f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (latex_dir / "table5_efficiency.tex").write_text(tex5 + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paper figures, error analysis, efficiency benchmarks, and LaTeX tables.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/class_taxonomy.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    setup_mpl_style()
    cfg = load_config(str(args.config))
    taxonomy = load_class_taxonomy(str(args.taxonomy))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stats_summary = json.loads((args.results_dir / "confirmatory_stats_summary.json").read_text(encoding="utf-8"))
    ctrl_summary = json.loads((args.results_dir / "control_summary.json").read_text(encoding="utf-8"))
    gate0_v40 = json.loads((args.results_dir / "gate0_val_summary_v40_ablation.json").read_text(encoding="utf-8"))
    gate0_v41 = json.loads((args.results_dir / "gate0_val_summary.json").read_text(encoding="utf-8"))

    table1_df = pd.read_csv(args.results_dir / "table1_classification.csv")
    table2_df = pd.read_csv(args.results_dir / "table2_localization.csv")
    table3_df = pd.read_csv(args.results_dir / "table3_m7_chexlocalize.csv")

    print("[1/4] Building per-class summary & worst-30 error analysis...", flush=True)
    per_class_df, worst30, _err = build_error_analysis(args.results_dir, taxonomy, stats_summary, ctrl_summary)

    print("[2/4] Benchmarking model efficiency (params, GFLOPs, latency)...", flush=True)
    eff = benchmark_model_efficiency(cfg, args.results_dir, device)

    fig_dir = args.results_dir / "figures"
    print("[3/4] Generating 300 DPI publication figures (1-4)...", flush=True)
    plot_fig1(stats_summary, fig_dir)
    plot_fig2(per_class_df, table3_df, ctrl_summary, fig_dir)
    plot_fig3(ctrl_summary, table2_df, fig_dir)
    plot_fig4_qualitative(cfg, taxonomy, args.results_dir, worst30, fig_dir, device)

    print("[4/4] Generating booktabs LaTeX tables (1-5)...", flush=True)
    write_latex_tables(
        args.results_dir / "latex_tables",
        table1_df,
        table2_df,
        table3_df,
        stats_summary,
        ctrl_summary,
        gate0_v40,
        gate0_v41,
        eff,
    )
    print("DONE: All paper artifacts written cleanly.", flush=True)


if __name__ == "__main__":
    main()
