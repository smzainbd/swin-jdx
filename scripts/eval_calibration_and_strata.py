#!/usr/bin/env python3
"""
Post-hoc calibration, size stratification, and per-class confidence intervals:
1. Non-fixed-anatomy & prior-residual analyses (VinDr ex-Cardiomegaly/Aorta, CheXlocalize ex-Cardiomegaly)
2. Global Holm-Bonferroni correction across H1-H4 confirmatory tests (with < 0.0001 formatting)
3. Per-class 95% image-clustered bootstrap CIs for VinDr test (M3 vs M2 Coupled IG)
4. Calibration (10-bin ECE, Brier, NLL) and fixed operating-point Sensitivity / Specificity across all 9 runs
5. Lesion-size-stratified localization and faithfulness across all 896 VinDr test instances
6. H3 cross-class box overlap and isolated-anatomy subset test (no co-occurring Aortic enlargement / Pleural thickening)
7. 300 DPI reliability & size-stratification figure (fig5) and booktabs LaTeX table (table6)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swinjdx.data.dataset import build_union_mask_and_area
from swinjdx.eval.stats import cluster_paired_ci_and_pvalue
from swinjdx.utils.config import load_class_taxonomy

OKABE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#777777",
    "dark": "#222222",
}


def format_p_floor(p: float, n_resamples: int = 9999) -> str:
    floor = 1.0 / (n_resamples + 1)
    if p <= floor + 1e-12:
        return f"< {floor:.4f}"
    return f"{p:.4f}"


def holm_bonferroni(items: list[tuple[str, float]], n_resamples: int = 9999) -> list[dict[str, Any]]:
    m = len(items)
    ordered = sorted(enumerate(items), key=lambda x: x[1][1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, (_name, p_raw)) in enumerate(ordered):
        cand = min(1.0, p_raw * (m - rank))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max

    floor = 1.0 / (n_resamples + 1)
    out: list[dict[str, Any]] = []
    for (name, p_raw), p_holm in zip(items, adjusted):
        # Apply Monte Carlo floor formatting only to permutation/bootstrap tests (~1e-4), not analytic DeLong tails.
        is_floor = (p_raw >= 0.5 * floor) and (p_raw <= floor + 1e-12)
        if is_floor:
            p_holm_str = f"< {p_holm:.4f}"
        elif p_holm < 1e-4:
            p_holm_str = f"{p_holm:.2e}"
        else:
            p_holm_str = f"{p_holm:.4f}"
        out.append({
            "hypothesis": name,
            "p_raw": float(p_raw),
            "p_raw_str": format_p_floor(p_raw, n_resamples=n_resamples) if p_raw >= 0.5 * floor else f"{p_raw:.2e}",
            "p_holm_global": float(p_holm),
            "p_holm_str": p_holm_str,
            "significant_at_0_05": bool(p_holm < 0.05),
        })
    return out


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    bin_rows: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = float(bins[b]), float(bins[b + 1])
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bin_rows.append({"bin_low": lo, "bin_high": hi, "count": 0, "mean_pred": None, "emp_rate": None})
            continue
        mp = float(y_prob[mask].mean())
        er = float(y_true[mask].mean())
        ece += (cnt / float(n)) * abs(mp - er)
        bin_rows.append({"bin_low": lo, "bin_high": hi, "count": cnt, "mean_pred": mp, "emp_rate": er})
    return float(ece), bin_rows


def sens_spec_at_operating_points(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    pos = y_true == 1
    neg = y_true == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return {"sens_at_90spec": float("nan"), "spec_at_90sens": float("nan")}
    # Threshold where Specificity >= 0.90 (90th percentile of negatives)
    thr_90spec = float(np.quantile(y_prob[neg], 0.90))
    sens_at_90spec = float((y_prob[pos] >= thr_90spec).mean())
    # Threshold where Sensitivity >= 0.90 (10th percentile of positives)
    thr_90sens = float(np.quantile(y_prob[pos], 0.10))
    spec_at_90sens = float((y_prob[neg] < thr_90sens).mean())
    return {"sens_at_90spec": sens_at_90spec, "spec_at_90sens": spec_at_90sens}


def compute_calibration_and_op(
    results_dir: Path,
    test_manifest: Path,
    powered8_idx: list[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    records = [json.loads(line) for line in test_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    gt_by_id = {r["image_id"]: np.asarray(r["multi_hot"], dtype=np.float64) for r in records}

    candidate_rids = [
        "m2_s42", "m2_s1337", "m2_s2025",
        "m3_s42", "m3_s1337", "m3_s2025",
        "m3b_cardio_s42", "m3b_cardio_s1337", "m3b_cardio_s2025",
        "m3b_pleural_s42", "m3b_pleural_s1337", "m3b_pleural_s2025",
        "m2_cnn_s42", "m2_cnn_s1337", "m2_cnn_s2025",
        "m3_cnn_s42", "m3_cnn_s1337", "m3_cnn_s2025",
        "m2_cnn640_s42", "m3_cnn640_s42",
        "gain_s42", "gain_s1337", "gain_s2025",
    ]
    run_ids = [r for r in candidate_rids if (results_dir / f"per_image_cls_scores_{r}_test_manifest.csv").is_file()]
    out: dict[str, Any] = {}
    reliability_m3_s42: dict[str, Any] = {}

    for rid in run_ids:
        df = pd.read_csv(results_dir / f"per_image_cls_scores_{rid}_test_manifest.csv")
        y_mat = np.stack([gt_by_id[str(img_id)] for img_id in df["image_id"]], axis=0)
        p_raw = np.stack([df[f"prob_c{c:02d}"].to_numpy(dtype=np.float64) for c in range(14)], axis=1)
        p_cal = np.stack([df[f"prob_cal_c{c:02d}"].to_numpy(dtype=np.float64) for c in range(14)], axis=1)
        t_val = float(df["t_val"].iloc[0])

        def _metrics_over(
            indices: list[int],
            y_arr: np.ndarray,
            p_raw_arr: np.ndarray,
            p_cal_arr: np.ndarray,
        ) -> dict[str, Any]:
            ece_raw, ece_cal, brier_raw, brier_cal, nll_raw, nll_cal, s90, sp90 = [], [], [], [], [], [], [], []
            eps = 1e-7
            for c in indices:
                yt = y_arr[:, c]
                pr = np.clip(p_raw_arr[:, c], eps, 1.0 - eps)
                pc = np.clip(p_cal_arr[:, c], eps, 1.0 - eps)
                er, _ = compute_ece(yt, pr, n_bins=10)
                ec, _ = compute_ece(yt, pc, n_bins=10)
                ece_raw.append(er)
                ece_cal.append(ec)
                brier_raw.append(float(np.mean((pr - yt) ** 2)))
                brier_cal.append(float(np.mean((pc - yt) ** 2)))
                nll_raw.append(float(-np.mean(yt * np.log(pr) + (1.0 - yt) * np.log(1.0 - pr))))
                nll_cal.append(float(-np.mean(yt * np.log(pc) + (1.0 - yt) * np.log(1.0 - pc))))
                op = sens_spec_at_operating_points(yt, pc)
                s90.append(op["sens_at_90spec"])
                sp90.append(op["spec_at_90sens"])
            return {
                "ece_uncal": round(float(np.mean(ece_raw)), 5),
                "ece_cal": round(float(np.mean(ece_cal)), 5),
                "brier_uncal": round(float(np.mean(brier_raw)), 5),
                "brier_cal": round(float(np.mean(brier_cal)), 5),
                "nll_uncal": round(float(np.mean(nll_raw)), 5),
                "nll_cal": round(float(np.mean(nll_cal)), 5),
                "sens_at_90spec": round(float(np.mean(s90)), 4),
                "spec_at_90sens": round(float(np.mean(sp90)), 4),
            }

        out[rid] = {
            "t_val": round(t_val, 4),
            "powered8": _metrics_over(powered8_idx, y_mat, p_raw, p_cal),
            "all14": _metrics_over(list(range(14)), y_mat, p_raw, p_cal),
        }

        if rid == "m3_s42":
            # Pool Powered-8 predictions to draw global reliability curve
            yt_p8 = y_mat[:, powered8_idx].ravel()
            pr_p8 = np.clip(p_raw[:, powered8_idx].ravel(), 1e-7, 1.0 - 1e-7)
            pc_p8 = np.clip(p_cal[:, powered8_idx].ravel(), 1e-7, 1.0 - 1e-7)
            e_r, b_r = compute_ece(yt_p8, pr_p8, n_bins=10)
            e_c, b_c = compute_ece(yt_p8, pc_p8, n_bins=10)
            reliability_m3_s42 = {
                "pooled_p8_ece_uncal": round(e_r, 5),
                "pooled_p8_ece_cal": round(e_c, 5),
                "bins_uncal": b_r,
                "bins_cal": b_c,
            }

    return out, reliability_m3_s42


def _merge_seed_means(
    dfs_by_seed: dict[str, pd.DataFrame],
    cols: tuple[str, ...],
    prefix: str,
    base_keys: tuple[str, ...] = ("image_id", "class_idx"),
) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    seeds = sorted(dfs_by_seed.keys())
    for sk in seeds:
        sub = dfs_by_seed[sk][list(base_keys) + list(cols)].rename(
            columns={c: f"{c}__{sk}" for c in cols}
        )
        merged = sub if merged is None else merged.merge(sub, on=list(base_keys), how="inner")
    assert merged is not None
    out = merged[list(base_keys)].copy()
    for c in cols:
        out[f"{prefix}{c}"] = merged[[f"{c}__{sk}" for sk in seeds]].mean(axis=1)
    return out


def load_vindr_pair_df(results_dir: Path) -> pd.DataFrame:
    keys = ["image_id", "class_idx", "class_name", "relative_box_area"]
    seeds = ("42", "1337", "2025")
    m2_dfs = {f"s{s}": pd.read_csv(results_dir / f"per_image_loc_scores_m2_s{s}_test_manifest.csv") for s in seeds if (results_dir / f"per_image_loc_scores_m2_s{s}_test_manifest.csv").is_file()}
    m3_dfs = {f"s{s}": pd.read_csv(results_dir / f"per_image_loc_scores_m3_s{s}_test_manifest.csv") for s in seeds if (results_dir / f"per_image_loc_scores_m3_s{s}_test_manifest.csv").is_file()}
    m3c_dfs = {f"s{s}": pd.read_csv(results_dir / f"per_image_loc_scores_m3_cnn_s{s}_test_manifest.csv") for s in seeds if (results_dir / f"per_image_loc_scores_m3_cnn_s{s}_test_manifest.csv").is_file()}

    cols = ("coupled_miou_area", "p5_miou_area", "mc_miou_area", "coupled_pointing_hr", "delta_raopc_excess")
    df = m3_dfs[min(m3_dfs.keys())][keys].copy()
    df = df.merge(_merge_seed_means(m2_dfs, cols, "m2_"), on=["image_id", "class_idx"], how="inner")
    df = df.merge(_merge_seed_means(m3_dfs, cols, "m3_"), on=["image_id", "class_idx"], how="inner")
    df = df.merge(
        _merge_seed_means(m3c_dfs, ("coupled_miou_area", "mc_miou_area", "coupled_pointing_hr"), "m3c_"),
        on=["image_id", "class_idx"],
        how="inner",
    )

    priors = pd.read_csv(results_dir / "control_spatial_priors.csv")
    pr_v = priors[(priors["dataset"] == "vindr_test") & (priors["prior_type"] == "class_mean")][
        ["image_id", "class_idx", "miou_area", "pointing_hr"]
    ].rename(columns={"miou_area": "prior_miou_area", "pointing_hr": "prior_pointing_hr"})
    df = df.merge(pr_v, on=["image_id", "class_idx"], how="left")

    occ = pd.read_csv(results_dir / "control_gt_box_occlusion.csv")
    occ_m2 = occ[occ["run_id"].isin([f"m2_s{s}" for s in seeds])].groupby(["image_id", "class_idx"], as_index=False)["prob_specificity"].mean().rename(columns={"prob_specificity": "m2_occ_spec"})
    occ_m3 = occ[occ["run_id"].isin([f"m3_s{s}" for s in seeds])].groupby(["image_id", "class_idx"], as_index=False)["prob_specificity"].mean().rename(columns={"prob_specificity": "m3_occ_spec"})
    df = df.merge(occ_m2, on=["image_id", "class_idx"], how="left").merge(occ_m3, on=["image_id", "class_idx"], how="left")
    return df


def compute_non_fixed_and_residual(results_dir: Path, vindr_df: pd.DataFrame) -> dict[str, Any]:
    fixed_vindr = {"Cardiomegaly", "Aortic enlargement"}
    non_fixed_v = vindr_df[~vindr_df["class_name"].isin(fixed_vindr)].copy()

    def _boot_prior(sub: pd.DataFrame) -> dict[str, Any]:
        miou_res = cluster_paired_ci_and_pvalue(sub, col_on="m3_coupled_miou_area", col_off="prior_miou_area", n_resamples=5000, seed=42)
        hr_res = cluster_paired_ci_and_pvalue(sub, col_on="m3_coupled_pointing_hr", col_off="prior_pointing_hr", n_resamples=5000, seed=43)
        return {
            "n_instances": len(sub),
            "n_clusters": int(sub["image_id"].nunique()),
            "prior_miou": round(float(sub["prior_miou_area"].mean()), 4),
            "prior_hr": round(float(sub["prior_pointing_hr"].mean()), 4),
            "m2_coupled_miou": round(float(sub["m2_coupled_miou_area"].mean()), 4),
            "m3_coupled_miou": round(float(sub["m3_coupled_miou_area"].mean()), 4),
            "m3_mc_miou": round(float(sub["m3_mc_miou_area"].mean()), 4),
            "m3_hr": round(float(sub["m3_coupled_pointing_hr"].mean()), 4),
            "m3c_coupled_miou": round(float(sub["m3c_coupled_miou_area"].mean()), 4),
            "m3c_hr": round(float(sub["m3c_coupled_pointing_hr"].mean()), 4),
            "residual_m3_minus_prior_miou": round(miou_res["delta"], 4),
            "residual_miou_ci95": [round(miou_res["ci95_low"], 4), round(miou_res["ci95_high"], 4)],
            "residual_miou_p": format_p_floor(miou_res["p_value"], n_resamples=5000),
            "residual_m3_minus_prior_hr": round(hr_res["delta"], 4),
            "residual_hr_ci95": [round(hr_res["ci95_low"], 4), round(hr_res["ci95_high"], 4)],
            "residual_hr_p": format_p_floor(hr_res["p_value"], n_resamples=5000),
        }

    # CheXlocalize pixel_mask all vs ex-Cardiomegaly (3-seed merged by image_id, class_idx)
    seeds = ("42", "1337", "2025")
    m2_c_dfs = {f"s{s}": pd.read_csv(results_dir / f"per_image_m7_scores_m2_s{s}_pixel_mask.csv") for s in seeds if (results_dir / f"per_image_m7_scores_m2_s{s}_pixel_mask.csv").is_file()}
    m3_c_dfs = {f"s{s}": pd.read_csv(results_dir / f"per_image_m7_scores_m3_s{s}_pixel_mask.csv") for s in seeds if (results_dir / f"per_image_m7_scores_m3_s{s}_pixel_mask.csv").is_file()}
    m3c_c_dfs = {f"s{s}": pd.read_csv(results_dir / f"per_image_m7_scores_m3_cnn_s{s}_pixel_mask.csv") for s in seeds if (results_dir / f"per_image_m7_scores_m3_cnn_s{s}_pixel_mask.csv").is_file()}
    xrv = pd.read_csv(results_dir / "control_xrv_chexlocalize.csv")
    xrv = xrv[xrv["mode"] == "pixel_mask"]
    priors = pd.read_csv(results_dir / "control_spatial_priors.csv")
    pr_c = priors[(priors["dataset"] == "chexlocalize_pixel") & (priors["prior_type"] == "class_mean")]

    cdf = m3_c_dfs[min(m3_c_dfs.keys())][["image_id", "class_idx", "class_name"]].copy()
    cdf = cdf.merge(
        _merge_seed_means(m2_c_dfs, ("coupled_miou_area",), "m2_").rename(columns={"m2_coupled_miou_area": "m2_coupled_miou"}),
        on=["image_id", "class_idx"],
    )
    cdf = cdf.merge(
        _merge_seed_means(m3_c_dfs, ("coupled_miou_area", "mc_miou_area", "coupled_pointing_hr"), "m3_").rename(
            columns={"m3_coupled_miou_area": "m3_coupled_miou", "m3_mc_miou_area": "m3_mc_miou", "m3_coupled_pointing_hr": "m3_hr"}
        ),
        on=["image_id", "class_idx"],
    )
    cdf = cdf.merge(
        _merge_seed_means(m3c_c_dfs, ("coupled_miou_area", "mc_miou_area", "coupled_pointing_hr"), "m3c_").rename(
            columns={"m3c_coupled_miou_area": "m3c_coupled_miou", "m3c_mc_miou_area": "m3c_mc_miou", "m3c_coupled_pointing_hr": "m3c_hr"}
        ),
        on=["image_id", "class_idx"],
    )
    cdf = cdf.merge(xrv[["image_id", "class_idx", "miou_area", "pointing_hr"]].rename(
        columns={"miou_area": "xrv_miou", "pointing_hr": "xrv_hr"}
    ), on=["image_id", "class_idx"])
    cdf = cdf.merge(pr_c[["image_id", "class_idx", "miou_area", "pointing_hr"]].rename(
        columns={"miou_area": "prior_miou", "pointing_hr": "prior_hr"}
    ), on=["image_id", "class_idx"])

    non_cardio_c = cdf[cdf["class_name"] != "Cardiomegaly"].copy()
    c_all_res = cluster_paired_ci_and_pvalue(cdf, col_on="m3_coupled_miou", col_off="prior_miou", n_resamples=5000, seed=44)
    c_non_res = cluster_paired_ci_and_pvalue(non_cardio_c, col_on="m3_coupled_miou", col_off="prior_miou", n_resamples=5000, seed=45)
    c_non_mc_xrv = cluster_paired_ci_and_pvalue(non_cardio_c, col_on="m3_mc_miou", col_off="xrv_miou", n_resamples=5000, seed=46)
    c_non_hr_xrv = cluster_paired_ci_and_pvalue(non_cardio_c, col_on="m3_hr", col_off="xrv_hr", n_resamples=5000, seed=47)

    return {
        "vindr_all": _boot_prior(vindr_df),
        "vindr_ex_cardio_aorta": _boot_prior(non_fixed_v),
        "chexlocalize_pixel_all": {
            "n_instances": len(cdf),
            "prior_miou": round(float(cdf["prior_miou"].mean()), 4),
            "prior_hr": round(float(cdf["prior_hr"].mean()), 4),
            "xrv_miou": round(float(cdf["xrv_miou"].mean()), 4),
            "xrv_hr": round(float(cdf["xrv_hr"].mean()), 4),
            "m3_coupled_miou": round(float(cdf["m3_coupled_miou"].mean()), 4),
            "m3_mc_miou": round(float(cdf["m3_mc_miou"].mean()), 4),
            "m3_hr": round(float(cdf["m3_hr"].mean()), 4),
            "m3c_coupled_miou": round(float(cdf["m3c_coupled_miou"].mean()), 4),
            "m3c_mc_miou": round(float(cdf["m3c_mc_miou"].mean()), 4),
            "m3c_hr": round(float(cdf["m3c_hr"].mean()), 4),
            "residual_m3_minus_prior_miou": round(c_all_res["delta"], 4),
            "residual_miou_ci95": [round(c_all_res["ci95_low"], 4), round(c_all_res["ci95_high"], 4)],
        },
        "chexlocalize_pixel_ex_cardio": {
            "n_instances": len(non_cardio_c),
            "prior_miou": round(float(non_cardio_c["prior_miou"].mean()), 4),
            "prior_hr": round(float(non_cardio_c["prior_hr"].mean()), 4),
            "xrv_miou": round(float(non_cardio_c["xrv_miou"].mean()), 4),
            "xrv_hr": round(float(non_cardio_c["xrv_hr"].mean()), 4),
            "m3_coupled_miou": round(float(non_cardio_c["m3_coupled_miou"].mean()), 4),
            "m3_mc_miou": round(float(non_cardio_c["m3_mc_miou"].mean()), 4),
            "m3_hr": round(float(non_cardio_c["m3_hr"].mean()), 4),
            "m3c_coupled_miou": round(float(non_cardio_c["m3c_coupled_miou"].mean()), 4),
            "m3c_mc_miou": round(float(non_cardio_c["m3c_mc_miou"].mean()), 4),
            "m3c_hr": round(float(non_cardio_c["m3c_hr"].mean()), 4),
            "residual_m3_minus_prior_miou": round(c_non_res["delta"], 4),
            "residual_miou_ci95": [round(c_non_res["ci95_low"], 4), round(c_non_res["ci95_high"], 4)],
            "residual_miou_p": format_p_floor(c_non_res["p_value"], n_resamples=5000),
            "m3_mc_minus_xrv_miou": round(c_non_mc_xrv["delta"], 4),
            "m3_mc_minus_xrv_ci95": [round(c_non_mc_xrv["ci95_low"], 4), round(c_non_mc_xrv["ci95_high"], 4)],
            "m3_hr_minus_xrv_hr": round(c_non_hr_xrv["delta"], 4),
            "m3_hr_minus_xrv_ci95": [round(c_non_hr_xrv["ci95_low"], 4), round(c_non_hr_xrv["ci95_high"], 4)],
        },
    }


def compute_per_class_cis(vindr_df: pd.DataFrame, class_list: list[str], powered8_idx: set[int]) -> list[dict[str, Any]]:
    rows = []
    for c_idx, c_name in enumerate(class_list):
        sub = vindr_df[vindr_df["class_idx"] == c_idx].copy()
        if len(sub) < 2:
            continue
        res = cluster_paired_ci_and_pvalue(sub, col_on="m3_coupled_miou_area", col_off="m2_coupled_miou_area", n_resamples=2000, seed=100 + c_idx)
        rows.append({
            "class_idx": c_idx,
            "class_name": c_name,
            "powered8": c_idx in powered8_idx,
            "n_instances": len(sub),
            "m2_miou": round(float(sub["m2_coupled_miou_area"].mean()), 4),
            "m3_miou": round(float(sub["m3_coupled_miou_area"].mean()), 4),
            "delta_miou": round(res["delta"], 4),
            "ci95_low": round(res["ci95_low"], 4),
            "ci95_high": round(res["ci95_high"], 4),
            "p_str": format_p_floor(res["p_value"], n_resamples=2000),
        })
    return rows


def compute_size_stratified(vindr_df: pd.DataFrame) -> list[dict[str, Any]]:
    bins = [
        ("Tiny (<1%)", 0.0, 0.01),
        ("Small (1-2%)", 0.01, 0.02),
        ("Medium (2-5%)", 0.02, 0.05),
        ("Large (>=5%)", 0.05, 1.01),
    ]
    rows = []
    for label, lo, hi in bins:
        sub = vindr_df[(vindr_df["relative_box_area"] >= lo) & (vindr_df["relative_box_area"] < hi)]
        rows.append({
            "size_bin": label,
            "n_instances": len(sub),
            "frac_of_test": round(float(len(sub) / len(vindr_df)), 4),
            "m2_coupled_miou": round(float(sub["m2_coupled_miou_area"].mean()), 4),
            "m3_coupled_miou": round(float(sub["m3_coupled_miou_area"].mean()), 4),
            "delta_coupled_miou": round(float((sub["m3_coupled_miou_area"] - sub["m2_coupled_miou_area"]).mean()), 4),
            "m3_p5_miou": round(float(sub["m3_p5_miou_area"].mean()), 4),
            "m3_mc_miou": round(float(sub["m3_mc_miou_area"].mean()), 4),
            "m3_pointing_hr": round(float(sub["m3_coupled_pointing_hr"].mean()), 4),
            "prior_miou": round(float(sub["prior_miou_area"].mean()), 4),
            "m2_occ_spec": round(float(sub["m2_occ_spec"].mean()), 4),
            "m3_occ_spec": round(float(sub["m3_occ_spec"].mean()), 4),
        })
    return rows


def compute_h3_box_overlap_and_isolated(
    results_dir: Path,
    train_manifest: Path,
    class_list: list[str],
) -> dict[str, Any]:
    # 1. Pairwise overlap on train_manifest boxes
    targets = {"Cardiomegaly": class_list.index("Cardiomegaly"), "Pleural effusion": class_list.index("Pleural effusion")}
    inter_counts = {t: np.zeros(len(class_list), dtype=np.float64) for t in targets}
    union_counts = {t: np.zeros(len(class_list), dtype=np.float64) for t in targets}
    target_area_when_co = {t: np.zeros(len(class_list), dtype=np.float64) for t in targets}
    co_imgs = {t: np.zeros(len(class_list), dtype=np.int64) for t in targets}

    with train_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            boxes = rec.get("boxes") or []
            if not boxes:
                continue
            mask, has_box, _ = build_union_mask_and_area(boxes, class_list, image_size=448, box_coord_size=448)
            mb = mask > 0.5
            for t_name, t_idx in targets.items():
                if has_box[t_idx] < 0.5:
                    continue
                tm = mb[t_idx]
                t_area = float(tm.sum())
                for c_idx in range(len(class_list)):
                    if c_idx == t_idx or has_box[c_idx] < 0.5:
                        continue
                    cm = mb[c_idx]
                    co_imgs[t_name][c_idx] += 1
                    inter_counts[t_name][c_idx] += float(np.sum(tm & cm))
                    union_counts[t_name][c_idx] += float(np.sum(tm | cm))
                    target_area_when_co[t_name][c_idx] += t_area

    overlap_summary: dict[str, Any] = {}
    for t_name in targets:
        top = []
        for c_idx, c_name in enumerate(class_list):
            if co_imgs[t_name][c_idx] == 0:
                continue
            iou = inter_counts[t_name][c_idx] / max(1.0, union_counts[t_name][c_idx])
            cont = inter_counts[t_name][c_idx] / max(1.0, target_area_when_co[t_name][c_idx])
            top.append({
                "other_class": c_name,
                "co_occurring_train_images": int(co_imgs[t_name][c_idx]),
                "mean_pairwise_iou": round(float(iou), 4),
                "target_box_covered_frac": round(float(cont), 4),
            })
        top.sort(key=lambda r: r["mean_pairwise_iou"], reverse=True)
        overlap_summary[t_name] = top[:5]

    # 2. Isolated test subset (3-seed merged by image_id, class_idx)
    seeds = ("42", "1337", "2025")
    m2_dfs = {f"s{s}": pd.read_csv(results_dir / f"per_image_loc_scores_m2_s{s}_test_manifest.csv") for s in seeds if (results_dir / f"per_image_loc_scores_m2_s{s}_test_manifest.csv").is_file()}
    m3bc_dfs = {f"s{s}": pd.read_csv(results_dir / f"per_image_loc_scores_m3b_cardio_s{s}_test_manifest.csv") for s in seeds if (results_dir / f"per_image_loc_scores_m3b_cardio_s{s}_test_manifest.csv").is_file()}
    m3bp_dfs = {f"s{s}": pd.read_csv(results_dir / f"per_image_loc_scores_m3b_pleural_s{s}_test_manifest.csv") for s in seeds if (results_dir / f"per_image_loc_scores_m3b_pleural_s{s}_test_manifest.csv").is_file()}

    base_df = m2_dfs[min(m2_dfs.keys())]
    by_img = base_df.groupby("image_id")["class_name"].apply(set).to_dict()
    m2_mean_df = _merge_seed_means(m2_dfs, ("coupled_miou_area",), "m2_")
    m3bc_mean_df = _merge_seed_means(m3bc_dfs, ("coupled_miou_area",), "m3b_")
    m3bp_mean_df = _merge_seed_means(m3bp_dfs, ("coupled_miou_area",), "m3b_")

    c_keys = base_df[base_df["class_name"] == "Cardiomegaly"][["image_id", "class_idx"]]
    cdf = c_keys.merge(m2_mean_df, on=["image_id", "class_idx"]).merge(m3bc_mean_df, on=["image_id", "class_idx"])
    cdf = cdf.rename(columns={"m2_coupled_miou_area": "m2", "m3b_coupled_miou_area": "m3b"})
    cdf_iso = cdf[cdf["image_id"].map(lambda i: "Aortic enlargement" not in by_img[i])].copy()
    c_iso_stat = cluster_paired_ci_and_pvalue(cdf_iso, col_on="m3b", col_off="m2", n_resamples=5000, seed=51)

    p_keys = base_df[base_df["class_name"] == "Pleural effusion"][["image_id", "class_idx"]]
    pdf = p_keys.merge(m2_mean_df, on=["image_id", "class_idx"]).merge(m3bp_mean_df, on=["image_id", "class_idx"])
    pdf = pdf.rename(columns={"m2_coupled_miou_area": "m2", "m3b_coupled_miou_area": "m3b"})
    pdf_iso = pdf[pdf["image_id"].map(lambda i: "Pleural thickening" not in by_img[i])].copy()
    p_iso_stat = cluster_paired_ci_and_pvalue(pdf_iso, col_on="m3b", col_off="m2", n_resamples=5000, seed=52)

    return {
        "train_box_overlap_top5": overlap_summary,
        "isolated_test_subsets": {
            "cardiomegaly_no_aortic_enlargement": {
                "n_instances": len(cdf_iso),
                "m2_miou": round(float(cdf_iso["m2"].mean()), 4),
                "m3b_miou": round(float(cdf_iso["m3b"].mean()), 4),
                "delta": round(c_iso_stat["delta"], 4),
                "ci95": [round(c_iso_stat["ci95_low"], 4), round(c_iso_stat["ci95_high"], 4)],
                "p_str": format_p_floor(c_iso_stat["p_value"], n_resamples=5000),
            },
            "pleural_effusion_no_pleural_thickening": {
                "n_instances": len(pdf_iso),
                "m2_miou": round(float(pdf_iso["m2"].mean()), 4),
                "m3b_miou": round(float(pdf_iso["m3b"].mean()), 4),
                "delta": round(p_iso_stat["delta"], 4),
                "ci95": [round(p_iso_stat["ci95_low"], 4), round(p_iso_stat["ci95_high"], 4)],
                "p_str": format_p_floor(p_iso_stat["p_value"], n_resamples=5000),
            },
        },
    }


def plot_fig5(
    reliability: dict[str, Any],
    cal_summary: dict[str, Any],
    size_rows: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9))

    # Panel A: Reliability curve (M3 s42 Powered-8 pooled)
    b_uncal = [r for r in reliability["bins_uncal"] if r["count"] > 0]
    b_cal = [r for r in reliability["bins_cal"] if r["count"] > 0]
    ax1.plot([0, 1], [0, 1], ":", color="#222222", linewidth=1.4, label="Perfect calibration")
    ax1.plot(
        [r["mean_pred"] for r in b_uncal],
        [r["emp_rate"] for r in b_uncal],
        "o--",
        color=OKABE["grey"],
        linewidth=1.8,
        markersize=5.5,
        label=f"Uncalibrated M3 s42 (macro ECE={cal_summary['m3_s42']['powered8']['ece_uncal']:.4f})",
    )
    ax1.plot(
        [r["mean_pred"] for r in b_cal],
        [r["emp_rate"] for r in b_cal],
        "s-",
        color=OKABE["blue"],
        linewidth=2.0,
        markersize=5.8,
        label=f"Temp-scaled T={cal_summary['m3_s42']['t_val']:.3f} (macro ECE={cal_summary['m3_s42']['powered8']['ece_cal']:.4f})",
    )
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Mean Predicted Probability (Powered-8, VinDr Test)")
    ax1.set_ylabel("Empirical Positive Rate")
    ax1.set_title("(A) Calibration Reliability Diagram (Swin-T M3)")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.3)
    ax1.grid(True, linestyle=":", alpha=0.45)

    # Panel B: Size-stratified mIoU
    x = np.arange(len(size_rows))
    w = 0.25
    m2_v = [r["m2_coupled_miou"] for r in size_rows]
    m3_v = [r["m3_coupled_miou"] for r in size_rows]
    pr_v = [r["prior_miou"] for r in size_rows]

    ax2.bar(x - w, m2_v, width=w, color="#999999", label="M2 Baseline (Coupled IG)")
    ax2.bar(x, m3_v, width=w, color=OKABE["blue"], label="M3 Guided (Coupled IG)")
    ax2.bar(x + w, pr_v, width=w, color=OKABE["orange"], label="Static Class-Mean Box Prior")

    for i in range(len(size_rows)):
        ax2.text(x[i] - w, m2_v[i] + 0.01, f"{m2_v[i]:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax2.text(x[i], m3_v[i] + 0.01, f"{m3_v[i]:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=OKABE["blue"])
        ax2.text(x[i] + w, pr_v[i] + 0.01, f"{pr_v[i]:.2f}", ha="center", va="bottom", fontsize=7.5, color=OKABE["orange"])

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{r['size_bin'].replace('>=', chr(8805))}\n(n={r['n_instances']})" for r in size_rows], fontsize=8.4)
    ax2.set_ylim(0.0, 0.56)
    ax2.set_ylabel("Mean Area-Matched mIoU (VinDr Test)")
    ax2.set_title("(B) Localization Stratified by Relative Lesion Area")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.2)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig5_calibration_and_size_stratification.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig5_calibration_and_size_stratification.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_table6(
    latex_dir: Path,
    cal_summary: dict[str, Any],
    size_rows: list[dict[str, Any]],
    non_fixed: dict[str, Any],
) -> None:
    va = non_fixed["vindr_all"]
    vn = non_fixed["vindr_ex_cardio_aorta"]
    cn = non_fixed["chexlocalize_pixel_ex_cardio"]

    def _mean_cal(prefix: str) -> tuple[dict[str, float], int]:
        rows = [cal_summary[f"{prefix}_s{s}"]["powered8"] for s in ("42", "1337", "2025") if f"{prefix}_s{s}" in cal_summary]
        keys = ("ece_uncal", "ece_cal", "brier_cal", "sens_at_90spec", "spec_at_90sens")
        return {k: float(np.mean([r[k] for r in rows])) for k in keys}, len(rows)

    m2c_s, m2_n = _mean_cal("m2")
    m3c_s, m3_n = _mean_cal("m3")
    p_res_raw = str(vn["residual_miou_p"])
    p_res_tex = p_res_raw if p_res_raw.startswith("<") else f"= {p_res_raw}"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Non-fixed-anatomy residual analysis, lesion-size stratification, and Powered-8 calibration / operating-point metrics (3-seed mean) on VinDr-CXR and CheXlocalize test splits.}",
        r"\label{tab:nonfixed_calibration}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Subset / Stratum & $n$ & Static Prior mIoU / HR & M2 mIoU & M3 Swin-T mIoU / HR & M3c ConvNeXt-T & Residual / Note \\",
        r"\midrule",
        f"VinDr All Lesions & {va['n_instances']} & {va['prior_miou']:.4f} / {va['prior_hr']:.3f} & {va['m2_coupled_miou']:.4f} & {va['m3_coupled_miou']:.4f} / {va['m3_hr']:.3f} & {va['m3c_coupled_miou']:.4f} & M3$-$Prior HR {va['residual_m3_minus_prior_hr']:+.3f} \\\\",
        f"VinDr Non-Fixed (ex-Cardio/Aorta) & {vn['n_instances']} & {vn['prior_miou']:.4f} / {vn['prior_hr']:.3f} & {vn['m2_coupled_miou']:.4f} & {vn['m3_coupled_miou']:.4f} / {vn['m3_hr']:.3f} & {vn['m3c_coupled_miou']:.4f} & M3$-$Prior mIoU {vn['residual_m3_minus_prior_miou']:+.4f} ($p {p_res_tex}$) \\\\",
        f"CheXlocalize Non-Cardio (Pixel) & {cn['n_instances']} & {cn['prior_miou']:.4f} / {cn['prior_hr']:.3f} & --- & {cn['m3_coupled_miou']:.4f} / {cn['m3_hr']:.3f} & {cn['m3c_coupled_miou']:.4f} & XRV {cn['xrv_miou']:.4f} / {cn['xrv_hr']:.3f}; $M_c$ {cn['m3_mc_miou']:.4f} \\\\",
        r"\midrule",
    ]
    for r in size_rows:
        sb = r["size_bin"].replace("(<1%)", r"($<1\%$)").replace("(>=5%)", r"($\ge 5\%$)").replace("(1-2%)", r"(1-2\%)").replace("(2-5%)", r"(2-5\%)")
        lines.append(
            f"Size: {sb} & {r['n_instances']} & {r['prior_miou']:.4f} / --- & {r['m2_coupled_miou']:.4f} & {r['m3_coupled_miou']:.4f} / {r['m3_pointing_hr']:.3f} & --- & Occl. Spec. {r['m2_occ_spec']:.3f} $\\to$ {r['m3_occ_spec']:.3f} \\\\"
        )
    lines.extend([
        r"\midrule",
        f"Calibration (M2 {m2_n}s Powered-8) & 1500 & \\multicolumn{{2}}{{c}}{{ECE: {m2c_s['ece_uncal']:.4f} $\\to$ {m2c_s['ece_cal']:.4f}}} & Brier: {m2c_s['brier_cal']:.4f} & Sens@90Spec: {m2c_s['sens_at_90spec']:.3f} & Spec@90Sens: {m2c_s['spec_at_90sens']:.3f} \\\\",
        f"Calibration (M3 {m3_n}s Powered-8) & 1500 & \\multicolumn{{2}}{{c}}{{ECE: {m3c_s['ece_uncal']:.4f} $\\to$ {m3c_s['ece_cal']:.4f}}} & Brier: {m3c_s['brier_cal']:.4f} & Sens@90Spec: {m3c_s['sens_at_90spec']:.3f} & Spec@90Sens: {m3c_s['spec_at_90sens']:.3f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    latex_dir.mkdir(parents=True, exist_ok=True)
    (latex_dir / "table6_calibration_and_stratified.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute calibration, size-stratified metrics, and per-class CIs.")
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/class_taxonomy.yaml"))
    parser.add_argument("--train-manifest", type=Path, default=Path("data/processed/train_manifest.jsonl"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/processed/test_manifest.jsonl"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    tax = load_class_taxonomy(str(args.taxonomy))
    class_list = list(tax["local_classes"])
    stats_summary = json.loads((args.results_dir / "confirmatory_stats_summary.json").read_text(encoding="utf-8"))
    powered8_idx = list(stats_summary["tier1_h2_auroc_ni"]["primary_class_indices"])

    print("[1/6] Loading paired VinDr test dataframes...", flush=True)
    vindr_df = load_vindr_pair_df(args.results_dir)

    print("[2/6] Non-fixed-anatomy & prior-residual tests...", flush=True)
    non_fixed = compute_non_fixed_and_residual(args.results_dir, vindr_df)

    print("[3/6] Global Holm-Bonferroni correction across H1-H4...", flush=True)
    h1 = stats_summary["tier1_h1_vindr_loc"]
    h2 = stats_summary["tier1_h2_auroc_ni"]
    h3 = stats_summary["tier2_h3_m3b_transfer"]
    h4 = stats_summary["tier2_h4_chexlocalize"]
    p_h3_cardio = (
        float(h3["cardiomegaly_coupled"]["p_value"])
        if h3["cardiomegaly_coupled"].get("all_seeds_positive", h3["cardiomegaly_coupled"].get("both_seeds_positive", True))
        else 1.0
    )
    p_h3_pleural = (
        float(h3["pleural_effusion_coupled"]["p_value"])
        if h3["pleural_effusion_coupled"].get("all_seeds_positive", h3["pleural_effusion_coupled"].get("both_seeds_positive", True))
        else 1.0
    )
    global_holm = holm_bonferroni([
        ("H1_vindr_coupled_miou", float(h1["coupled_miou_area"]["p_value"])),
        ("H1_vindr_p5_only_miou", float(h1["p5_miou_area"]["p_value"])),
        ("H1_vindr_delta_raopc", float(h1["delta_raopc_excess"]["p_value"])),
        ("H2_vindr_powered8_auroc_ni_delong", float(h2.get("macro_p_delong_ni", h2["macro_p_delong"]))),
        ("H3_m3b_cardiomegaly", p_h3_cardio),
        ("H3_m3b_pleural_effusion", p_h3_pleural),
        ("H4_chexlocalize_pixel", float(h4["pixel_mask"]["coupled_miou_area"]["p_value"])),
        ("H4_chexlocalize_box2box", float(h4["box2box"]["coupled_miou_area"]["p_value"])),
    ])
    for row in global_holm:
        if row["hypothesis"] == "H3_m3b_pleural_effusion":
            row["p_pooled_unweighted"] = float(h3["pleural_effusion_coupled"]["p_value"])
            row["all_seeds_positive"] = bool(h3["pleural_effusion_coupled"].get("all_seeds_positive", False))

    print("[4/6] Per-class 95% cluster-bootstrap CIs & size stratification...", flush=True)
    per_class_cis = compute_per_class_cis(vindr_df, class_list, set(powered8_idx))
    size_rows = compute_size_stratified(vindr_df)

    print("[5/6] Calibration (ECE/Brier/NLL/Sens/Spec) & H3 box overlap...", flush=True)
    cal_summary, reliability_m3_s42 = compute_calibration_and_op(args.results_dir, args.test_manifest, powered8_idx)
    h3_overlap = compute_h3_box_overlap_and_isolated(args.results_dir, args.train_manifest, class_list)

    audit = {
        "non_fixed_and_prior_residual": non_fixed,
        "global_holm_h1_to_h4": global_holm,
        "h2_superiority_p_delong": float(h2["macro_p_delong"]),
        "vindr_per_class_cis": per_class_cis,
        "size_stratified_vindr": size_rows,
        "calibration_and_operating_points": cal_summary,
        "reliability_m3_s42_powered8": reliability_m3_s42,
        "h3_overlap_and_isolated_subsets": h3_overlap,
    }
    (args.results_dir / "phase1_reviewer_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("[6/6] Rendering Fig 5 & Table 6...", flush=True)
    plot_fig5(reliability_m3_s42, cal_summary, size_rows, args.results_dir / "figures")
    write_table6(args.results_dir / "latex_tables", cal_summary, size_rows, non_fixed)
    print("DONE: Calibration and stratification evaluation complete.", flush=True)


if __name__ == "__main__":
    main()
