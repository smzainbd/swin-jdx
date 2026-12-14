#!/usr/bin/env python3
"""
scripts/make_tables.py — DUA-Safe Deterministic Table Builder from Saved Per-Image Scores.

CRITICAL DUA COMPLIANCE GUARDRAIL:
Per-image CSV files in `results/` (`per_image_cls_scores_*.csv` and `per_image_loc_scores_*.csv`)
MUST contain ONLY `image_id`, `run_id`, `seed`, `class_idx`, and predicted scores/metrics
(NEVER raw ground-truth labels, boxes, or masks).

Joins `per_image_cls_scores_*.csv` at runtime against the private, gitignored
`data/processed/test_manifest.jsonl` to produce:
  - `results/table1_classification.csv` (powered-8 & all-14 macro-AUROC per run_id)
  - `results/table2_localization.csv` (coupled / P5-only / M_c / Grad-CAM mIoU, AUPRC, Pointing HR, AOPC)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


PROHIBITED_GT_COLUMNS = frozenset({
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
})


DEFAULT_POWERED_8 = [
    "Aortic enlargement",
    "Cardiomegaly",
    "Pulmonary fibrosis",
    "Pleural thickening",
    "Pleural effusion",
    "Lung Opacity",
    "Nodule/Mass",
    "Other lesion",
]


def validate_dua_safe_score_csv(df: pd.DataFrame, filepath: str = "<dataframe>") -> None:
    """Verify that a results CSV contains zero prohibited ground-truth columns."""
    lower_map = {c.lower(): c for c in df.columns}
    violations = [lower_map[k] for k in PROHIBITED_GT_COLUMNS if k in lower_map]
    if violations:
        raise ValueError(
            f"DUA VIOLATION in {filepath}: found prohibited ground-truth columns {violations}. "
            "Per-image CSVs in results/ must store ONLY image_id, model/seed identifiers, and "
            "predicted scores/metrics."
        )


def load_private_manifest_matrix(manifest_jsonl_path: str) -> tuple[list[str], np.ndarray]:
    """Load `(image_ids, multi_hot_matrix)` from private gitignored manifest JSONL."""
    iids: list[str] = []
    ys: list[list[int]] = []
    with open(manifest_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            iids.append(str(rec["image_id"]))
            ys.append([int(v) for v in rec["multi_hot"]])
    return iids, np.asarray(ys, dtype=np.int32)


def _fast_auc_fallback(y_true_1d: np.ndarray, y_score_1d: np.ndarray) -> float:
    from scipy.stats import rankdata

    y = np.asarray(y_true_1d, dtype=int)
    s = np.asarray(y_score_1d, dtype=float)
    pos = y == 1
    n_pos = int(np.sum(pos))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _paired_metric_comparison(
    dfs_on: dict[str, pd.DataFrame] | pd.DataFrame,
    dfs_off: dict[str, pd.DataFrame] | pd.DataFrame,
    metric: str,
    df_on_1337: pd.DataFrame | None = None,
    df_off_1337: pd.DataFrame | None = None,
    class_filter: str | None = None,
    n_resamples: int = 9999,
) -> dict[str, Any] | None:
    """Run paired multi-seed (1..N seeds) cluster bootstrap + per-seed positivity on DUA-safe CSVs."""
    from swinjdx.eval.stats import check_multi_seed_consistency, cluster_paired_ci_and_pvalue

    if isinstance(dfs_on, pd.DataFrame):
        on_map = {"s42": dfs_on}
        if df_on_1337 is not None:
            on_map["s1337"] = df_on_1337
    else:
        on_map = dict(dfs_on)

    if isinstance(dfs_off, pd.DataFrame):
        off_map = {"s42": dfs_off}
        if df_off_1337 is not None:
            off_map["s1337"] = df_off_1337
    else:
        off_map = dict(dfs_off)

    on_map = {k: v for k, v in on_map.items() if v is not None and metric in v.columns}
    off_map = {k: v for k, v in off_map.items() if v is not None and metric in v.columns}
    if not on_map or not off_map:
        return None

    key_cols = ["image_id", "class_idx"]

    def _prep(df: pd.DataFrame) -> pd.DataFrame:
        sub = df.copy()
        if class_filter is not None and "class_name" in sub.columns:
            sub = sub[sub["class_name"] == class_filter]
        return sub[key_cols + [metric]].dropna()

    merged: pd.DataFrame | None = None
    on_cols: dict[str, str] = {}
    for sk, df in sorted(on_map.items()):
        col = f"on_{sk}"
        on_cols[sk] = col
        part = _prep(df).rename(columns={metric: col})
        merged = part if merged is None else merged.merge(part, on=key_cols, how="inner")

    off_cols: dict[str, str] = {}
    for sk, df in sorted(off_map.items()):
        col = f"off_{sk}"
        off_cols[sk] = col
        part = _prep(df).rename(columns={metric: col})
        merged = part if merged is None else merged.merge(part, on=key_cols, how="inner")

    if merged is None or merged.empty:
        return None

    scores_on_by_seed = {sk: merged[col].to_numpy(dtype=float) for sk, col in on_cols.items()}
    scores_off_by_seed = {sk: merged[col].to_numpy(dtype=float) for sk, col in off_cols.items()}
    cons = check_multi_seed_consistency(scores_on_by_seed, scores_off_by_seed)

    pair_df = pd.DataFrame({
        "image_id": merged["image_id"],
        "score_on": cons["model_mean_scores"],
        "score_off": cons["off_mean_scores"],
    })
    ci_res = cluster_paired_ci_and_pvalue(pair_df, n_resamples=n_resamples, seed=42)
    per_seed_on_means = {sk: float(np.mean(arr)) for sk, arr in scores_on_by_seed.items()}
    per_seed_off_means = {sk: float(np.mean(arr)) for sk, arr in scores_off_by_seed.items()}

    ci_res.update({
        "mean_on": float(pair_df["score_on"].mean()),
        "mean_off": float(pair_df["score_off"].mean()),
        "n_seeds_on": cons["n_seeds_on"],
        "n_seeds_off": cons["n_seeds_off"],
        "all_seeds_positive": bool(cons["all_seeds_positive"]),
        "both_seeds_positive": bool(cons["all_seeds_positive"]),
        "per_seed_mean_on": per_seed_on_means,
        "per_seed_mean_off": per_seed_off_means,
        **cons["deltas_vs_off"],
        **cons["deltas_matched"],
    })
    return ci_res


def _load_cls_probs_aligned(
    df: pd.DataFrame,
    gt_lookup: dict[str, np.ndarray],
    n_classes: int,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    prob_cols = [f"prob_c{c:02d}" for c in range(n_classes)]
    iids, y_rows, p_rows = [], [], []
    for row in df.sort_values("image_id").itertuples(index=False):
        iid = str(row.image_id)
        if iid in gt_lookup:
            iids.append(iid)
            y_rows.append(gt_lookup[iid])
            p_rows.append([float(getattr(row, col)) for col in prob_cols])
    return iids, np.asarray(y_rows, dtype=int), np.asarray(p_rows, dtype=float)


def _collect_seed_dfs(
    by_run: dict[str, Any],
    prefix: str,
    seeds: tuple[str, ...] = ("42", "1337", "2025"),
    mode: str | None = None,
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for sd in seeds:
        rid = f"{prefix}_s{sd}"
        key = (rid, mode) if mode is not None else rid
        if key in by_run:
            out[f"s{sd}"] = by_run[key]
    return out


def compute_confirmatory_stats(
    results_dir: Path,
    private_manifest: Path,
    taxonomy_path: Path,
    n_resamples: int = 9999,
) -> dict[str, Any] | None:
    """Compute confirmatory H1-H4 + M3c + 640px + GAIN statistics across all available seeds."""
    from swinjdx.eval.stats import (
        evaluate_m3b_dual_anatomy_holm,
        holm_stepdown_tier2_gate,
        paired_auroc_ci_and_delong,
    )
    from swinjdx.utils.config import load_class_taxonomy

    cls_by_run: dict[str, pd.DataFrame] = {}
    for fp in sorted(glob.glob(str(results_dir / "per_image_cls_scores_*.csv"))):
        df = pd.read_csv(fp)
        rid = str(df["run_id"].iloc[0]) if "run_id" in df.columns else Path(fp).stem
        cls_by_run[rid] = df

    loc_by_run: dict[str, pd.DataFrame] = {}
    for fp in sorted(glob.glob(str(results_dir / "per_image_loc_scores_*.csv"))):
        df = pd.read_csv(fp)
        rid = str(df["run_id"].iloc[0]) if "run_id" in df.columns else Path(fp).stem
        loc_by_run[rid] = df

    m7_by_run_mode: dict[tuple[str, str], pd.DataFrame] = {}
    for fp in sorted(glob.glob(str(results_dir / "per_image_m7_scores_*.csv"))):
        df = pd.read_csv(fp)
        rid = str(df["run_id"].iloc[0])
        mode = str(df["mode"].iloc[0])
        m7_by_run_mode[(rid, mode)] = df

    m2_loc = _collect_seed_dfs(loc_by_run, "m2")
    m3_loc = _collect_seed_dfs(loc_by_run, "m3")
    if not m2_loc or not m3_loc:
        return None

    summary: dict[str, Any] = {}

    # Tier-1 H1 (VinDr localization & faithfulness, 3-seed)
    h1_res: dict[str, Any] = {}
    for metric in ("coupled_miou_area", "p5_miou_area", "mc_miou_area", "gradcam_miou_area", "delta_raopc_excess"):
        comp = _paired_metric_comparison(m3_loc, m2_loc, metric, n_resamples=n_resamples)
        if comp is not None:
            h1_res[metric] = comp
    summary["tier1_h1_vindr_loc"] = h1_res

    def _run_delong_pair(on_prefix: str, off_prefix: str, powered_idx: list[int], gt_lookup: dict[str, np.ndarray], n_cls: int) -> dict[str, Any] | None:
        on_dfs = _collect_seed_dfs(cls_by_run, on_prefix)
        off_dfs = _collect_seed_dfs(cls_by_run, off_prefix)
        if not on_dfs or not off_dfs:
            return None
        ref_iids: list[str] | None = None
        y_true_ref: np.ndarray | None = None
        on_arrs, off_arrs = [], []
        for sk in sorted(on_dfs.keys()):
            iids, yt, pr = _load_cls_probs_aligned(on_dfs[sk], gt_lookup, n_cls)
            if ref_iids is None:
                ref_iids, y_true_ref = iids, yt
            else:
                assert iids == ref_iids, f"Image ID mismatch for {on_prefix}_{sk}"
            on_arrs.append(pr)
        for sk in sorted(off_dfs.keys()):
            iids, _, pr = _load_cls_probs_aligned(off_dfs[sk], gt_lookup, n_cls)
            assert iids == ref_iids, f"Image ID mismatch for {off_prefix}_{sk}"
            off_arrs.append(pr)
        if y_true_ref is None or len(y_true_ref) == 0:
            return None
        return paired_auroc_ci_and_delong(
            y_true=y_true_ref,
            y_score_on=np.stack(on_arrs, axis=0),
            y_score_off=np.stack(off_arrs, axis=0),
            powered_class_indices=powered_idx,
            ni_margin=-0.02,
            n_resamples=n_resamples,
            seed=42,
        )

    # Tier-1 H2 (VinDr AUROC NI, 3-seed) + K=7 (n>=30) sensitivity
    h2_res = None
    if private_manifest.is_file():
        tax = load_class_taxonomy(str(taxonomy_path))
        class_list = list(tax["local_classes"])
        powered_names = set(tax.get("powered_8_classes", DEFAULT_POWERED_8))
        powered_idx = [i for i, c in enumerate(class_list) if c in powered_names]
        gt_iids, gt_mat = load_private_manifest_matrix(str(private_manifest))
        gt_lookup = {iid: gt_mat[i] for i, iid in enumerate(gt_iids)}

        h2_res = _run_delong_pair("m3", "m2", powered_idx, gt_lookup, len(class_list))
        if h2_res is not None:
            summary["tier1_h2_auroc_ni"] = h2_res

        # Sensitivity check strictly excluding Other lesion (n=27 < 30) -> K=7
        powered7_idx = [i for i in powered_idx if class_list[i] != "Other lesion"]
        h2_k7 = _run_delong_pair("m3", "m2", powered7_idx, gt_lookup, len(class_list))
        if h2_k7 is not None:
            summary["tier1_h2_k7_n30_sensitivity"] = h2_k7

        # ConvNeXt-T 3-seed DeLong & GAIN vs M3 / M2 3-seed DeLong
        m3c_dl = _run_delong_pair("m3_cnn", "m2_cnn", powered_idx, gt_lookup, len(class_list))
        if m3c_dl is not None:
            summary["m3c_cnn_auroc_delong"] = m3c_dl
        gain_vs_m3 = _run_delong_pair("gain", "m3", powered_idx, gt_lookup, len(class_list))
        if gain_vs_m3 is not None:
            summary["gain_vs_m3_auroc_delong"] = gain_vs_m3
        gain_vs_m2 = _run_delong_pair("gain", "m2", powered_idx, gt_lookup, len(class_list))
        if gain_vs_m2 is not None:
            summary["gain_vs_m2_auroc_delong"] = gain_vs_m2

    # Tier-2 H3 (M3b held-out anatomy transfer, 3-seed)
    h3_res: dict[str, Any] = {}
    m3b_cardio = _collect_seed_dfs(loc_by_run, "m3b_cardio")
    if m3b_cardio:
        cardio_comp = _paired_metric_comparison(
            m3b_cardio, m2_loc, "coupled_miou_area", class_filter="Cardiomegaly", n_resamples=n_resamples
        )
        if cardio_comp is not None:
            h3_res["cardiomegaly_coupled"] = cardio_comp
        cardio_p5 = _paired_metric_comparison(
            m3b_cardio, m2_loc, "p5_miou_area", class_filter="Cardiomegaly", n_resamples=n_resamples
        )
        if cardio_p5 is not None:
            h3_res["cardiomegaly_p5_only"] = cardio_p5

    m3b_pleural = _collect_seed_dfs(loc_by_run, "m3b_pleural")
    if m3b_pleural:
        pleural_comp = _paired_metric_comparison(
            m3b_pleural, m2_loc, "coupled_miou_area", class_filter="Pleural effusion", n_resamples=n_resamples
        )
        if pleural_comp is not None:
            h3_res["pleural_effusion_coupled"] = pleural_comp
        pleural_p5 = _paired_metric_comparison(
            m3b_pleural, m2_loc, "p5_miou_area", class_filter="Pleural effusion", n_resamples=n_resamples
        )
        if pleural_p5 is not None:
            h3_res["pleural_effusion_p5_only"] = pleural_p5

    if "cardiomegaly_coupled" in h3_res:
        pleural_c = h3_res.get("pleural_effusion_coupled")
        h3_res["holm_dual_anatomy"] = evaluate_m3b_dual_anatomy_holm(
            cardio_p_value=h3_res["cardiomegaly_coupled"]["p_value"],
            cardio_both_seeds_positive=h3_res["cardiomegaly_coupled"]["all_seeds_positive"],
            pleural_p_value=(pleural_c["p_value"] if pleural_c else None),
            pleural_both_seeds_positive=(pleural_c["all_seeds_positive"] if pleural_c else True),
        )
    if h3_res:
        summary["tier2_h3_m3b_transfer"] = h3_res

    # Tier-2 H4 (CheXlocalize external zero-shot, 3-seed)
    h4_res: dict[str, Any] = {}
    for mode in ("pixel_mask", "box2box"):
        m3_m7 = _collect_seed_dfs(m7_by_run_mode, "m3", mode=mode)
        m2_m7 = _collect_seed_dfs(m7_by_run_mode, "m2", mode=mode)
        if m3_m7 and m2_m7:
            mode_dict: dict[str, Any] = {}
            for metric in ("coupled_miou_area", "p5_miou_area", "mc_miou_area"):
                comp = _paired_metric_comparison(m3_m7, m2_m7, metric, n_resamples=n_resamples)
                if comp is not None:
                    mode_dict[metric] = comp
            h4_res[mode] = mode_dict
    if h4_res:
        summary["tier2_h4_chexlocalize"] = h4_res

    # M3c ConvNeXt-Tiny CNN control (3-seed)
    cnn_res: dict[str, Any] = {}
    m3_cnn_loc = _collect_seed_dfs(loc_by_run, "m3_cnn")
    m2_cnn_loc = _collect_seed_dfs(loc_by_run, "m2_cnn")
    if m3_cnn_loc and m2_cnn_loc:
        for metric in ("coupled_miou_area", "p5_miou_area", "mc_miou_area", "delta_raopc_excess"):
            comp = _paired_metric_comparison(m3_cnn_loc, m2_cnn_loc, metric, n_resamples=n_resamples)
            if comp is not None:
                cnn_res[f"vindr_{metric}"] = comp
    for mode in ("pixel_mask", "box2box"):
        m3_cnn_m7 = _collect_seed_dfs(m7_by_run_mode, "m3_cnn", mode=mode)
        m2_cnn_m7 = _collect_seed_dfs(m7_by_run_mode, "m2_cnn", mode=mode)
        if m3_cnn_m7 and m2_cnn_m7:
            for metric in ("coupled_miou_area", "mc_miou_area"):
                comp = _paired_metric_comparison(m3_cnn_m7, m2_cnn_m7, metric, n_resamples=n_resamples)
                if comp is not None:
                    key = "chexlocalize_pixel_coupled_miou_area" if (mode == "pixel_mask" and metric == "coupled_miou_area") else f"chexlocalize_{mode}_{metric}"
                    cnn_res[key] = comp
    if cnn_res:
        summary["m3c_cnn_control"] = cnn_res

    # 640px ConvNeXt-Tiny resolution ablation (s42)
    cnn640_res: dict[str, Any] = {}
    if "m3_cnn640_s42" in loc_by_run and "m2_cnn640_s42" in loc_by_run:
        for metric in ("coupled_miou_area", "p5_miou_area", "mc_miou_area", "delta_raopc_excess", "delta_aopc_logit_excess"):
            comp = _paired_metric_comparison(
                {"s42": loc_by_run["m3_cnn640_s42"]},
                {"s42": loc_by_run["m2_cnn640_s42"]},
                metric,
                n_resamples=n_resamples,
            )
            if comp is not None:
                cnn640_res[f"vindr_{metric}"] = comp
    for mode in ("pixel_mask", "box2box"):
        if ("m3_cnn640_s42", mode) in m7_by_run_mode and ("m2_cnn640_s42", mode) in m7_by_run_mode:
            for metric in ("coupled_miou_area", "mc_miou_area"):
                comp = _paired_metric_comparison(
                    {"s42": m7_by_run_mode[("m3_cnn640_s42", mode)]},
                    {"s42": m7_by_run_mode[("m2_cnn640_s42", mode)]},
                    metric,
                    n_resamples=n_resamples,
                )
                if comp is not None:
                    cnn640_res[f"chexlocalize_{mode}_{metric}"] = comp
    if cnn640_res:
        summary["cnn640_ablation"] = cnn640_res

    # Overall Two-Tier Gatekeeping Decision
    h1_c = h1_res.get("coupled_miou_area")
    h1_p5 = h1_res.get("p5_miou_area")
    if h1_c is not None and h2_res is not None:
        h1_passed = bool(h1_c["p_value"] < 0.05 and h1_c["all_seeds_positive"])
        h2_passed = bool(h2_res["non_inferior_at_minus_0_02"])
        h3_holm = h3_res.get("holm_dual_anatomy", {})
        h4_px = h4_res.get("pixel_mask", {}).get("coupled_miou_area", {})
        summary["overall_gatekeeping"] = holm_stepdown_tier2_gate(
            tier1_h1_passed=h1_passed,
            tier1_h2_passed=h2_passed,
            p_h3=float(h3_holm.get("effective_h3_p_value", 1.0)),
            h3_both_seeds_positive=bool(h3_holm.get("effective_h3_seeds_positive", False)),
            p_h4=float(h4_px.get("p_value", 1.0)),
            h4_both_seeds_positive=bool(h4_px.get("all_seeds_positive", False)),
        )
        if h1_p5 is not None:
            summary["overall_gatekeeping"]["h1_p5_only_positive_and_sig"] = bool(
                h1_p5["p_value"] < 0.05 and h1_p5["all_seeds_positive"]
            )

    return summary


def generate_tables(
    results_dir: Path,
    private_manifest: Path,
    taxonomy_path: Path,
    n_resamples: int = 9999,
) -> dict[str, str]:
    """Validate all DUA-safe CSVs and generate Table 1, Table 2, Table 3, and confirmatory stats."""
    from swinjdx.utils.config import load_class_taxonomy

    try:
        from swinjdx.eval.stats import fast_roc_auc
    except Exception:  # noqa: BLE001
        fast_roc_auc = _fast_auc_fallback

    results_dir.mkdir(parents=True, exist_ok=True)
    cls_files = sorted(glob.glob(str(results_dir / "per_image_cls_scores_*.csv")))
    loc_files = sorted(glob.glob(str(results_dir / "per_image_loc_scores_*.csv")))
    m7_files = sorted(glob.glob(str(results_dir / "per_image_m7_scores_*.csv")))
    legacy_files = sorted(glob.glob(str(results_dir / "per_image_scores_*.csv")))

    for fp in cls_files + loc_files + m7_files + legacy_files:
        validate_dua_safe_score_csv(pd.read_csv(fp), filepath=fp)

    outputs: dict[str, str] = {}

    if cls_files and private_manifest.is_file():
        tax = load_class_taxonomy(str(taxonomy_path))
        class_list = list(tax["local_classes"])
        powered_names = set(tax.get("powered_8_classes", DEFAULT_POWERED_8))
        powered_idx = [i for i, c in enumerate(class_list) if c in powered_names]
        gt_iids, gt_mat = load_private_manifest_matrix(str(private_manifest))
        gt_lookup = {iid: gt_mat[i] for i, iid in enumerate(gt_iids)}

        t1_rows = []
        for fp in cls_files:
            df = pd.read_csv(fp)
            run_id = str(df["run_id"].iloc[0]) if "run_id" in df.columns else Path(fp).stem
            seed = int(df["seed"].iloc[0]) if "seed" in df.columns else -1
            t_val = float(df["t_val"].iloc[0]) if "t_val" in df.columns else float("nan")
            y_rows, p_rows = [], []
            prob_cols = [f"prob_c{c:02d}" for c in range(len(class_list))]
            for row in df.itertuples(index=False):
                iid = str(row.image_id)
                if iid in gt_lookup:
                    y_rows.append(gt_lookup[iid])
                    p_rows.append([float(getattr(row, col)) for col in prob_cols])
            if not y_rows:
                continue
            y_arr = np.asarray(y_rows, dtype=int)
            p_arr = np.asarray(p_rows, dtype=float)
            aucs = {c: fast_roc_auc(y_arr[:, c], p_arr[:, c]) for c in range(len(class_list))}
            pow_auc = float(np.nanmean([aucs[c] for c in powered_idx]))
            all_auc = float(np.nanmean(list(aucs.values())))
            t1_rows.append({
                "run_id": run_id,
                "seed": seed,
                "n_images": len(y_rows),
                "t_val": round(t_val, 4),
                "powered8_macro_auroc": round(pow_auc, 5),
                "all14_macro_auroc": round(all_auc, 5),
                "source_csv": Path(fp).name,
            })
        if t1_rows:
            t1_path = results_dir / "table1_classification.csv"
            pd.DataFrame(t1_rows).to_csv(t1_path, index=False)
            outputs["table1_classification"] = str(t1_path)

    loc_metric_cols = [
        "ig_comp_delta", "p5_ig_comp_delta", "p3_ig_comp_delta", "p5_logit_share",
        "coupled_miou_area", "coupled_pixel_auprc", "coupled_norm_pixel_auprc",
        "coupled_pointing_hr", "coupled_energy_in_box", "coupled_miou_top20",
        "p5_miou_area", "p5_norm_pixel_auprc", "p5_pointing_hr",
        "p3_miou_area", "mc_miou_area", "gradcam_miou_area",
        "delta_raopc_excess", "delta_aopc_cal_excess", "delta_aopc_logit_excess",
    ]

    if loc_files:
        t2_rows = []
        for fp in loc_files:
            df = pd.read_csv(fp)
            run_id = str(df["run_id"].iloc[0]) if "run_id" in df.columns else Path(fp).stem
            seed = int(df["seed"].iloc[0]) if "seed" in df.columns else -1
            row_out: dict[str, object] = {
                "run_id": run_id,
                "seed": seed,
                "n_instances": len(df),
            }
            for col in loc_metric_cols:
                if col in df.columns:
                    vals = pd.to_numeric(df[col], errors="coerce").dropna()
                    if len(vals) > 0:
                        row_out[f"mean_{col}"] = round(float(vals.mean()), 5)
            row_out["source_csv"] = Path(fp).name
            t2_rows.append(row_out)
        if t2_rows:
            t2_path = results_dir / "table2_localization.csv"
            pd.DataFrame(t2_rows).to_csv(t2_path, index=False)
            outputs["table2_localization"] = str(t2_path)

    if m7_files:
        t3_rows = []
        for fp in m7_files:
            df = pd.read_csv(fp)
            run_id = str(df["run_id"].iloc[0]) if "run_id" in df.columns else Path(fp).stem
            seed = int(df["seed"].iloc[0]) if "seed" in df.columns else -1
            mode = str(df["mode"].iloc[0]) if "mode" in df.columns else "unknown"
            row_out = {
                "run_id": run_id,
                "seed": seed,
                "mode": mode,
                "n_instances": len(df),
            }
            for col in loc_metric_cols:
                if col in df.columns:
                    vals = pd.to_numeric(df[col], errors="coerce").dropna()
                    if len(vals) > 0:
                        row_out[f"mean_{col}"] = round(float(vals.mean()), 5)
            row_out["source_csv"] = Path(fp).name
            t3_rows.append(row_out)
        if t3_rows:
            t3_path = results_dir / "table3_m7_chexlocalize.csv"
            pd.DataFrame(t3_rows).to_csv(t3_path, index=False)
            outputs["table3_m7_chexlocalize"] = str(t3_path)

    stats_summary = compute_confirmatory_stats(
        results_dir=results_dir,
        private_manifest=private_manifest,
        taxonomy_path=taxonomy_path,
        n_resamples=n_resamples,
    )
    if stats_summary:
        stats_path = results_dir / "confirmatory_stats_summary.json"
        stats_path.write_text(json.dumps(stats_summary, indent=2), encoding="utf-8")
        outputs["confirmatory_stats_summary"] = str(stats_path)

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate Table 1, Table 2, Table 3 & confirmatory stats.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--private-manifest", type=Path, default=Path("data/processed/test_manifest.jsonl"))
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/class_taxonomy.yaml"))
    parser.add_argument("--n-resamples", type=int, default=9999)
    args = parser.parse_args()

    out = generate_tables(
        args.results_dir,
        args.private_manifest,
        args.taxonomy,
        n_resamples=int(args.n_resamples),
    )
    if not out:
        print(f"[make_tables] No per_image_*_scores_*.csv found in {args.results_dir}")
    else:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
