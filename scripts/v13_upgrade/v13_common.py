#!/usr/bin/env python3
"""
Shared CSV-to-summary aggregation utilities for SwinJDX v13 upgrade scripts.
Reads the exact DUA-safe CSV outputs produced by `scripts/eval_full.py` and
`scripts/eval_m7_chexlocalize.py` and joins predicted logits against `test_manifest.jsonl`
to compute powered-8 macro AUROC + stratified localization & deletion metrics.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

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
NON_FIXED_POWERED6 = POWERED8_CLASSES - FIXED_CLASSES


def _safe_mean(vals: list[float]) -> float | None:
    clean = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def summarize_eval_full_csvs(
    run_id: str,
    results_dir: Path,
    test_manifest: Path,
    class_list: list[str],
    split_tag: str = "test_manifest",
) -> dict[str, Any] | None:
    cls_csv = results_dir / f"per_image_cls_scores_{run_id}_{split_tag}.csv"
    loc_csv = results_dir / f"per_image_loc_scores_{run_id}_{split_tag}.csv"
    if not cls_csv.is_file() or not loc_csv.is_file():
        return None

    # 1. Classification powered-8 macro AUROC
    gt_by_id: dict[str, list[float]] = {}
    for line in test_manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            gt_by_id[str(rec["image_id"])] = [float(v) for v in rec["multi_hot"]]

    y_true_rows, y_score_rows = [], []
    with cls_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        import re as _re
        prob_cols = [c for c in (reader.fieldnames or []) if _re.fullmatch(r"prob_c\d+", c)]
        prob_cols.sort(key=lambda s: int(s.split("prob_c")[1]))
        if not prob_cols:
            raise ValueError(f"Expected prob_cXX columns in {cls_csv}, found {reader.fieldnames}")
        for row in reader:
            img_id = str(row["image_id"])
            if img_id not in gt_by_id:
                continue
            y_true_rows.append(gt_by_id[img_id])
            y_score_rows.append([float(row[c]) for c in prob_cols])

    y_true = np.asarray(y_true_rows, dtype=np.float64)
    y_score = np.asarray(y_score_rows, dtype=np.float64)
    p8_aurocs: dict[str, float] = {}
    for c_idx, c_name in enumerate(class_list):
        if c_name in POWERED8_CLASSES and len(np.unique(y_true[:, c_idx])) >= 2:
            p8_aurocs[c_name] = float(roc_auc_score(y_true[:, c_idx], y_score[:, c_idx]))

    # 2. Localization + deletion AOPC metrics
    loc_rows = list(csv.DictReader(loc_csv.open("r", encoding="utf-8", newline="")))

    def _agg_loc(sub: list[dict[str, str]]) -> dict[str, Any]:
        if not sub:
            return {"n_instances": 0}
        out: dict[str, Any] = {"n_instances": len(sub)}
        for col in [
            "coupled_miou_area",
            "p5_miou_area",
            "p3_miou_area",
            "mc_miou_area",
            "gradcam_miou_area",
            "coupled_pointing_hr",
            "coupled_norm_pixel_auprc",
            "delta_raopc_excess",
            "delta_aopc_cal_excess",
            "delta_aopc_logit_excess",
        ]:
            if col in sub[0] and sub[0][col] != "":
                vals = [float(r[col]) for r in sub if r.get(col, "") != ""]
                out[col] = _safe_mean(vals)
        return out

    return {
        "n_cls_images": len(y_true),
        "powered8_macro_auroc": _safe_mean(list(p8_aurocs.values())),
        "powered8_per_class_auroc": p8_aurocs,
        "loc_all14": _agg_loc(loc_rows),
        "loc_powered8": _agg_loc([r for r in loc_rows if r.get("class_name") in POWERED8_CLASSES]),
        "loc_fixed_mediastinal": _agg_loc([r for r in loc_rows if r.get("class_name") in FIXED_CLASSES]),
        "loc_non_fixed_powered6": _agg_loc([r for r in loc_rows if r.get("class_name") in NON_FIXED_POWERED6]),
    }


def summarize_m7_chex_csv(
    run_id: str,
    results_dir: Path,
    mode_tag: str = "pixel_mask",
) -> dict[str, Any] | None:
    m7_csv = results_dir / f"per_image_m7_scores_{run_id}_{mode_tag}.csv"
    if not m7_csv.is_file():
        return None
    rows = list(csv.DictReader(m7_csv.open("r", encoding="utf-8", newline="")))
    if not rows:
        return {"n_instances": 0}

    def _agg(sub: list[dict[str, str]]) -> dict[str, Any]:
        if not sub:
            return {"n_instances": 0}
        out: dict[str, Any] = {"n_instances": len(sub)}
        for col in [
            "coupled_miou_area",
            "p5_miou_area",
            "p3_miou_area",
            "mc_miou_area",
            "gradcam_miou_area",
            "coupled_pointing_hr",
        ]:
            if col in sub[0] and sub[0][col] != "":
                out[col] = _safe_mean([float(r[col]) for r in sub if r.get(col, "") != ""])
        return out

    by_class: dict[str, Any] = {}
    for cname in sorted({r.get("class_name", "") for r in rows if r.get("class_name")}):
        by_class[cname] = _agg([r for r in rows if r.get("class_name") == cname])

    return {
        "mode": mode_tag,
        "overall": _agg(rows),
        "per_class": by_class,
    }
