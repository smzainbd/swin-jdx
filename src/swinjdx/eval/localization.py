"""
src/swinjdx/eval/localization.py — Scale-Invariant Spatial Faithfulness Metrics & Trivial Spatial Prior Baselines.

Implements:
1. All 6 localization metrics (`miou_area_matched`, `pixel_auprc`, `normalized_pixel_auprc`,
   `pointing_hit_rate`, `energy_in_box`, `miou_top20`).
2. Zero-Compute Anatomical Position Prior Baselines:
   - `compute_class_mean_prior_map`: Computes the pixel-wise average training box mask
     Y_bar_c(u, v) = (1 / N_train,c) * sum_{i in train,c} Y_{i,c}(u, v) for class c
     (or the 13-class average prior when class c's training boxes are held out in M3b).
   - `evaluate_against_spatial_priors`: Evaluates a set of positive test instances for class c against:
       (a) `class_mean_prior_map` (static anatomical prior Y_bar_c), and
       (b) `permuted_patient_map` (within-class patient-shuffled heatmap A_{pi(i), c} where pi is a
           derangement of the positive test images for class c, isolating patient-specific lesion
           localization from any learned static class position prior!).
"""
from __future__ import annotations
from typing import Any
import numpy as np


def _to_2d_numpy(arr: Any) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(f"Expected 2D array (H, W), got shape {out.shape}")
    return out


def _top_k_binary_mask(heatmap_2d: np.ndarray, k_pixels: int) -> np.ndarray:
    flat = heatmap_2d.ravel()
    n_total = len(flat)
    k = int(np.clip(k_pixels, 0, n_total))
    if k == 0:
        return np.zeros_like(heatmap_2d, dtype=np.float64)
    if k == n_total:
        return np.ones_like(heatmap_2d, dtype=np.float64)

    top_idx = np.argpartition(flat, n_total - k)[n_total - k :]
    mask_flat = np.zeros(n_total, dtype=np.float64)
    mask_flat[top_idx] = 1.0
    return mask_flat.reshape(heatmap_2d.shape)


def _binary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    p = pred_mask > 0.5
    g = gt_mask > 0.5
    inter = float(np.sum(p & g))
    union = float(np.sum(p | g))
    if union <= 0.0:
        return float("nan")
    return inter / union


def miou_area_matched(heatmap: Any, gt_mask: Any) -> float:
    a = _to_2d_numpy(heatmap)
    y = (_to_2d_numpy(gt_mask) > 0.5).astype(np.float64)
    k_gt = int(np.sum(y))
    if k_gt == 0:
        return float("nan")
    pred_bin = _top_k_binary_mask(a, k_gt)
    return _binary_iou(pred_bin, y)


def miou_top20(heatmap: Any, gt_mask: Any, top_k_pct: float = 0.20) -> float:
    a = _to_2d_numpy(heatmap)
    y = (_to_2d_numpy(gt_mask) > 0.5).astype(np.float64)
    if int(np.sum(y)) == 0:
        return float("nan")
    k_top = max(1, int(round(float(top_k_pct) * a.size)))
    pred_bin = _top_k_binary_mask(a, k_top)
    return _binary_iou(pred_bin, y)


def pixel_auprc(heatmap: Any, gt_mask: Any) -> float:
    a = _to_2d_numpy(heatmap).ravel()
    y = (_to_2d_numpy(gt_mask).ravel() > 0.5).astype(np.int64)
    n_pos = int(np.sum(y))
    n_total = len(y)
    if n_pos == 0 or n_pos == n_total:
        return float("nan")

    order = np.argsort(-a, kind="mergesort")
    y_sorted = y[order]
    a_sorted = a[order]

    if np.allclose(a_sorted[0], a_sorted[-1]):
        return float(n_pos / float(n_total))

    tp_cum = np.cumsum(y_sorted, dtype=np.float64)
    ranks = np.arange(1, n_total + 1, dtype=np.float64)

    change_idx = np.where(np.diff(a_sorted) != 0.0)[0]
    group_ends = np.append(change_idx, n_total - 1)
    group_starts = np.insert(change_idx + 1, 0, 0)

    ap_sum = 0.0
    prev_tp = 0.0
    for s_idx, e_idx in zip(group_starts, group_ends):
        tp_end = tp_cum[e_idx]
        pos_in_group = tp_end - prev_tp
        if pos_in_group > 0:
            prec_at_end = tp_end / ranks[e_idx]
            ap_sum += pos_in_group * prec_at_end
        prev_tp = tp_end

    return float(ap_sum / float(n_pos))


def normalized_pixel_auprc(heatmap: Any, gt_mask: Any) -> float:
    y = (_to_2d_numpy(gt_mask) > 0.5).astype(np.float64)
    a_frac = float(np.mean(y))
    if a_frac <= 0.0 or a_frac >= 1.0:
        return float("nan")
    ap = pixel_auprc(heatmap, y)
    return float((ap - a_frac) / (1.0 - a_frac))


def pointing_hit_rate(heatmap: Any, gt_mask: Any) -> float:
    a = _to_2d_numpy(heatmap)
    y = (_to_2d_numpy(gt_mask) > 0.5)
    if not np.any(y):
        return float("nan")
    max_idx = int(np.argmax(a))
    return float(1.0 if y.ravel()[max_idx] else 0.0)


def energy_in_box(heatmap: Any, gt_mask: Any, eps: float = 1.0e-12) -> float:
    a_pos = np.maximum(_to_2d_numpy(heatmap), 0.0)
    y = (_to_2d_numpy(gt_mask) > 0.5).astype(np.float64)
    if np.sum(y) == 0:
        return float("nan")
    total_energy = float(np.sum(a_pos))
    if total_energy <= eps:
        return 0.0
    return float(np.sum(a_pos * y) / total_energy)


def evaluate_instance_localization(
    heatmap: Any,
    gt_mask: Any,
    top_k_pct: float = 0.20,
) -> dict[str, float]:
    a = _to_2d_numpy(heatmap)
    y = (_to_2d_numpy(gt_mask) > 0.5).astype(np.float64)
    rel_area = float(np.mean(y))
    return {
        "relative_box_area": rel_area,
        "miou_area_matched": miou_area_matched(a, y),
        "pixel_auprc": pixel_auprc(a, y),
        "normalized_pixel_auprc": normalized_pixel_auprc(a, y),
        "pointing_hit_rate": pointing_hit_rate(a, y),
        "energy_in_box": energy_in_box(a, y),
        "miou_top20": miou_top20(a, y, top_k_pct=top_k_pct),
    }


def compute_class_mean_prior_map(train_masks_nhw: np.ndarray) -> np.ndarray:
    """
    Compute the zero-compute Trivial Anatomical Prior map Y_bar_c(u, v) in [0, 1]^{H x W}
    by averaging positive training-set binary masks `train_masks_nhw` [N_pos, H, W].
    Adds a tiny deterministic radial tie-breaker (1e-6) centered at the empirical center of mass
    so top-K area-matched thresholding is strictly deterministic across flat plateaus.
    """
    masks = np.asarray(train_masks_nhw, dtype=np.float64)
    if masks.ndim != 3 or len(masks) == 0:
        raise ValueError(f"Expected 3D array (N_pos, H, W) with N_pos >= 1, got {masks.shape}")
    mean_map = np.mean(masks > 0.5, axis=0)
    h, w = mean_map.shape
    total_mass = float(np.sum(mean_map))
    if total_mass > 0:
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        cy = float(np.sum(yy * mean_map) / total_mass)
        cx = float(np.sum(xx * mean_map) / total_mass)
    else:
        cy, cx = h / 2.0, w / 2.0
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    dist_norm = np.sqrt(((yy - cy) / max(h, 1)) ** 2 + ((xx - cx) / max(w, 1)) ** 2)
    return (mean_map - 1.0e-6 * dist_norm).astype(np.float64)


def evaluate_against_spatial_priors(
    model_heatmaps_nhw: np.ndarray,
    gt_masks_nhw: np.ndarray,
    class_mean_prior_hw: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Evaluate N positive test instances of a class against:
      1. `class_mean_prior_hw`: the static class-mean training box occupancy map Y_bar_c
         (tests whether the model beats a non-learned static anatomical location prior).
      2. `permuted_patient_map`: within-class derangement A_{pi(i), c} where each test patient's
         ground-truth box Y_{i,c} is scored against another positive test patient's heatmap A_{pi(i), c}
         (tests whether the model's heatmaps adapt to patient-specific lesion geometry rather than
         outputting the same static class blob on every patient).
    """
    hmaps = np.asarray(model_heatmaps_nhw, dtype=np.float64)
    gts = (np.asarray(gt_masks_nhw, dtype=np.float64) > 0.5).astype(np.float64)
    prior = _to_2d_numpy(class_mean_prior_hw)
    n_inst = len(hmaps)
    if n_inst == 0 or hmaps.shape != gts.shape:
        raise ValueError("model_heatmaps_nhw and gt_masks_nhw must have matching non-empty shape (N, H, W)")

    # Build a deterministic derangement pi(i) != i when n_inst >= 2
    rng = np.random.default_rng(seed)
    if n_inst >= 2:
        shift = int(rng.integers(1, n_inst))
        perm_idx = (np.arange(n_inst) + shift) % n_inst
    else:
        perm_idx = np.zeros(1, dtype=int)

    model_ious = np.empty(n_inst, dtype=np.float64)
    prior_ious = np.empty(n_inst, dtype=np.float64)
    perm_ious = np.empty(n_inst, dtype=np.float64)

    for i in range(n_inst):
        model_ious[i] = miou_area_matched(hmaps[i], gts[i])
        prior_ious[i] = miou_area_matched(prior, gts[i])
        perm_ious[i] = miou_area_matched(hmaps[perm_idx[i]], gts[i])

    return {
        "n_instances": int(n_inst),
        "model_miou_scores": model_ious,
        "prior_miou_scores": prior_ious,
        "permuted_patient_miou_scores": perm_ious,
        "model_mean_miou": float(np.mean(model_ious)),
        "prior_mean_miou": float(np.mean(prior_ious)),
        "permuted_patient_mean_miou": float(np.mean(perm_ious)),
        "delta_vs_class_prior": float(np.mean(model_ious - prior_ious)),
        "delta_vs_permuted_patient": float(np.mean(model_ious - perm_ious)),
    }


# Canonical crosswalk between our 7 CheXlocalize-evaluable VinDr classes, CheXlocalize JSON keys,
# and TorchXRayVision (`densenet121-res224-chex` / `densenet121-res224-all`) `.pathologies` names.
TORCHXRAYVISION_TO_CHEXLOCALIZE_CLASS_MAP: dict[str, dict[str, Any]] = {
    "Atelectasis": {
        "chexlocalize": "Atelectasis",
        "torchxrayvision": "Atelectasis",
        "aliases": ("Atelectasis",),
        "status": "confirmed",
    },
    "Cardiomegaly": {
        "chexlocalize": "Cardiomegaly",
        "torchxrayvision": "Cardiomegaly",
        "aliases": ("Cardiomegaly",),
        "status": "confirmed",
    },
    "Consolidation": {
        "chexlocalize": "Consolidation",
        "torchxrayvision": "Consolidation",
        "aliases": ("Consolidation",),
        "status": "confirmed",
    },
    "Lung Opacity": {
        "chexlocalize": "Airspace Opacity",
        "torchxrayvision": "Lung Opacity",
        "aliases": ("Lung Opacity", "Airspace Opacity"),
        "status": "confirmed",
    },
    "Nodule/Mass": {
        "chexlocalize": "Lung Lesion",
        "torchxrayvision": "Lung Lesion",
        "aliases": ("Lung Lesion", "Nodule", "Mass"),
        "status": "candidate",
    },
    "Pleural effusion": {
        "chexlocalize": "Pleural Effusion",
        "torchxrayvision": "Effusion",
        "aliases": ("Effusion", "Pleural Effusion"),
        "status": "confirmed",
    },
    "Pneumothorax": {
        "chexlocalize": "Pneumothorax",
        "torchxrayvision": "Pneumothorax",
        "aliases": ("Pneumothorax",),
        "status": "confirmed",
    },
}


def map_torchxrayvision_targets_to_vindr(
    txv_pathologies: list[str] | tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """
    Resolve the exact output head index in a `torchxrayvision` model (`model.pathologies`)
    for each CheXlocalize-evaluable VinDr pathology class. Never hardcodes magic indices,
    and resolves both `Effusion` (`xrv.datasets.default_pathologies`) and `Pleural Effusion`.
    """
    lookup = {str(name).strip().lower(): (idx, str(name).strip()) for idx, name in enumerate(txv_pathologies)}
    resolved: dict[str, dict[str, Any]] = {}
    for vindr_cls, meta in TORCHXRAYVISION_TO_CHEXLOCALIZE_CLASS_MAP.items():
        aliases = meta.get("aliases", (meta["torchxrayvision"],))
        matched: tuple[int, str] | None = None
        for alias in aliases:
            if alias.lower() in lookup:
                matched = lookup[alias.lower()]
                break
        if matched is not None:
            idx, matched_name = matched
            resolved[vindr_cls] = {
                "txv_index": int(idx),
                "txv_name": matched_name,
                "chexlocalize_name": meta["chexlocalize"],
                "status": meta["status"],
            }
    return resolved


def evaluate_external_baseline_predictions(
    baseline_heatmaps_by_model: dict[str, np.ndarray],
    gt_masks_nhw: np.ndarray,
    m3_heatmaps_nhw: np.ndarray | None = None,
    top_k_pct: float = 0.20,
) -> dict[str, dict[str, Any]]:
    """
    External Public Baseline Benchmark Harness:
    Scores frozen external CXR models (e.g. `torchxrayvision` `densenet121-res224-chex` [in-domain
    CheXpert-trained], `densenet121-res224-all` [multi-cohort], and CheXlocalize's bundled human
    benchmark `hb_segmentations_test.json`) on the EXACT same `gt_masks_nhw` [N, H, W] using the
    identical 6 localization metrics (`miou_area_matched`, `pixel_auprc`, `normalized_pixel_auprc`,
    `pointing_hit_rate`, `energy_in_box`, `miou_top20`).
    When `m3_heatmaps_nhw` [N, H, W] is provided, also computes paired per-instance differences
    (`m3_minus_baseline_miou_area_matched` and `m3_minus_baseline_pointing_hit_rate`).
    """
    gts = (np.asarray(gt_masks_nhw, dtype=np.float64) > 0.5).astype(np.float64)
    n_inst = len(gts)
    if n_inst == 0:
        raise ValueError("gt_masks_nhw must be non-empty (N, H, W)")

    m3_ious: np.ndarray | None = None
    m3_hrs: np.ndarray | None = None
    if m3_heatmaps_nhw is not None:
        m3_arr = np.asarray(m3_heatmaps_nhw, dtype=np.float64)
        if m3_arr.shape != gts.shape:
            raise ValueError(f"m3_heatmaps_nhw shape {m3_arr.shape} != gt_masks_nhw shape {gts.shape}")
        m3_ious = np.array([miou_area_matched(m3_arr[i], gts[i]) for i in range(n_inst)], dtype=np.float64)
        m3_hrs = np.array([pointing_hit_rate(m3_arr[i], gts[i]) for i in range(n_inst)], dtype=np.float64)

    summary: dict[str, dict[str, Any]] = {}
    metric_keys = (
        "miou_area_matched",
        "pixel_auprc",
        "normalized_pixel_auprc",
        "pointing_hit_rate",
        "energy_in_box",
        "miou_top20",
    )

    for model_name, hmaps in baseline_heatmaps_nhw_items(baseline_heatmaps_by_model, gts.shape):
        per_metric_arrays: dict[str, np.ndarray] = {
            k: np.empty(n_inst, dtype=np.float64) for k in metric_keys
        }
        for i in range(n_inst):
            inst = evaluate_instance_localization(hmaps[i], gts[i], top_k_pct=top_k_pct)
            for k in metric_keys:
                per_metric_arrays[k][i] = inst[k]

        entry: dict[str, Any] = {
            "n_instances": int(n_inst),
            "per_instance_scores": per_metric_arrays,
        }
        for k in metric_keys:
            entry[f"mean_{k}"] = float(np.nanmean(per_metric_arrays[k]))

        if m3_ious is not None and m3_hrs is not None:
            diff_iou = m3_ious - per_metric_arrays["miou_area_matched"]
            diff_hr = m3_hrs - per_metric_arrays["pointing_hit_rate"]
            entry["m3_minus_baseline_miou_scores"] = diff_iou
            entry["m3_minus_baseline_miou_mean"] = float(np.nanmean(diff_iou))
            entry["m3_minus_baseline_hr_scores"] = diff_hr
            entry["m3_minus_baseline_hr_mean"] = float(np.nanmean(diff_hr))

        summary[model_name] = entry

    return summary


def baseline_heatmaps_nhw_items(
    baseline_heatmaps_by_model: dict[str, np.ndarray],
    expected_shape: tuple[int, ...],
) -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = []
    for name, arr in baseline_heatmaps_by_model.items():
        np_arr = np.asarray(arr, dtype=np.float64)
        if np_arr.shape != expected_shape:
            raise ValueError(
                f"Baseline {name!r} heatmaps shape {np_arr.shape} != expected {expected_shape}"
            )
        out.append((name, np_arr))
    return out
