"""
src/swinjdx/eval/aopc.py — 10-Step Confidence-Normalized Causal Deletion/Insertion AOPC (M6-lite).

Implements Section 4 (M6-lite Addendum) and `configs/default.yaml` (`xai_eval.deletion_insertion`):
- Progressive masking schedule: `mask_steps_pct = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]`
  (11 evaluation points = 10 intervals of 10%).
- Baseline replacement image: Gaussian-blurred version of the radiograph (`baseline_blur_sigma_px: 9`).
- Paired random-ranking baseline on the exact same image to yield excess causal faithfulness.
- Three complementary deconfounded AOPC formulations:
  1. `delta_raopc_excess` (PRIMARY): Relative (confidence-normalized) excess AOPC dividing probability
     drop at each step k in {10..100}% by max(y_hat_c(x), 0.05).
  2. `delta_aopc_cal_excess`: Temperature-calibrated probability drop excess using T_val fit on val.
  3. `delta_aopc_logit_excess`: Raw logit-drop excess z_hat_c(x) - z_hat_c(x_masked@k%), which is
     invariant to sigmoid saturation.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter

DEFAULT_MASK_STEPS_PCT = (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    z_clip = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def gaussian_blur_baseline(image_2d: np.ndarray, sigma_px: float = 9.0) -> np.ndarray:
    """
    Compute the Gaussian-blurred baseline image (`baseline_blur_sigma_px: 9` at 448x448).
    """
    arr = np.asarray(image_2d, dtype=np.float32)
    return gaussian_filter(arr, sigma=float(sigma_px), mode="reflect").astype(np.float32)


def build_masked_images_along_schedule(
    image_2d: np.ndarray,
    ranking_indices_flat: np.ndarray,
    baseline_2d: np.ndarray,
    mask_steps_pct: Sequence[int] = DEFAULT_MASK_STEPS_PCT,
    mode: str = "deletion",
) -> np.ndarray:
    """
    Build a stack of masked images `[K_steps, 1, H, W]` across `mask_steps_pct`:
      - For `mode == "deletion"`: at step k%, replace the top k% ranked pixels of `image_2d`
        with `baseline_2d`.
      - For `mode == "insertion"`: start from `baseline_2d` and insert the top k% ranked pixels
        of `image_2d`.
    """
    img_flat = np.asarray(image_2d, dtype=np.float32).ravel()
    base_flat = np.asarray(baseline_2d, dtype=np.float32).ravel()
    h, w = image_2d.shape
    n_pix = len(img_flat)

    out_stack = np.empty((len(mask_steps_pct), 1, h, w), dtype=np.float32)
    for idx, pct in enumerate(mask_steps_pct):
        k_cnt = round((float(pct) / 100.0) * n_pix)
        if mode == "deletion":
            cur = img_flat.copy()
            if k_cnt > 0:
                cur[ranking_indices_flat[:k_cnt]] = base_flat[ranking_indices_flat[:k_cnt]]
        elif mode == "insertion":
            cur = base_flat.copy()
            if k_cnt > 0:
                cur[ranking_indices_flat[:k_cnt]] = img_flat[ranking_indices_flat[:k_cnt]]
        else:
            raise ValueError(f"Unknown mode: {mode}")
        out_stack[idx, 0] = cur.reshape(h, w)
    return out_stack


def compute_excess_aopc_from_logits(
    logits_method: Sequence[float] | np.ndarray,
    logits_random: Sequence[float] | np.ndarray,
    temperature_val: float = 1.0,
    min_prob_floor: float = 0.05,
) -> dict[str, float]:
    """
    Given 1D arrays of predicted logits `logits_method` and `logits_random` evaluated at
    `mask_steps_pct = [0, 10, ..., 100]` (length 11, where index 0 is the unmasked 0% step
    and indices 1..10 are the 10..100% masked steps):
      - Computes raw AOPC, relative confidence-normalized rAOPC, temperature-calibrated AOPC_cal,
        and logit-drop AOPC_logit for both `method` and `random`, and returns their differences
        (`delta_raopc_excess`, `delta_aopc_cal_excess`, `delta_aopc_logit_excess`).
    """
    z_m = np.asarray(logits_method, dtype=np.float64)
    z_r = np.asarray(logits_random, dtype=np.float64)
    if len(z_m) < 2 or len(z_m) != len(z_r):
        raise ValueError(f"Expected matching logit sequences of length >= 2, got {len(z_m)} and {len(z_r)}")

    # Unmasked initial logit z_0 (step 0%) must match
    z0 = float(z_m[0])
    y0 = float(_sigmoid(z0))
    t_val = max(float(temperature_val), 1.0e-3)
    y0_cal = float(_sigmoid(z0 / t_val))
    denom_prob = max(y0, float(min_prob_floor))

    # Evaluate drops across the K=10 masked steps (10%, 20%, ..., 100%)
    y_m = _sigmoid(z_m[1:])
    y_r = _sigmoid(z_r[1:])
    y_m_cal = _sigmoid(z_m[1:] / t_val)
    y_r_cal = _sigmoid(z_r[1:] / t_val)

    raopc_m = float(np.mean((y0 - y_m) / denom_prob))
    raopc_r = float(np.mean((y0 - y_r) / denom_prob))

    aopc_cal_m = float(np.mean(y0_cal - y_m_cal))
    aopc_cal_r = float(np.mean(y0_cal - y_r_cal))

    aopc_logit_m = float(np.mean(z0 - z_m[1:]))
    aopc_logit_r = float(np.mean(z0 - z_r[1:]))

    return {
        "initial_prob": y0,
        "initial_logit": z0,
        "raopc_method": raopc_m,
        "raopc_random": raopc_r,
        "delta_raopc_excess": float(raopc_m - raopc_r),
        "aopc_cal_method": aopc_cal_m,
        "aopc_cal_random": aopc_cal_r,
        "delta_aopc_cal_excess": float(aopc_cal_m - aopc_cal_r),
        "aopc_logit_method": aopc_logit_m,
        "aopc_logit_random": aopc_logit_r,
        "delta_aopc_logit_excess": float(aopc_logit_m - aopc_logit_r),
    }


def evaluate_instance_deletion_aopc(
    image_2d: np.ndarray,
    heatmap_2d: np.ndarray,
    predict_logits_fn: Callable[[np.ndarray], np.ndarray],
    class_idx: int,
    temperature_val: float = 1.0,
    blur_sigma_px: float = 9.0,
    mask_steps_pct: Sequence[int] = DEFAULT_MASK_STEPS_PCT,
    seed: int = 42,
) -> dict[str, float]:
    """
    End-to-end 10-step deletion AOPC evaluation for a single (image, class_idx) pair.
    `predict_logits_fn` accepts a batch array `[N, 1, H, W]` and returns logits `[N, C]`.
    """
    img = np.asarray(image_2d, dtype=np.float32)
    hmap = np.asarray(heatmap_2d, dtype=np.float64).ravel()
    base = gaussian_blur_baseline(img, sigma_px=blur_sigma_px)

    rng = np.random.default_rng(seed)
    tie_noise = rng.random(len(hmap))
    rank_method = np.lexsort((tie_noise, -hmap))
    rank_random = rng.permutation(len(hmap))

    stack_m = build_masked_images_along_schedule(img, rank_method, base, mask_steps_pct=mask_steps_pct)
    stack_r = build_masked_images_along_schedule(img, rank_random, base, mask_steps_pct=mask_steps_pct)

    logits_m = np.asarray(predict_logits_fn(stack_m), dtype=np.float64)[:, class_idx]
    logits_r = np.asarray(predict_logits_fn(stack_r), dtype=np.float64)[:, class_idx]
    # Ensure step 0% is identical
    logits_r[0] = logits_m[0]

    return compute_excess_aopc_from_logits(
        logits_m, logits_r, temperature_val=temperature_val
    )
