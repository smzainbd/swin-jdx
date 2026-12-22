"""
src/swinjdx/losses/faithfulness.py — Classification & Box-Area-Quantile Soft-Dice Losses (M2/M3/M3b).

Implements:
1. compute_clamped_pos_weight:
   Computes inverse-prevalence positive class weights clamped to [1.0, pos_weight_max] (default 20.0)
   for standard `BCEWithLogitsLoss` (strictly avoiding focal losses that distort calibration).
2. soft_dice_tau_schedule:
   Anneals Soft-Dice temperature tau(epoch) linearly from `tau_start` (1.0) down to `tau_end` (0.25)
   across the 25 epochs.
   Why tau annealing is used:
   For a small 1%-area box, the 99th spatial quantile sits at q_{0.99} ~ +2.33 * std(A). When the map
   is initially mislocated (in-box pixels sitting at ~0 * std(A)), fixed tau=0.1 puts in-box pixels
   at z = -23.3 where sigmoid'(z) ~ 1e-10 (vanishing gradient). Starting at tau_start=1.0 gives
   z = -2.33 and sigmoid'(z) ~ 0.081 (>10^8x stronger gradient to pull mislocated maps onto the box),
   then annealing to tau_end=0.25 sharpens the boundary once localized.
3. box_area_quantile_soft_dice_loss:
   Per-instance Box-Area-Quantile Centered Soft-Dice Loss:
     - Explicitly casts `occurrence_map`, `gt_box_mask`, and `has_box_mask` to `float32` BEFORE
       `F.interpolate`, `torch.quantile`, and `.std()` so running inside `torch.cuda.amp.autocast(fp16)`
       on GPU never fails with `RuntimeError: quantile() input tensor must be either float or double`.
     - Floors relative box area at `min_area_frac` (0.005): a_tilde_{b,c} = max(a_{b,c}, 0.005).
     - Masks out zero-box instances and held-out classes (`held_out_class_mask`).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False


def compute_clamped_pos_weight(
    multi_hot_matrix: np.ndarray,
    max_weight: float = 20.0,
    min_weight: float = 1.0,
) -> np.ndarray:
    """
    Compute per-class positive weight (N_neg / max(N_pos, 1)) clamped to [min_weight, max_weight].
    """
    y = np.asarray(multi_hot_matrix, dtype=np.float64)
    n_total = float(y.shape[0])
    n_pos = np.sum(y > 0.5, axis=0)
    n_neg = n_total - n_pos
    raw_w = n_neg / np.maximum(n_pos, 1.0)
    return np.clip(raw_w, min_weight, max_weight).astype(np.float32)


def linear_faithfulness_weight(
    epoch: int,
    lambda_faith_max: float = 1.0,
    ramp_epochs: int = 5,
) -> float:
    """
    Linear ramp of lambda_faith from epoch 0 (1-indexed step 1) through `ramp_epochs`.
    For `lambda_faith_max == 0.0` (M2), always returns 0.0.
    """
    if lambda_faith_max <= 0.0:
        return 0.0
    if ramp_epochs <= 1:
        return float(lambda_faith_max)
    step = min(max(int(epoch) + 1, 1), int(ramp_epochs))
    return float(lambda_faith_max) * (float(step) / float(ramp_epochs))


def soft_dice_tau_schedule(
    epoch: int,
    total_epochs: int = 25,
    tau_start: float = 1.0,
    tau_end: float = 0.25,
) -> float:
    """
    Linearly anneal Soft-Dice temperature tau from `tau_start` (epoch 0) to `tau_end`
    (epoch `total_epochs - 1`). Prevents sigmoid saturation on mislocated small boxes
    during early/middle epochs while sharpening spatial boundaries in later epochs.
    """
    if total_epochs <= 1:
        return float(tau_end)
    progress = float(np.clip(epoch / float(total_epochs - 1), 0.0, 1.0))
    return float(tau_start + progress * (tau_end - tau_start))


def compute_soft_dice_grad_wrt_map_numpy(
    a_map_2d: np.ndarray,
    y_mask_2d: np.ndarray,
    tau: float = 1.0,
    min_area_frac: float = 0.005,
    eps: float = 1.0e-6,
) -> tuple[float, np.ndarray]:
    """
    Exact analytical loss and gradient d(L_soft_dice) / d(A_{u,v}) in float32/float64
    (treating q_{1 - a_tilde} and std(A) as detached, matching the PyTorch implementation).
    Used for gradient-magnitude verification and 200-step synthetic overfit tests.
    """
    a_map = np.asarray(a_map_2d, dtype=np.float64)
    y = (np.asarray(y_mask_2d, dtype=np.float64) > 0.5).astype(np.float64)
    hw = float(a_map.size)
    box_sum = float(np.sum(y))
    if box_sum <= 0.0:
        return 0.0, np.zeros_like(a_map, dtype=np.float64)

    a_bc = box_sum / hw
    a_tilde = max(a_bc, float(min_area_frac))
    q_val = float(np.quantile(a_map.ravel(), 1.0 - a_tilde))
    std_val = max(float(np.std(a_map)), 1.0e-4)
    scale = float(tau) * std_val + float(eps)

    z = np.clip((a_map - q_val) / scale, -60.0, 60.0)
    m_soft = 1.0 / (1.0 + np.exp(-z))
    dsigmoid = m_soft * (1.0 - m_soft) / scale

    inter = float(np.sum(m_soft * y))
    denom = float(np.sum(m_soft * m_soft) + np.sum(y * y))
    loss = 1.0 - (2.0 * inter + float(eps)) / (denom + float(eps))

    # d(loss) / d(m_soft) = -2 * [ y * (denom + eps) - 2 * m_soft * (inter + eps/2) ] / (denom + eps)^2
    dl_dm = -2.0 * (y * (denom + float(eps)) - m_soft * (2.0 * inter + float(eps))) / (
        (denom + float(eps)) ** 2
    )
    grad_a = dl_dm * dsigmoid
    return float(loss), grad_a


def box_area_quantile_soft_dice_loss(
    occurrence_map: Any,
    gt_box_mask: Any,
    has_box_mask: Any,
    held_out_class_mask: Sequence[int] | np.ndarray | None = None,
    tau: float = 0.5,
    min_area_frac: float = 0.005,
    eps: float = 1.0e-6,
) -> tuple[Any, dict[str, Any]]:
    """
    Compute Box-Area-Quantile Centered Soft-Dice Loss across all active (b, c) instances.
    Explicitly casts inputs to `float32` before `quantile`/`std` so AMP (`fp16`/`bf16`)
    never triggers a PyTorch `quantile()` dtype crash.
    """
    if _HAS_TORCH and isinstance(occurrence_map, torch.Tensor):
        # CRITICAL AMP SAFETY: cast to float32 before interpolate, quantile, and std
        occ_f32 = occurrence_map.float()
        gt_f32 = gt_box_mask.float()
        hb_f32 = has_box_mask.float()

        b_sz, n_cls, h_gt, w_gt = gt_f32.shape
        if occ_f32.shape[-2:] != (h_gt, w_gt):
            a_up = F.interpolate(
                occ_f32, size=(h_gt, w_gt), mode="bilinear", align_corners=False
            )
        else:
            a_up = occ_f32

        hw = float(h_gt * w_gt)
        held_out = (
            np.asarray(held_out_class_mask, dtype=bool)
            if held_out_class_mask is not None
            else np.zeros(n_cls, dtype=bool)
        )

        hb_active = (hb_f32.detach() >= 0.5).cpu().numpy()
        box_sums = gt_f32.detach().sum(dim=(-2, -1)).cpu().numpy()

        instance_losses = []
        eff_areas = []
        active_b, active_c = np.where((~held_out[None, :]) & hb_active & (box_sums > 0.0))
        for b_idx, c_idx in zip(active_b.tolist(), active_c.tolist()):
            y_bc = gt_f32[b_idx, c_idx]
            box_sum = float(box_sums[b_idx, c_idx])

            a_bc = box_sum / hw
            a_tilde = max(a_bc, float(min_area_frac))
            eff_areas.append(a_tilde)

            a_map = a_up[b_idx, c_idx]  # guaranteed float32 for torch.quantile under AMP
            assert a_map.dtype == torch.float32
            q_val = torch.quantile(a_map.detach().flatten(), 1.0 - a_tilde)
            std_val = torch.clamp(a_map.detach().std(), min=1.0e-4)
            m_soft = torch.sigmoid((a_map - q_val) / (float(tau) * std_val + float(eps)))

            inter = (m_soft * y_bc).sum()
            denom = (m_soft * m_soft).sum() + (y_bc * y_bc).sum()
            dice_loss = 1.0 - (2.0 * inter + float(eps)) / (denom + float(eps))
            instance_losses.append(dice_loss)

        if not instance_losses:
            zero_loss = occ_f32.sum() * 0.0
            return zero_loss, {
                "n_active_instances": 0,
                "mean_effective_area_frac": 0.0,
                "input_cast_to_fp32": True,
            }

        total_loss = torch.stack(instance_losses).mean()
        return total_loss, {
            "n_active_instances": len(instance_losses),
            "mean_effective_area_frac": float(np.mean(eff_areas)),
            "input_cast_to_fp32": True,
        }

    # Pure NumPy reference path (explicitly converts fp16/int inputs to float32 -> float64)
    a_np = np.asarray(occurrence_map, dtype=np.float32).astype(np.float64)
    y_np = np.asarray(gt_box_mask, dtype=np.float32).astype(np.float64)
    hb_np = np.asarray(has_box_mask, dtype=np.float32).astype(np.float64)
    b_sz, n_cls, h_gt, w_gt = y_np.shape

    if a_np.shape[-2:] != (h_gt, w_gt):
        sh = h_gt // a_np.shape[-2]
        sw = w_gt // a_np.shape[-1]
        a_up_np = np.repeat(np.repeat(a_np, sh, axis=-2), sw, axis=-1)
    else:
        a_up_np = a_np

    hw = float(h_gt * w_gt)
    held_out = (
        np.asarray(held_out_class_mask, dtype=bool)
        if held_out_class_mask is not None
        else np.zeros(n_cls, dtype=bool)
    )

    losses = []
    eff_areas = []
    for b in range(b_sz):
        for c in range(n_cls):
            if held_out[c] or hb_np[b, c] < 0.5:
                continue
            y_bc = y_np[b, c]
            box_sum = float(np.sum(y_bc))
            if box_sum <= 0.0:
                continue

            a_bc = box_sum / hw
            a_tilde = max(a_bc, float(min_area_frac))
            eff_areas.append(a_tilde)

            loss_bc, _ = compute_soft_dice_grad_wrt_map_numpy(
                a_up_np[b, c], y_bc, tau=tau, min_area_frac=min_area_frac, eps=eps
            )
            losses.append(loss_bc)

    if not losses:
        return 0.0, {
            "n_active_instances": 0,
            "mean_effective_area_frac": 0.0,
            "input_cast_to_fp32": True,
        }

    return float(np.mean(losses)), {
        "n_active_instances": len(losses),
        "mean_effective_area_frac": float(np.mean(eff_areas)),
        "input_cast_to_fp32": True,
    }
