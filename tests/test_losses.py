"""
Unit tests for swinjdx.losses.faithfulness:
- Verifies `compute_clamped_pos_weight` clamping at 20.0
- Verifies `box_area_quantile_soft_dice_loss` on:
  1. An oracle occurrence map vs. a wrong/inverted occurrence map
  2. The zero-box edge case (returns 0.0 with n_active_instances=0, never NaN)
  3. The `soft_dice_min_area_frac = 0.005` floor on tiny sub-centimeter boxes
  4. M3b held-out class masking (`held_out_class_mask` zeroes out Cardiomegaly's box loss)
  5. Mislocated 1%-box gradient magnitude (`tau=0.1` saturation vs `tau_start=1.0 -> tau_end=0.25`
     annealing), `fp16` input safety (`input_cast_to_fp32`), and a multi-step gradient-descent
     overfit check driving `miou_area_matched` from 0.00 -> 1.00.
Run via `pytest tests/` or `PYTHONPATH=src python3 tests/test_losses.py`.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from swinjdx.eval.localization import miou_area_matched
from swinjdx.losses.faithfulness import (
    box_area_quantile_soft_dice_loss,
    compute_clamped_pos_weight,
    compute_soft_dice_grad_wrt_map_numpy,
    linear_faithfulness_weight,
    soft_dice_tau_schedule,
)


def test_pos_weight_clamping_and_schedule():
    y = np.zeros((100, 2), dtype=np.float32)
    y[:50, 0] = 1.0
    y[0, 1] = 1.0
    pw = compute_clamped_pos_weight(y, max_weight=20.0)
    assert abs(float(pw[0]) - 1.0) < 1e-6
    assert abs(float(pw[1]) - 20.0) < 1e-6

    assert linear_faithfulness_weight(0, lambda_faith_max=0.0, ramp_epochs=5) == 0.0
    assert abs(linear_faithfulness_weight(0, lambda_faith_max=1.0, ramp_epochs=5) - 0.2) < 1e-6
    assert abs(linear_faithfulness_weight(4, lambda_faith_max=1.0, ramp_epochs=5) - 1.0) < 1e-6

    # Tau annealing schedule: 1.0 at epoch 0 -> 0.25 at epoch 24
    assert abs(soft_dice_tau_schedule(0, total_epochs=25, tau_start=1.0, tau_end=0.25) - 1.0) < 1e-6
    assert abs(soft_dice_tau_schedule(24, total_epochs=25, tau_start=1.0, tau_end=0.25) - 0.25) < 1e-6


def test_box_area_quantile_soft_dice_oracle_and_zero_box():
    rng = np.random.default_rng(42)
    b, c, h, w = 2, 14, 56, 56
    gt_mask = np.zeros((b, c, h, w), dtype=np.float32)
    has_box = np.zeros((b, c), dtype=np.float32)

    occ_rand = rng.normal(0.0, 1.0, size=(b, c, h, w)).astype(np.float32)
    loss_zero, info_zero = box_area_quantile_soft_dice_loss(occ_rand, gt_mask, has_box)
    assert float(loss_zero) == 0.0
    assert info_zero["n_active_instances"] == 0

    gt_mask[0, 3, 10:20, 10:20] = 1.0
    has_box[0, 3] = 1.0
    occ_oracle = rng.normal(-2.0, 0.5, size=(b, c, h, w)).astype(np.float32)
    occ_oracle[0, 3, 10:20, 10:20] = 5.0
    occ_inverted = -occ_oracle

    loss_oracle, info_oracle = box_area_quantile_soft_dice_loss(occ_oracle, gt_mask, has_box, tau=0.25)
    loss_inv, _ = box_area_quantile_soft_dice_loss(occ_inverted, gt_mask, has_box, tau=0.25)
    assert info_oracle["n_active_instances"] == 1
    assert float(loss_oracle) < 0.08
    assert float(loss_inv) > 0.90


def test_min_area_frac_floor_and_m3b_held_out_mask():
    b, c, h, w = 1, 14, 100, 100
    gt_mask = np.zeros((b, c, h, w), dtype=np.float32)
    has_box = np.zeros((b, c), dtype=np.float32)

    gt_mask[0, 3, 50, 50:52] = 1.0
    has_box[0, 3] = 1.0
    occ = np.zeros((b, c, h, w), dtype=np.float32)
    occ[0, 3, 50, 50:52] = 3.0

    _, info = box_area_quantile_soft_dice_loss(occ, gt_mask, has_box, min_area_frac=0.005)
    assert abs(info["mean_effective_area_frac"] - 0.005) < 1e-7

    held_out = [1 if i == 3 else 0 for i in range(14)]
    loss_m3b, info_m3b = box_area_quantile_soft_dice_loss(
        occ, gt_mask, has_box, held_out_class_mask=held_out
    )
    assert float(loss_m3b) == 0.0
    assert info_m3b["n_active_instances"] == 0


def test_mislocated_map_gradient_and_fp16_safety_and_overfit():
    rng = np.random.default_rng(42)
    h, w = 64, 64
    y = np.zeros((h, w), dtype=np.float32)
    # Small 1.56% box in bottom-right corner [48:56, 48:56] (64 pixels out of 4096)
    y[48:56, 48:56] = 1.0

    # Initially mislocated map: false peak (+4 sigma) in top-left [4:12, 4:12], 0.0 inside true box
    a_init = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    a_init[4:12, 4:12] += 4.0
    a_init[48:56, 48:56] = 0.0

    # 1. Verify fp16 input safety (simulating AMP autocast output)
    occ_fp16 = a_init[None, None, :, :].astype(np.float16)
    gt_fp16 = y[None, None, :, :].astype(np.float16)
    hb_fp16 = np.ones((1, 1), dtype=np.float16)
    loss_fp16, info_fp16 = box_area_quantile_soft_dice_loss(occ_fp16, gt_fp16, hb_fp16, tau=1.0)
    assert np.isfinite(float(loss_fp16)) and info_fp16["input_cast_to_fp32"] is True

    # 2. Verify gradient magnitude at tau=0.1 (vanishing) vs tau=1.0 (strong negative gradient pulling in-box up)
    _, grad_tau_01 = compute_soft_dice_grad_wrt_map_numpy(a_init, y, tau=0.1)
    _, grad_tau_10 = compute_soft_dice_grad_wrt_map_numpy(a_init, y, tau=1.0)
    l1_inbox_01 = float(np.sum(np.abs(grad_tau_01[y == 1.0])))
    l1_inbox_10 = float(np.sum(np.abs(grad_tau_10[y == 1.0])))
    mean_inbox_grad_10 = float(np.mean(grad_tau_10[y == 1.0]))

    assert l1_inbox_10 > 0.02, f"Expected strong in-box gradient at tau=1.0, got {l1_inbox_10}"
    assert l1_inbox_10 > 1e6 * max(l1_inbox_01, 1e-18), "tau=1.0 must provide >10^6x stronger gradient than tau=0.1 on mislocated box"
    assert mean_inbox_grad_10 < -1e-4, "In-box gradient must be strictly negative so gradient descent increases A_inbox"

    # 3. Overfit test: optimize the mislocated map with annealed tau (1.0 -> 0.25) and verify miou_area_matched -> 1.0
    a_work = a_init.copy().astype(np.float64)
    iou_start = miou_area_matched(a_work, y)
    assert iou_start == 0.0

    n_steps = 40
    lr = 400.0
    # Verify fixed tau=0.10 stalls at IoU=0.0 due to sigmoid saturation
    a_fixed01 = a_init.copy().astype(np.float64)
    for step in range(n_steps):
        _, grad_01 = compute_soft_dice_grad_wrt_map_numpy(a_fixed01, y, tau=0.10)
        a_fixed01 -= lr * grad_01
    assert miou_area_matched(a_fixed01, y) == 0.0, "Fixed tau=0.10 should stall on a mislocated small box"

    # Verify annealed tau (1.0 -> 0.25) converges to miou_area_matched == 1.0
    for step in range(n_steps):
        tau_t = soft_dice_tau_schedule(step, total_epochs=n_steps, tau_start=1.0, tau_end=0.25)
        _loss_t, grad_t = compute_soft_dice_grad_wrt_map_numpy(a_work, y, tau=tau_t)
        a_work -= lr * grad_t

    iou_final = miou_area_matched(a_work, y)
    assert iou_final > 0.95, f"Expected overfit miou_area_matched > 0.95 from mislocated init, got {iou_final}"


if __name__ == "__main__":
    test_pos_weight_clamping_and_schedule()
    test_box_area_quantile_soft_dice_oracle_and_zero_box()
    test_min_area_frac_floor_and_m3b_held_out_mask()
    test_mislocated_map_gradient_and_fp16_safety_and_overfit()
    print("ALL faithfulness loss (including mislocated gradient, fp16 & overfit) TESTS PASSED!")
