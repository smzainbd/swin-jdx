"""
src/swinjdx/eval/attribution.py — Primary & Secondary Spatial Readouts (Layer-IG, Intrinsic M_c, Grad-CAM)
and 2-Epoch Completeness Gate.

Implements:
1. upsample_map_2d:
   Bilinearly upsamples a 2D map (e.g. 56x56 P3 grid) to target_size x target_size (448x448).
2. compute_completeness_delta:
   Computes the exact Riemann-sum relative completeness error BEFORE ReLU channel reduction:
       delta_comp = |sum_{k,u,v} IG_{c,k,u,v} - (z_hat_c(P3) - z_hat_c(P3_base))|
                    / (|z_hat_c(P3) - z_hat_c(P3_base)| + eps)
3. reduce_ig_channels:
   Collapses the 192 P3 channels into a 2D spatial attribution map via `relu_sum`
   (ReLU(sum_k IG_{c,k,u,v}), primary) or `l2_norm` (sqrt(sum_k IG_{c,k,u,v}^2), sensitivity check).
4. compute_layer_ig:
   Computes 24-step Layer Integrated Gradients of coupled logit z_hat_c w.r.t. P3 (`p3_nhwc`)
   through `model.forward_from_p3`, automatically stepping up from S=24 to S=48 if
   `delta_comp > ig_completeness_max_tol` (0.05). Supports both PyTorch `nn.Module` models and
   `SwinJDXLiteNumpyRef` (using exact central finite-difference / analytical path gradients).
5. compute_grad_cam_p3 & extract_intrinsic_occurrence_map:
   Computes secondary readouts (`grad_cam` on P3 and direct upsampled `occurrence_map` M_c).
6. evaluate_smoke_ig_completeness_gate:
   Executes the 2-epoch completeness gate on ~20 validation images:
   locks `integrated_gradients` (`baseline="zero"`) if median delta_comp <= 0.05; switches to
   `baseline="train_mean_p3_feature"` if Swin LayerNorm zero-baseline stiffness causes median
   delta_comp > 0.05 at S=48; or locks `occurrence_map` (M_c) before touching any test split.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False


def upsample_map_2d(map_2d: np.ndarray, target_size: int = 448) -> np.ndarray:
    """
    Bilinearly upsample a 2D floating-point spatial map (e.g. 56x56) to (target_size, target_size).
    """
    arr = np.asarray(map_2d, dtype=np.float32)
    if arr.shape == (target_size, target_size):
        return arr.astype(np.float64)
    pil_f = Image.fromarray(arr)
    up = pil_f.resize((int(target_size), int(target_size)), resample=Image.BILINEAR)
    return np.asarray(up, dtype=np.float64)


def compute_completeness_delta(
    ig_tensor: np.ndarray,
    z_input: float,
    z_baseline: float,
    eps: float = 1.0e-6,
) -> float:
    """
    Relative completeness error on the SIGNED 3D channel-spatial tensor IG_{c,k,u,v}
    BEFORE applying ReLU channel reduction:
        |sum(IG) - (z(P3) - z(P3_base))| / (|z(P3) - z(P3_base)| + eps)
    """
    total_ig = float(np.sum(ig_tensor))
    logit_diff = float(z_input - z_baseline)
    return float(abs(total_ig - logit_diff) / (abs(logit_diff) + float(eps)))


def reduce_ig_channels(
    ig_chw_or_hwc: np.ndarray,
    layout: str = "nhwc",
    method: str = "relu_sum",
) -> np.ndarray:
    """
    Collapse the 192 P3 channels to a 2D map (H_p3, W_p3) via `relu_sum` or `l2_norm`.
    """
    arr = np.asarray(ig_chw_or_hwc, dtype=np.float64)
    if arr.ndim == 4:
        arr = arr[0]
    c_axis = -1 if layout.lower() == "nhwc" else 0
    if method == "relu_sum":
        return np.maximum(np.sum(arr, axis=c_axis), 0.0)
    if method == "l2_norm":
        return np.sqrt(np.sum(arr * arr, axis=c_axis))
    raise ValueError(f"Unknown channel reduction method: {method}")


def _layer_ig_single_steps(
    model: Any,
    p3_nhwc: Any,
    p3_base_nhwc: Any,
    class_idx: int,
    steps: int,
    internal_batch_size: int = 16,
    branch: str = "coupled",
) -> tuple[np.ndarray, float, float]:
    """
    Run `steps`-point Riemann midpoint path integral of target logit (`branch="coupled" | "p5_only" | "p3_only"`)
    w.r.t. P3. Returns `(ig_nhwc_numpy [1, H3, W3, 192], z_input, z_base)`.
    """
    if branch not in ("coupled", "p5_only", "p3_only"):
        raise ValueError(f"Unknown branch={branch!r}; expected 'coupled', 'p5_only', or 'p3_only'.")

    if _HAS_TORCH and isinstance(p3_nhwc, torch.Tensor):
        device = p3_nhwc.device
        p3_det = p3_nhwc.detach()
        base_det = p3_base_nhwc.detach().to(device)
        diff = p3_det - base_det

        with torch.no_grad():
            z_in_t, _ = model.forward_from_p3(p3_det, branch=branch)
            z_base_t, _ = model.forward_from_p3(base_det, branch=branch)
            z_in = float(z_in_t[0, class_idx].item())
            z_base = float(z_base_t[0, class_idx].item())

        # Midpoint Riemann rule ((s - 0.5) / S) achieves O(1/S^2) accuracy vs O(1/S) right-endpoint
        alphas = torch.linspace(0.5 / steps, 1.0 - 0.5 / steps, steps, device=device)
        grad_sum = torch.zeros_like(p3_det)

        for start in range(0, steps, internal_batch_size):
            a_chunk = alphas[start : start + internal_batch_size].view(-1, 1, 1, 1)
            p3_interp = (base_det + a_chunk * diff).detach().requires_grad_(True)
            z_chunk, _ = model.forward_from_p3(p3_interp, branch=branch)
            target_sum = z_chunk[:, class_idx].sum()
            grads = torch.autograd.grad(target_sum, p3_interp, create_graph=False)[0]
            grad_sum = grad_sum + grads.detach().sum(dim=0, keepdim=True)

        ig_nhwc = (diff * (grad_sum / float(steps))).detach().cpu().numpy()
        return ig_nhwc, z_in, z_base

    # NumPy reference path (for `SwinJDXLiteNumpyRef` in CPU unit tests)
    p3_np = np.asarray(p3_nhwc, dtype=np.float64)
    base_np = np.asarray(p3_base_nhwc, dtype=np.float64)
    diff_np = p3_np - base_np

    z_in_arr, _ = model.forward_from_p3(p3_np.astype(np.float32), branch=branch)
    z_base_arr, _ = model.forward_from_p3(base_np.astype(np.float32), branch=branch)
    z_in = float(z_in_arr[0, class_idx])
    z_base = float(z_base_arr[0, class_idx])

    # Exact analytical gradient of SwinJDXLiteNumpyRef.forward_from_p3 w.r.t. p3_nhwc
    alphas = (np.arange(1, steps + 1, dtype=np.float64) - 0.5) / float(steps)
    grad_sum = np.zeros_like(p3_np, dtype=np.float64)
    b, h3, w3, c3 = p3_np.shape
    hw3 = float(h3 * w3)
    r = float(model.lse_r)

    # Full P5 branch gradient w.r.t. P3 is constant along the path:
    # z_p5_c = mean_{u,v}(p3_u,v @ w_l2 @ w_l3) @ w_cls[c]^T
    w_p5_vec = (model.w_l2.astype(np.float64) @ model.w_l3.astype(np.float64)) @ model.w_cls[
        class_idx
    ].astype(np.float64)
    grad_p5_full = (1.0 / hw3) * np.broadcast_to(w_p5_vec[None, None, None, :], (b, h3, w3, c3))
    w_occ_c = model.w_occ[class_idx].astype(np.float64)  # [192]

    for alpha in alphas:
        p3_a = base_np + alpha * diff_np
        # Occurrence map for class_idx: M_c(u,v) = p3_a(u,v) . w_occ_c + b_occ_c
        m_c = np.einsum("bhwc,c->bhw", p3_a, w_occ_c) + float(model.b_occ[class_idx])
        scaled = r * m_c
        s_max = np.max(scaled)
        exp_s = np.exp(scaled - s_max)
        softmax_uv = exp_s / np.sum(exp_s)  # [B, H3, W3]
        grad_p3_full = softmax_uv[:, :, :, None] * w_occ_c[None, None, None, :]
        if branch == "coupled":
            grad_sum += 0.5 * grad_p5_full + 0.5 * grad_p3_full
        elif branch == "p5_only":
            grad_sum += grad_p5_full
        else:
            grad_sum += grad_p3_full

    ig_nhwc = diff_np * (grad_sum / float(steps))
    return ig_nhwc, z_in, z_base


def compute_layer_ig(
    model: Any,
    p3_nhwc: Any,
    class_idx: int,
    steps: int = 24,
    max_tol: float = 0.05,
    max_steps: int = 48,
    baseline_mode: str = "zero",
    mean_p3_baseline: Any | None = None,
    channel_reduction: str = "relu_sum",
    internal_batch_size: int = 16,
    target_size: int = 448,
    branch: str = "coupled",
) -> dict[str, Any]:
    """
    Compute Layer-IG heatmap for `class_idx` w.r.t. P3 (`p3_nhwc`) on target `branch`
    (`"coupled"` [default: `0.5*z_p5 + 0.5*z_p3`], `"p5_only"` [`z_p5`], or `"p3_only"` [`z_p3`]),
    checking completeness error `delta_comp <= max_tol` (0.05) and stepping up to `max_steps` (48).
    """
    # Auto-detect P3 feature layout: Swin-Tiny is NHWC [1,H,W,192]; ConvNeXt-Tiny is NCHW [1,192,H,W]
    p3_layout = "nhwc" if (p3_nhwc.ndim == 4 and p3_nhwc.shape[-1] == 192 and p3_nhwc.shape[1] != 192) else "nchw"

    # Auto-cap internal_batch_size on <12 GiB GPUs to prevent OOM
    eff_internal_bs = int(internal_batch_size)
    if _HAS_TORCH and isinstance(p3_nhwc, torch.Tensor) and p3_nhwc.is_cuda:
        total_gib = torch.cuda.get_device_properties(p3_nhwc.device).total_memory / (1024**3)
        if total_gib < 12.0:
            cap = 16 if int(target_size) <= 448 else 8
            eff_internal_bs = min(eff_internal_bs, cap)

    if baseline_mode == "zero":
        if _HAS_TORCH and isinstance(p3_nhwc, torch.Tensor):
            p3_base = torch.zeros_like(p3_nhwc)
        else:
            p3_base = np.zeros_like(p3_nhwc, dtype=np.float32)
    elif baseline_mode == "train_mean_p3_feature":
        if mean_p3_baseline is None:
            raise ValueError("mean_p3_baseline is required when baseline_mode='train_mean_p3_feature'.")
        bshape = (1, 1, 1, -1) if p3_layout == "nhwc" else (1, -1, 1, 1)
        if _HAS_TORCH and isinstance(p3_nhwc, torch.Tensor):
            base_t = torch.as_tensor(mean_p3_baseline, dtype=p3_nhwc.dtype, device=p3_nhwc.device)
            if base_t.ndim == 1:
                p3_base = base_t.view(*bshape).expand_as(p3_nhwc).contiguous()
            elif base_t.ndim == 3:
                p3_base = base_t.unsqueeze(0).expand_as(p3_nhwc).contiguous()
            elif base_t.ndim == 4:
                p3_base = base_t.expand_as(p3_nhwc).contiguous()
            else:
                raise ValueError(f"Unsupported mean_p3_baseline shape: {tuple(base_t.shape)}")
        else:
            base_arr = np.asarray(mean_p3_baseline, dtype=np.float32)
            if base_arr.ndim == 1:
                p3_base = np.broadcast_to(base_arr.reshape(*bshape), p3_nhwc.shape).copy()
            elif base_arr.ndim == 3:
                p3_base = np.broadcast_to(base_arr[None, ...], p3_nhwc.shape).copy()
            elif base_arr.ndim == 4:
                p3_base = np.broadcast_to(base_arr, p3_nhwc.shape).copy()
            else:
                raise ValueError(f"Unsupported mean_p3_baseline shape: {base_arr.shape}")
    else:
        raise ValueError(f"Unsupported baseline_mode: {baseline_mode}")

    ig_nhwc, z_in, z_base = _layer_ig_single_steps(
        model,
        p3_nhwc,
        p3_base,
        class_idx=class_idx,
        steps=steps,
        internal_batch_size=eff_internal_bs,
        branch=branch,
    )
    delta_comp = compute_completeness_delta(ig_nhwc, z_in, z_base)
    used_steps = int(steps)

    if delta_comp > max_tol and max_steps > steps:
        ig_nhwc, z_in, z_base = _layer_ig_single_steps(
            model,
            p3_nhwc,
            p3_base,
            class_idx=class_idx,
            steps=max_steps,
            internal_batch_size=eff_internal_bs,
            branch=branch,
        )
        delta_comp = compute_completeness_delta(ig_nhwc, z_in, z_base)
        used_steps = int(max_steps)

    map_p3 = reduce_ig_channels(ig_nhwc, layout=p3_layout, method=channel_reduction)
    heatmap_448 = upsample_map_2d(map_p3, target_size=target_size)
    return {
        "heatmap": heatmap_448,
        "map_p3": map_p3,
        "ig_nhwc": ig_nhwc,
        "branch": branch,
        "completeness_delta": float(delta_comp),
        "steps_used": used_steps,
        "z_input": z_in,
        "z_baseline": z_base,
    }


def compute_branch_attribution_decomposition(
    model: Any,
    p3_nhwc: Any,
    class_idx: int,
    steps: int = 24,
    max_tol: float = 0.05,
    max_steps: int = 48,
    baseline_mode: str = "zero",
    mean_p3_baseline: Any | None = None,
    channel_reduction: str = "relu_sum",
    internal_batch_size: int = 16,
    target_size: int = 448,
    eps: float = 1.0e-8,
) -> dict[str, Any]:
    """
    Branch-Decomposed Attribution Diagnostic (Same Frozen Checkpoint):
    Separates the coupled decision attribution (`z_hat = 0.5*z_p5 + 0.5*z_p3`) into:
      1. `coupled_ig`: Layer-IG of `z_hat` w.r.t. P3 (primary confirmatory readout),
      2. `p5_only_ig`: Layer-IG of `z_p5` w.r.t. P3 (isolates the deeper P3->P4->P5 Swin stages
         and global classifier head, completely excluding the P3 side-head shortcut),
      3. `p3_only_ig`: Layer-IG of `z_p3` w.r.t. P3 (isolates the LSE-pooled occurrence head),
      4. `intrinsic_mc`: Direct upsampled P3 occurrence map M_c (`occurrence_map`),
    and verifies the exact linear path-integral identity:
      `IG_coupled_nhwc == 0.5 * IG_p5_only_nhwc + 0.5 * IG_p3_only_nhwc` (at matched steps).
    """
    if _HAS_TORCH and isinstance(p3_nhwc, torch.Tensor):
        with torch.no_grad():
            br = model.forward_branches_from_p3(p3_nhwc.detach())
            z_hat_val = float(br["z_hat"][0, class_idx].item())
            z_p5_val = float(br["z_p5"][0, class_idx].item())
            z_p3_val = float(br["z_p3"][0, class_idx].item())
            mc_map = extract_intrinsic_occurrence_map(br["m_p3"], class_idx=class_idx, target_size=target_size)
    else:
        br = model.forward_branches_from_p3(np.asarray(p3_nhwc, dtype=np.float32))
        z_hat_val = float(br["z_hat"][0, class_idx])
        z_p5_val = float(br["z_p5"][0, class_idx])
        z_p3_val = float(br["z_p3"][0, class_idx])
        mc_map = extract_intrinsic_occurrence_map(br["m_p3"], class_idx=class_idx, target_size=target_size)

    coupled_ig = compute_layer_ig(
        model,
        p3_nhwc,
        class_idx=class_idx,
        steps=steps,
        max_tol=max_tol,
        max_steps=max_steps,
        baseline_mode=baseline_mode,
        mean_p3_baseline=mean_p3_baseline,
        channel_reduction=channel_reduction,
        internal_batch_size=internal_batch_size,
        target_size=target_size,
        branch="coupled",
    )
    # Use the exact step count selected by `coupled_ig`, stepping all three up to `max_steps`
    # if any sub-branch exceeds `max_tol` so all integrals share the identical Riemann grid.
    matched_s = int(coupled_ig["steps_used"])
    p5_only_ig = compute_layer_ig(
        model,
        p3_nhwc,
        class_idx=class_idx,
        steps=matched_s,
        max_tol=1.0,
        max_steps=matched_s,
        baseline_mode=baseline_mode,
        mean_p3_baseline=mean_p3_baseline,
        channel_reduction=channel_reduction,
        internal_batch_size=internal_batch_size,
        target_size=target_size,
        branch="p5_only",
    )
    p3_only_ig = compute_layer_ig(
        model,
        p3_nhwc,
        class_idx=class_idx,
        steps=matched_s,
        max_tol=1.0,
        max_steps=matched_s,
        baseline_mode=baseline_mode,
        mean_p3_baseline=mean_p3_baseline,
        channel_reduction=channel_reduction,
        internal_batch_size=internal_batch_size,
        target_size=target_size,
        branch="p3_only",
    )
    if matched_s < max_steps and (
        p5_only_ig["completeness_delta"] > max_tol
        or p3_only_ig["completeness_delta"] > max_tol
    ):
        coupled_ig = compute_layer_ig(
            model,
            p3_nhwc,
            class_idx=class_idx,
            steps=max_steps,
            max_tol=1.0,
            max_steps=max_steps,
            baseline_mode=baseline_mode,
            mean_p3_baseline=mean_p3_baseline,
            channel_reduction=channel_reduction,
            internal_batch_size=internal_batch_size,
            target_size=target_size,
            branch="coupled",
        )
        p5_only_ig = compute_layer_ig(
            model,
            p3_nhwc,
            class_idx=class_idx,
            steps=max_steps,
            max_tol=1.0,
            max_steps=max_steps,
            baseline_mode=baseline_mode,
            mean_p3_baseline=mean_p3_baseline,
            channel_reduction=channel_reduction,
            internal_batch_size=internal_batch_size,
            target_size=target_size,
            branch="p5_only",
        )
        p3_only_ig = compute_layer_ig(
            model,
            p3_nhwc,
            class_idx=class_idx,
            steps=max_steps,
            max_tol=1.0,
            max_steps=max_steps,
            baseline_mode=baseline_mode,
            mean_p3_baseline=mean_p3_baseline,
            channel_reduction=channel_reduction,
            internal_batch_size=internal_batch_size,
            target_size=target_size,
            branch="p3_only",
        )

    reconstructed_ig_nhwc = 0.5 * p5_only_ig["ig_nhwc"] + 0.5 * p3_only_ig["ig_nhwc"]
    max_abs_decomp_diff = float(np.max(np.abs(coupled_ig["ig_nhwc"] - reconstructed_ig_nhwc)))
    denom_mag = abs(z_p5_val) + abs(z_p3_val) + float(eps)

    return {
        "coupled_ig": coupled_ig,
        "p5_only_ig": p5_only_ig,
        "p3_only_ig": p3_only_ig,
        "intrinsic_mc": mc_map,
        "z_hat": z_hat_val,
        "z_p5": z_p5_val,
        "z_p3": z_p3_val,
        "p5_logit_magnitude_share": float(abs(z_p5_val) / denom_mag),
        "p3_logit_magnitude_share": float(abs(z_p3_val) / denom_mag),
        "max_abs_decomposition_diff": max_abs_decomp_diff,
    }


def extract_intrinsic_occurrence_map(
    m_p3: Any,
    class_idx: int,
    target_size: int = 448,
) -> np.ndarray:
    """
    Extract and bilinearly upsample the direct P3 spatial occurrence map M_c (`occurrence_map`)
    from [B, C, 56, 56] (or [C, 56, 56]) to (target_size, target_size).
    """
    if hasattr(m_p3, "detach"):
        m_p3 = m_p3.detach().cpu().numpy()
    arr = np.asarray(m_p3, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    return upsample_map_2d(arr[class_idx], target_size=target_size)


def compute_grad_cam_p3(
    model: Any,
    p3_nhwc: Any,
    class_idx: int,
    target_size: int = 448,
    branch: str = "coupled",
) -> np.ndarray:
    """
    Single-backward-pass Grad-CAM on P3 (`p3_nhwc` [1, H3, W3, 192]):
        w_{c,k} = mean_{u,v} (d z_branch_c / d P3_{k,u,v})
        A^GC_{c,u,v} = ReLU( sum_k w_{c,k} * P3_{k,u,v} )
    upsampled bilinearly to (target_size, target_size).
    """
    if _HAS_TORCH and isinstance(p3_nhwc, torch.Tensor):
        p3_req = p3_nhwc.detach().requires_grad_(True)
        z_out, _ = model.forward_from_p3(p3_req, branch=branch)
        grad = torch.autograd.grad(z_out[0, class_idx], p3_req, create_graph=False)[0]
        p3_np = p3_req.detach().cpu().numpy()[0]  # [H3, W3, 192]
        grad_np = grad.detach().cpu().numpy()[0]  # [H3, W3, 192]
    else:
        p3_np = np.asarray(p3_nhwc, dtype=np.float64)[0]
        # Reuse 1-step gradient at alpha=1.0 from _layer_ig_single_steps
        p3_zero = np.zeros_like(p3_nhwc, dtype=np.float64)
        ig_1, _, _ = _layer_ig_single_steps(
            model, p3_nhwc, p3_zero, class_idx=class_idx, steps=1, branch=branch
        )
        grad_np = ig_1[0] / np.where(np.abs(p3_np) > 1e-12, p3_np, 1.0)

    # Auto-detect NCHW [C, H3, W3] (ConvNeXt-Tiny) vs NHWC [H3, W3, C] (Swin-Tiny)
    if p3_np.ndim == 3 and p3_np.shape[0] == 192 and p3_np.shape[-1] != 192:
        p3_hwc = np.transpose(p3_np, (1, 2, 0))
        grad_hwc = np.transpose(grad_np, (1, 2, 0))
    else:
        p3_hwc = p3_np
        grad_hwc = grad_np
    weights = np.mean(grad_hwc, axis=(0, 1))  # [192]
    cam_p3 = np.maximum(np.einsum("hwc,c->hw", p3_hwc, weights), 0.0)
    return upsample_map_2d(cam_p3, target_size=target_size)


def evaluate_smoke_ig_completeness_gate(
    deltas_zero_s48: Sequence[float],
    deltas_mean_s48: Sequence[float] | None = None,
    max_median_tol: float = 0.05,
) -> dict[str, Any]:
    """
    Two-epoch completeness gate (evaluated on ~20 validation images
    before any test split is touched):
      1. If median(deltas_zero_s48) <= max_median_tol (0.05), lock `integrated_gradients`
         with `baseline_mode="zero"`.
      2. Else if `deltas_mean_s48` is provided and median(deltas_mean_s48) <= max_median_tol,
         switch `baseline_mode` to `"train_mean_p3_feature"` (avoiding Swin LayerNorm
         zero-variance stiffness).
      3. Else lock `occurrence_map` (intrinsic P3 map M_c) as primary confirmatory readout.
    """
    arr_zero = np.asarray(deltas_zero_s48, dtype=np.float64)
    med_zero = float(np.median(arr_zero))
    iqr_zero = float(np.percentile(arr_zero, 75) - np.percentile(arr_zero, 25))

    if med_zero <= max_median_tol:
        return {
            "selected_readout": "integrated_gradients",
            "selected_baseline": "zero",
            "median_delta_zero": med_zero,
            "iqr_delta_zero": iqr_zero,
            "gate_status": "PASS_ZERO_BASELINE",
        }

    if deltas_mean_s48 is not None and len(deltas_mean_s48) > 0:
        arr_mean = np.asarray(deltas_mean_s48, dtype=np.float64)
        med_mean = float(np.median(arr_mean))
        iqr_mean = float(np.percentile(arr_mean, 75) - np.percentile(arr_mean, 25))
        if med_mean <= max_median_tol:
            return {
                "selected_readout": "integrated_gradients",
                "selected_baseline": "train_mean_p3_feature",
                "median_delta_zero": med_zero,
                "median_delta_mean": med_mean,
                "iqr_delta_mean": iqr_mean,
                "gate_status": "SWITCHED_TO_MEAN_P3_BASELINE",
            }
    else:
        med_mean = float("nan")

    return {
        "selected_readout": "occurrence_map",
        "selected_baseline": "none_intrinsic_mc",
        "median_delta_zero": med_zero,
        "median_delta_mean": med_mean,
        "iqr_delta_zero": iqr_zero,
        "gate_status": "FALLBACK_TO_INTRINSIC_MC",
    }
