"""
src/swinjdx/models/swin_jdx.py — Coupled Two-Head SwinJDX-Lite Architecture (M2/M3).

Implements:
1. to_nchw:
   Permutes timm SwinTransformer NHWC spatial feature maps [B, H, W, C] to NCHW [B, C, H, W].
2. lse_spatial_pool:
   Log-Sum-Exp spatial pooling over the stride-8 P3 occurrence map M in R^{B x C x H_p3 x W_p3}:
       z_c^(P3) = (1 / r) * log( (1 / (H_p3 * W_p3)) * sum_{u,v} exp(r * M_{c,u,v}) )
   with numerical stability (subtracting spatial max before exponentiation).
3. SwinJDXLite (PyTorch nn.Module when torch is installed) and SwinJDXLiteNumpyRef
   (exact NumPy reference module for CPU/CI environments without torch/timm):
   Guarantees mathematically identical outputs between `forward(x)` and
   `forward_from_p3(p3_nhwc)` (`|z_hat_forward - z_hat_from_p3| < 1e-6`), which is
   required for 24/48-step Layer Integrated Gradients w.r.t. P3.
"""
from __future__ import annotations

from typing import Any

import numpy as np

try:
    import torch
    from torch import nn
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    _HAS_TORCH = False


def to_nchw(feat: Any, expected_c: int) -> Any:
    """
    Convert a 4D feature map from NHWC [B, H, W, C] to NCHW [B, C, H, W] when channels
    are in the last dimension. Works identically on `torch.Tensor` and `np.ndarray`.
    """
    if feat.ndim == 4 and feat.shape[-1] == expected_c and feat.shape[1] != expected_c:
        if _HAS_TORCH and isinstance(feat, torch.Tensor):
            return feat.permute(0, 3, 1, 2).contiguous()
        return np.transpose(feat, (0, 3, 1, 2)).copy()
    return feat


def lse_spatial_pool(m_p3: Any, r: float = 5.0) -> Any:
    """
    Numerically stable Log-Sum-Exp spatial pooling over (H, W) dimensions (-2, -1):
        z_c^(P3) = (1 / r) * (logsumexp(r * M_{c,u,v}) - log(H * W))
    Works on both `torch.Tensor` and `np.ndarray`.
    """
    hw = float(m_p3.shape[-2] * m_p3.shape[-1])
    if _HAS_TORCH and isinstance(m_p3, torch.Tensor):
        flat = m_p3.float().flatten(-2)
        return (torch.logsumexp(r * flat, dim=-1) - float(np.log(hw))) / float(r)

    flat = m_p3.reshape(m_p3.shape[0], m_p3.shape[1], -1)
    scaled = r * flat
    m_max = np.max(scaled, axis=-1, keepdims=True)
    lse = np.squeeze(m_max, axis=-1) + np.log(np.sum(np.exp(scaled - m_max), axis=-1))
    return (lse - np.log(hw)) / float(r)


if _HAS_TORCH:
    class SwinJDXLite(nn.Module):
        """
        Coupled P3 occurrence head + P5 global classifier head on Swin-Tiny (`timm`).
        """

        def __init__(self, cfg: dict, n_classes: int = 14) -> None:
            super().__init__()
            import timm

            backbone_name = str(cfg["backbone"]["name"])
            self._is_convnext = "convnext" in backbone_name.lower()
            img_size = int(cfg["backbone"]["img_size"])
            if (not self._is_convnext) and (img_size % 224 != 0):
                raise ValueError(f"Swin-Tiny requires img_size divisible by 224, got {img_size}")

            create_kwargs = {
                "pretrained": bool(cfg["backbone"].get("pretrained", True)),
                "in_chans": int(cfg["backbone"].get("in_chans", 1)),
                "features_only": True,
                "out_indices": (1, 2, 3),  # [P3 (stride 8, C=192), P4 (stride 16, C=384), P5 (stride 32, C=768)]
            }
            if not self._is_convnext:
                create_kwargs["img_size"] = img_size

            self.backbone = timm.create_model(backbone_name, **create_kwargs)
            if bool(cfg.get("train", {}).get("gradient_checkpointing", False)) and hasattr(
                self.backbone, "set_grad_checkpointing"
            ):
                self.backbone.set_grad_checkpointing(True)
            self.p3_norm = nn.LayerNorm(192)
            self.p5_norm = nn.LayerNorm(768)
            self.occurrence_head = nn.Conv2d(192, n_classes, kernel_size=1)
            self.classifier_head = nn.Linear(768, n_classes)
            self.lse_r = float(cfg.get("occurrence_head", {}).get("lse_r", 5.0))

        @staticmethod
        def _apply_token_norm(feat_nchw: torch.Tensor, ln: nn.LayerNorm) -> torch.Tensor:
            """Apply per-token LayerNorm over the channel axis of an NCHW tensor."""
            return ln(feat_nchw.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()

        def _compute_heads(
            self,
            p3_nhwc: torch.Tensor,
            p5_nhwc: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            """
            Compute normalized P3/P5 head outputs and parameter-free 14x14 P5 CAM:
              - `z_hat`:  coupled logit 0.5 * z_p5 + 0.5 * z_p3  [B, C]
              - `z_p5`:   P5-only global classifier logit       [B, C]
              - `z_p3`:   P3-only LSE-pooled occurrence logit   [B, C]
              - `m_p3`:   P3 spatial occurrence map             [B, C, H3, W3]
              - `cam_p5`: P5 spatial class activation map       [B, C, H5, W5]
            """
            p3_norm_nchw = self._apply_token_norm(to_nchw(p3_nhwc, 192), self.p3_norm)
            p5_norm_nchw = self._apply_token_norm(to_nchw(p5_nhwc, 768), self.p5_norm)
            m_p3 = self.occurrence_head(p3_norm_nchw)
            z_p3 = lse_spatial_pool(m_p3, r=self.lse_r)
            cam_p5 = (
                torch.einsum("ck,bkhw->bchw", self.classifier_head.weight, p5_norm_nchw)
                + self.classifier_head.bias[None, :, None, None]
            )
            z_p5 = cam_p5.mean(dim=(-2, -1))
            z_hat = 0.5 * z_p5 + 0.5 * z_p3
            return {
                "z_hat": z_hat,
                "z_p5": z_p5,
                "z_p3": z_p3,
                "m_p3": m_p3,
                "cam_p5": cam_p5,
            }

        def forward_branches_from_p3(self, p3_nhwc: torch.Tensor) -> dict[str, torch.Tensor]:
            """
            Explicit sub-graph from P3 -> (P4 -> P5) returning all branch logits and maps.
            """
            if self._is_convnext:
                p4_nhwc = self.backbone.stages_2(p3_nhwc)
                p5_nhwc = self.backbone.stages_3(p4_nhwc)
            else:
                p4_nhwc = self.backbone.layers_2(p3_nhwc)
                p5_nhwc = self.backbone.layers_3(p4_nhwc)
            return self._compute_heads(p3_nhwc, p5_nhwc)

        def forward_from_p3(
            self,
            p3_nhwc: torch.Tensor,
            branch: str = "coupled",
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """
            Explicit sub-graph from P3 -> (P4 -> P5) + both heads.
            Required for Layer-IG w.r.t. P3 so scaling alpha * P3 re-runs stages 2 and 3.
            `branch` selects which logit is returned for attribution:
              - `"coupled"` (default): `0.5 * z_p5 + 0.5 * z_p3`
              - `"p5_only"`: `z_p5` only (isolates deeper P3->P4->P5 transformer decision path)
              - `"p3_only"`: `z_p3` only (isolates P3 occurrence head LSE path)
            """
            out = self.forward_branches_from_p3(p3_nhwc)
            if branch == "coupled":
                return out["z_hat"], out["m_p3"]
            if branch == "p5_only":
                return out["z_p5"], out["m_p3"]
            if branch == "p3_only":
                return out["z_p3"], out["m_p3"]
            raise ValueError(f"Unknown branch={branch!r}; expected 'coupled', 'p5_only', or 'p3_only'.")

        def forward_with_branches(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            """Run full backbone and return all branch logits, spatial maps, and `p3_nhwc`."""
            p3_nhwc, _, p5_nhwc = self.backbone(x)
            out = self._compute_heads(p3_nhwc, p5_nhwc)
            out["p3_nhwc"] = p3_nhwc
            return out

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            out = self.forward_with_branches(x)
            return out["z_hat"], out["m_p3"], out["p3_nhwc"]


class SwinJDXLiteNumpyRef:
    """
    Deterministic NumPy reference implementation of the SwinJDXLite P3->P4->P5 sub-graph
    and coupled P3/P5 LSE heads for fast CPU unit testing of shapes, NHWC->NCHW permutation,
    `forward` vs. `forward_from_p3` equivalence, and Layer-IG completeness when PyTorch is absent.
    """

    def __init__(self, img_size: int = 224, n_classes: int = 14, lse_r: float = 5.0, seed: int = 42) -> None:
        if img_size % 224 != 0:
            raise ValueError(f"Swin-Tiny requires img_size divisible by 224, got {img_size}")
        self.img_size = int(img_size)
        self.n_classes = int(n_classes)
        self.lse_r = float(lse_r)
        rng = np.random.default_rng(seed)
        self.w_s1 = rng.normal(0.0, 0.05, size=(1, 192)).astype(np.float32)
        self.w_l2 = rng.normal(0.0, 0.05, size=(192, 384)).astype(np.float32)
        self.w_l3 = rng.normal(0.0, 0.05, size=(384, 768)).astype(np.float32)
        self.w_occ = rng.normal(0.0, 0.05, size=(n_classes, 192)).astype(np.float32)
        self.b_occ = np.zeros(n_classes, dtype=np.float32)
        self.w_cls = rng.normal(0.0, 0.05, size=(n_classes, 768)).astype(np.float32)
        self.b_cls = np.zeros(n_classes, dtype=np.float32)

    def _stage1_to_p3_nhwc(self, x_nchw: np.ndarray) -> np.ndarray:
        b, c, h, w = x_nchw.shape
        h3, w3 = h // 8, w // 8
        pooled = x_nchw.reshape(b, c, h3, 8, w3, 8).mean(axis=(3, 5))  # [B, 1, H/8, W/8]
        nhwc = np.transpose(pooled, (0, 2, 3, 1))  # [B, H/8, W/8, 1]
        return np.tanh(nhwc @ self.w_s1).astype(np.float32)  # [B, H/8, W/8, 192]

    def _layers_2(self, p3_nhwc: np.ndarray) -> np.ndarray:
        b, h3, w3, c3 = p3_nhwc.shape
        h4, w4 = h3 // 2, w3 // 2
        pooled = p3_nhwc.reshape(b, h4, 2, w4, 2, c3).mean(axis=(2, 4))
        return (pooled @ self.w_l2).astype(np.float32)  # [B, H/16, W/16, 384]

    def _layers_3(self, p4_nhwc: np.ndarray) -> np.ndarray:
        b, h4, w4, c4 = p4_nhwc.shape
        h5, w5 = h4 // 2, w4 // 2
        pooled = p4_nhwc.reshape(b, h5, 2, w5, 2, c4).mean(axis=(2, 4))
        return (pooled @ self.w_l3).astype(np.float32)  # [B, H/32, W/32, 768]

    def forward_branches_from_p3(self, p3_nhwc: np.ndarray) -> dict[str, np.ndarray]:
        p4_nhwc = self._layers_2(p3_nhwc)
        p5_nhwc = self._layers_3(p4_nhwc)
        p3_nchw = to_nchw(p3_nhwc, 192)  # [B, 192, H/8, W/8]
        p5_nchw = to_nchw(p5_nhwc, 768)  # [B, 768, H/32, W/32]
        m_p3 = np.einsum("kc,bchw->bkhw", self.w_occ, p3_nchw) + self.b_occ[None, :, None, None]
        z_p3 = lse_spatial_pool(m_p3, r=self.lse_r)
        p5_gap = p5_nchw.mean(axis=(-2, -1))
        z_p5 = p5_gap @ self.w_cls.T + self.b_cls[None, :]
        z_hat = 0.5 * z_p5 + 0.5 * z_p3
        return {
            "z_hat": z_hat.astype(np.float32),
            "z_p5": z_p5.astype(np.float32),
            "z_p3": z_p3.astype(np.float32),
            "m_p3": m_p3.astype(np.float32),
        }

    def forward_from_p3(
        self,
        p3_nhwc: np.ndarray,
        branch: str = "coupled",
    ) -> tuple[np.ndarray, np.ndarray]:
        out = self.forward_branches_from_p3(p3_nhwc)
        if branch == "coupled":
            return out["z_hat"], out["m_p3"]
        if branch == "p5_only":
            return out["z_p5"], out["m_p3"]
        if branch == "p3_only":
            return out["z_p3"], out["m_p3"]
        raise ValueError(f"Unknown branch={branch!r}; expected 'coupled', 'p5_only', or 'p3_only'.")

    def forward(self, x_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p3_nhwc = self._stage1_to_p3_nhwc(x_nchw)
        z_hat, m_p3 = self.forward_from_p3(p3_nhwc)
        return z_hat, m_p3, p3_nhwc
