"""
src/swinjdx/data/dataset.py — Chest X-Ray Dataset & Clinical Augmentation Pipeline.

Implements:
1. build_union_mask_and_area:
   Converts a list of consensus box dicts (`class_name`, `x_min`, `y_min`, `x_max`, `y_max`)
   into a binary union mask tensor Y in {0, 1}^{C x H x W}, a binary `has_box` vector in {0, 1}^C,
   and a relative box area fraction vector a in [0, 1]^C where a_c = |Y_c| / (H * W).
2. apply_clinical_cxr_transform:
   Applies clinically valid training augmentations (light rotation within +-max_rot_deg and
   brightness/contrast jitter) to both the image and all 14 class union masks simultaneously.
   Clinical invariant: horizontal flip is strictly
   PROHIBITED because situs inversus is rare and flipping left/right hemithoraces invalidates
   cardiac/aortic anatomy (`Cardiomegaly`, `Aortic enlargement`).
3. CXRDataset:
   Reads a JSONL manifest (`train_manifest.jsonl`, `val_manifest.jsonl`, `test_manifest.jsonl`),
   resolves image paths against local NVMe SSD (`local_ssd_cache_dir`) when staged,
   uses shared-memory `multiprocessing.Value` for `set_epoch()` so multi-worker DataLoaders
   always observe per-epoch augmentation diversity, recomputes `has_box` after rotation,
   and applies ImageNet grayscale normalization `(x - 0.449) / 0.226` when enabled.
"""
from __future__ import annotations

import json
import multiprocessing
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance

try:
    import torch
    from torch.utils.data import Dataset as _BaseDataset
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    _BaseDataset = object
    _HAS_TORCH = False


def build_union_mask_and_area(
    boxes: Sequence[dict[str, Any]],
    class_list: Sequence[str],
    image_size: int = 448,
    box_coord_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build per-class binary union mask Y in {0, 1}^{C x H x W}, binary indicator has_box in {0, 1}^C,
    and relative box area fraction a in [0, 1]^C (a_c = |Y_c| / (H * W)).
    """
    c_map = {name: idx for idx, name in enumerate(class_list)}
    n_classes = len(class_list)
    h = w = int(image_size)
    hw = float(h * w)
    scale = (float(image_size) / float(box_coord_size)) if (box_coord_size is not None and int(box_coord_size) > 0) else 1.0

    mask = np.zeros((n_classes, h, w), dtype=np.float32)
    has_box = np.zeros(n_classes, dtype=np.float32)

    for b in boxes or []:
        cls_name = b.get("class_name")
        if cls_name not in c_map:
            continue
        c_idx = c_map[cls_name]
        x0 = int(np.clip(np.floor(float(b["x_min"]) * scale), 0, w))
        y0 = int(np.clip(np.floor(float(b["y_min"]) * scale), 0, h))
        x1 = int(np.clip(np.ceil(float(b["x_max"]) * scale), 0, w))
        y1 = int(np.clip(np.ceil(float(b["y_max"]) * scale), 0, h))
        if x1 > x0 and y1 > y0:
            mask[c_idx, y0:y1, x0:x1] = 1.0
            has_box[c_idx] = 1.0

    area_frac = mask.reshape(n_classes, -1).sum(axis=1) / hw
    return mask.astype(np.float32), has_box.astype(np.float32), area_frac.astype(np.float32)


def apply_clinical_cxr_transform(
    img_pil: Image.Image,
    mask_chw: np.ndarray,
    rng: np.random.Generator,
    max_rot_deg: float = 5.0,
    brightness_jitter: float = 0.10,
    contrast_jitter: float = 0.10,
) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    """
    Apply clinically valid CXR augmentations:
      - Light rotation within [-max_rot_deg, +max_rot_deg] using bilinear resampling on the image
        and nearest-neighbor resampling on each binary class mask so mask boundaries stay exact.
      - Brightness & contrast jitter within [1 - jitter, 1 + jitter].
      - NEVER applies horizontal or vertical flip.
    Recomputes relative box area fraction a_c = |Y_c| / (H * W) after rotation.
    """
    out_img = img_pil
    out_mask = mask_chw.copy()
    n_classes, h, w = out_mask.shape
    hw = float(h * w)

    if max_rot_deg > 0.0:
        angle = float(rng.uniform(-max_rot_deg, max_rot_deg))
        if abs(angle) > 1e-3:
            out_img = out_img.rotate(angle, resample=Image.BILINEAR, fillcolor=0)
            for c in range(n_classes):
                if out_mask[c].sum() > 0:
                    m_pil = Image.fromarray((out_mask[c] * 255.0).astype(np.uint8))
                    m_rot = m_pil.rotate(angle, resample=Image.NEAREST, fillcolor=0)
                    out_mask[c] = (np.asarray(m_rot, dtype=np.float32) >= 128.0).astype(np.float32)

    if brightness_jitter > 0.0:
        b_factor = float(rng.uniform(1.0 - brightness_jitter, 1.0 + brightness_jitter))
        out_img = ImageEnhance.Brightness(out_img).enhance(b_factor)

    if contrast_jitter > 0.0:
        c_factor = float(rng.uniform(1.0 - contrast_jitter, 1.0 + contrast_jitter))
        out_img = ImageEnhance.Contrast(out_img).enhance(c_factor)

    area_frac = out_mask.reshape(n_classes, -1).sum(axis=1) / hw
    return out_img, out_mask.astype(np.float32), area_frac.astype(np.float32)


def resolve_image_path(
    manifest_image_path: str,
    image_id: str,
    local_ssd_cache_dir: str | None = None,
    fallback_dirs: Sequence[str] | None = None,
) -> str:
    """
    Resolve an image path prioritizing local NVMe SSD cache when available,
    falling back to `manifest_image_path` and any `fallback_dirs`.
    """
    fname = f"{image_id}.png"
    if local_ssd_cache_dir:
        for ssd_candidate in (
            os.path.join(local_ssd_cache_dir, fname),
            os.path.join(local_ssd_cache_dir, "images", fname),
        ):
            if os.path.isfile(ssd_candidate):
                return ssd_candidate

    if manifest_image_path and os.path.isfile(manifest_image_path):
        return manifest_image_path

    for d in fallback_dirs or []:
        cand = os.path.join(d, fname)
        if os.path.isfile(cand):
            return cand

    return manifest_image_path


class CXRDataset(_BaseDataset):  # type: ignore[misc]
    """
    PyTorch-compatible Dataset for SwinJDX.
    Uses shared-memory `_epoch` (`multiprocessing.Value`) so multi-worker DataLoaders
    always see updated epoch indices when `set_epoch(epoch)` is called in the main process.
    """

    def __init__(
        self,
        manifest_path: str,
        class_list: Sequence[str],
        image_size: int = 448,
        is_train: bool = False,
        local_ssd_cache_dir: str | None = None,
        fallback_image_dirs: Sequence[str] | None = None,
        seed: int = 42,
        normalize_imagenet: bool = True,
        max_samples: int = 0,
        box_coord_size: int = 448,
    ) -> None:
        if image_size % 32 != 0:
            raise ValueError(
                f"image_size must be divisible by 32 (got {image_size})."
            )
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(f"Manifest JSONL not found: {manifest_path}")

        self.manifest_path = manifest_path
        self.class_list = list(class_list)
        self.image_size = int(image_size)
        self.box_coord_size = int(box_coord_size)
        self.is_train = bool(is_train)
        self.local_ssd_cache_dir = local_ssd_cache_dir
        self.fallback_image_dirs = list(fallback_image_dirs or [])
        self.seed = int(seed)
        self._epoch = multiprocessing.Value("i", 0)
        self.normalize_imagenet = bool(normalize_imagenet)

        self.records: list[dict[str, Any]] = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))
        if int(max_samples) > 0:
            self.records = self.records[: int(max_samples)]

    @property
    def epoch(self) -> int:
        return int(self._epoch.value)

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._epoch.value = int(value)

    def set_epoch(self, epoch: int) -> None:
        """Advance shared-memory epoch counter so clinical augmentations vary across epochs in all workers."""
        self._epoch.value = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.records[idx]
        image_id = str(row["image_id"])
        img_path = resolve_image_path(
            row.get("image_path", ""),
            image_id=image_id,
            local_ssd_cache_dir=self.local_ssd_cache_dir,
            fallback_dirs=self.fallback_image_dirs,
        )
        with Image.open(img_path) as im:
            img_pil = im.convert("L")
            if img_pil.size != (self.image_size, self.image_size):
                from swinjdx.data.resize_and_remap import resize_and_pad_image
                img_pil = resize_and_pad_image(img_pil, self.image_size)

        mask_chw, has_box, area_frac = build_union_mask_and_area(
            row.get("boxes", []),
            class_list=self.class_list,
            image_size=self.image_size,
            box_coord_size=self.box_coord_size,
        )

        if self.is_train:
            cur_epoch = int(self._epoch.value)
            rng = np.random.default_rng(self.seed + cur_epoch * 1_000_003 + idx)
            img_pil, mask_chw, area_frac = apply_clinical_cxr_transform(
                img_pil, mask_chw, rng=rng
            )
            # Recompute has_box in case a tiny corner box rotated completely outside the frame
            has_box = (area_frac > 0.0).astype(np.float32)

        img_arr = np.asarray(img_pil, dtype=np.float32) / 255.0
        if self.normalize_imagenet:
            img_arr = (img_arr - 0.449) / 0.226
        img_chw = img_arr[None, :, :]  # [1, H, W]
        multi_hot = np.asarray(row["multi_hot"], dtype=np.float32)

        if _HAS_TORCH:
            return {
                "image": torch.from_numpy(img_chw),
                "multi_hot": torch.from_numpy(multi_hot),
                "box_mask": torch.from_numpy(mask_chw),
                "has_box": torch.from_numpy(has_box),
                "box_area_frac": torch.from_numpy(area_frac),
                "image_id": image_id,
            }
        return {
            "image": img_chw,
            "multi_hot": multi_hot,
            "box_mask": mask_chw,
            "has_box": has_box,
            "box_area_frac": area_frac,
            "image_id": image_id,
        }
