"""
src/swinjdx/data/chexlocalize.py — Stanford AIMI CheXlocalize Loader & Pure-NumPy COCO RLE Decoder.

Supports:
- Decoding COCO compressed (LEB128 ASCII), uncompressed RLE masks, and list-of-RLEs unions from
  `gt_segmentations_val.json`, `gt_segmentations_test.json`, and `hb_segmentations_test.json`
  using `pycocotools` when installed, with a zero-dependency exact pure-NumPy fallback.
- Frontal-only filtering (`m7.chexpert_frontal_only: true`).
- Exact aspect-preserving letterbox alignment of both radiograph (bilinear) and binary masks
  (nearest-neighbor) via `swinjdx.data.resize_and_remap.compute_resize_params`.
- Harmonized tight bounding-box mask conversion (`mask_to_tight_box_mask`) for external box-to-box evaluation.
- Ontology alignment from `configs/class_taxonomy.yaml` (handling `Airspace Opacity` <-> `Lung Opacity`).
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset as _BaseDataset

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _BaseDataset = object  # type: ignore[misc, assignment]
    _HAS_TORCH = False


# CheXlocalize JSON uses "Airspace Opacity" in some releases and "Lung Opacity" in others.
CHEXLOCALIZE_ALIASES: dict[str, list[str]] = {
    "Lung Opacity": ["Lung Opacity", "Airspace Opacity"],
    "Pleural Effusion": ["Pleural Effusion", "Pleural effusion"],
    "Atelectasis": ["Atelectasis"],
    "Cardiomegaly": ["Cardiomegaly"],
    "Consolidation": ["Consolidation"],
    "Pneumothorax": ["Pneumothorax"],
    "Lung Lesion": ["Lung Lesion"],
}


def _decode_coco_compressed_rle_numpy(counts_str: str | bytes, h: int, w: int) -> np.ndarray:
    """
    Exact pure-NumPy decoder for COCO compressed RLE strings (LEB128 + delta encoding,
    Fortran column-major order), matching `pycocotools.mask.decode`.
    """
    s = counts_str.decode("ascii") if isinstance(counts_str, (bytes, bytearray)) else str(counts_str)
    cnts: list[int] = []
    p = 0
    n = len(s)
    while p < n:
        x = 0
        k = 0
        more = True
        while more and p < n:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)

    total = int(h) * int(w)
    flat = np.zeros(total, dtype=np.uint8)
    idx = 0
    val = 0
    for run in cnts:
        end = min(idx + max(int(run), 0), total)
        if val == 1 and end > idx:
            flat[idx:end] = 1
        idx = end
        val ^= 1
    return flat.reshape((int(h), int(w)), order="F")


def decode_coco_rle(rle: dict[str, Any] | list[dict[str, Any]]) -> np.ndarray:
    """
    Decode a COCO RLE dict `{'size': [H, W], 'counts': ...}` or a non-empty list of RLE dicts
    (taking their pixel-wise union) into a uint8 binary mask (H, W).
    """
    if isinstance(rle, list):
        if not rle:
            raise ValueError("Cannot decode empty RLE list")
        union_mask: np.ndarray | None = None
        for item in rle:
            decoded = decode_coco_rle(item)
            union_mask = decoded if union_mask is None else np.maximum(union_mask, decoded)
        assert union_mask is not None
        return union_mask

    if not isinstance(rle, dict) or "size" not in rle or "counts" not in rle:
        raise ValueError(f"Invalid RLE object: {rle!r}")
    h, w = int(rle["size"][0]), int(rle["size"][1])
    counts = rle["counts"]

    # Fast path if pycocotools is installed
    decoded = None
    try:
        from pycocotools import mask as mask_utils  # type: ignore[import-not-found]

        rle_in = {"size": [h, w], "counts": counts.encode("ascii") if isinstance(counts, str) else counts}
        decoded = mask_utils.decode(rle_in)
    except (ImportError, ValueError, TypeError, KeyError):
        decoded = None
    if decoded is not None:
        return (np.asarray(decoded) > 0).astype(np.uint8)

    if isinstance(counts, (str, bytes, bytearray)):
        return _decode_coco_compressed_rle_numpy(counts, h, w)

    # Uncompressed RLE list of run lengths
    total = h * w
    flat = np.zeros(total, dtype=np.uint8)
    idx = 0
    val = 0
    for run in counts:
        end = min(idx + int(run), total)
        if val == 1 and end > idx:
            flat[idx:end] = 1
        idx = end
        val ^= 1
    return flat.reshape((h, w), order="F")


def encode_coco_uncompressed_rle(mask_hw: np.ndarray) -> dict[str, Any]:
    """Encode a 2D binary mask (H, W) into uncompressed COCO RLE (useful for unit tests)."""
    arr = (np.asarray(mask_hw) > 0).astype(np.uint8)
    h, w = arr.shape
    flat = arr.reshape(-1, order="F")
    counts: list[int] = []
    cur_val = 0
    cur_run = 0
    for px in flat:
        if int(px) == cur_val:
            cur_run += 1
        else:
            counts.append(cur_run)
            cur_val = int(px)
            cur_run = 1
    counts.append(cur_run)
    return {"size": [int(h), int(w)], "counts": counts}


def mask_to_tight_box_mask(mask_hw: np.ndarray) -> np.ndarray:
    """Convert a binary segmentation mask (H, W) into per-component tight bounding-box masks for Box-to-Box DiD."""
    from scipy.ndimage import label as cc_label

    m = np.asarray(mask_hw) > 0.5
    out = np.zeros(m.shape, dtype=np.float32)
    if not np.any(m):
        return out
    labeled, n_comp = cc_label(m, structure=np.ones((3, 3), dtype=int))
    for comp_id in range(1, int(n_comp) + 1):
        ys, xs = np.where(labeled == comp_id)
        if len(ys) > 0:
            out[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1] = 1.0
    return out


def letterbox_mask_2d(mask_hw: np.ndarray, orig_w: int, orig_h: int, target_size: int) -> np.ndarray:
    """Aspect-preserving nearest-neighbor letterbox resize for binary masks (exact parity with image)."""
    from swinjdx.data.resize_and_remap import compute_resize_params

    p = compute_resize_params(orig_w, orig_h, target_size)
    m_pil = Image.fromarray((np.asarray(mask_hw) > 0.5).astype(np.uint8) * 255)
    resized = m_pil.resize((p["new_w"], p["new_h"]), Image.Resampling.NEAREST)
    canvas = Image.new("L", (target_size, target_size), color=0)
    canvas.paste(resized, (p["pad_left"], p["pad_top"]))
    return (np.asarray(canvas, dtype=np.float32) > 127.5).astype(np.float32)


def resolve_chexlocalize_image_path(cxr_id: str, image_roots: Sequence[str | Path]) -> Path:
    """
    Resolve CheXlocalize ID (e.g. 'patient64741_study1_view1_frontal') to its CheXpert JPG path.
    Checks `<root>/patient64741/study1/view1_frontal.jpg` and `<root>/{valid,test}/...`.
    """
    parts = cxr_id.split("_")
    rel_candidates = [f"{cxr_id}.jpg", f"{cxr_id}.png"]
    if len(parts) >= 3:
        patient = parts[0]
        study = parts[1]
        view = "_".join(parts[2:])
        rel_candidates.insert(0, os.path.join(patient, study, f"{view}.jpg"))
        rel_candidates.insert(1, os.path.join("valid", patient, study, f"{view}.jpg"))
        rel_candidates.insert(2, os.path.join("test", patient, study, f"{view}.jpg"))

    for root in image_roots:
        rpath = Path(root)
        for rel in rel_candidates:
            cand = rpath / rel
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        f"Could not locate CheXpert radiograph for cxr_id={cxr_id!r} under roots={[str(r) for r in image_roots]}"
    )


def build_vindr_to_chexlocalize_index_map(
    taxonomy: dict[str, Any],
    include_candidates: bool = False,
) -> dict[int, tuple[str, list[str]]]:
    """
    Map VinDr 14-class index -> (vindr_class_name, [chexlocalize_json_keys])
    strictly from `configs/class_taxonomy.yaml`.
    """
    local_classes = list(taxonomy["local_classes"])
    mapping = taxonomy["chexpert_mapping"]
    out: dict[int, tuple[str, list[str]]] = {}
    for c_idx, v_name in enumerate(local_classes):
        info = mapping.get(v_name, {})
        if not info.get("chexlocalize", False):
            continue
        status = str(info.get("status", "none"))
        if status != "confirmed" and not (include_candidates and status == "candidate"):
            continue
        chex_name = str(info.get("chexpert", ""))
        if not chex_name:
            continue
        aliases = CHEXLOCALIZE_ALIASES.get(chex_name, [chex_name])
        out[c_idx] = (v_name, aliases)
    return out


class CheXlocalizeDataset(_BaseDataset):  # type: ignore[misc]
    """
    PyTorch/NumPy Dataset for Stanford AIMI CheXlocalize (`val` or `test`, frontal only).
    Returns aspect-preserving 448x448 radiograph + aligned 14-channel VinDr-indexed masks.
    """

    def __init__(
        self,
        gt_seg_json_path: str | Path,
        image_roots: Sequence[str | Path],
        taxonomy: dict[str, Any],
        image_size: int = 448,
        frontal_only: bool = True,
        include_candidates: bool = False,
        box_to_box: bool = False,
        normalize_imagenet: bool = True,
    ) -> None:
        self.gt_seg_json_path = Path(gt_seg_json_path)
        if not self.gt_seg_json_path.is_file():
            raise FileNotFoundError(f"CheXlocalize segmentation JSON not found: {self.gt_seg_json_path}")

        self.image_roots = [Path(r) for r in image_roots]
        self.class_list = list(taxonomy["local_classes"])
        self.n_classes = len(self.class_list)
        self.image_size = int(image_size)
        self.frontal_only = bool(frontal_only)
        self.box_to_box = bool(box_to_box)
        self.normalize_imagenet = bool(normalize_imagenet)
        self.vindr_to_chex = build_vindr_to_chexlocalize_index_map(
            taxonomy, include_candidates=include_candidates
        )

        with self.gt_seg_json_path.open("r", encoding="utf-8") as f:
            raw_gt: dict[str, dict[str, Any]] = json.load(f)

        self.records: list[tuple[str, dict[str, Any]]] = []
        for cxr_id, seg_dict in sorted(raw_gt.items()):
            if self.frontal_only and "lateral" in cxr_id.lower():
                continue
            self.records.append((cxr_id, seg_dict))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from swinjdx.data.resize_and_remap import resize_and_pad_image

        cxr_id, seg_dict = self.records[idx]
        img_path = resolve_chexlocalize_image_path(cxr_id, self.image_roots)
        with Image.open(img_path) as im:
            img_gray = im.convert("L")
            orig_w, orig_h = img_gray.size
            img_lb = resize_and_pad_image(img_gray, self.image_size)

        img_arr = np.asarray(img_lb, dtype=np.float32) / 255.0
        if self.normalize_imagenet:
            img_arr = (img_arr - 0.449) / 0.226
        img_chw = img_arr[None, :, :]

        mask_chw = np.zeros((self.n_classes, self.image_size, self.image_size), dtype=np.float32)
        has_mask = np.zeros((self.n_classes,), dtype=np.float32)

        for c_idx, (_v_name, aliases) in self.vindr_to_chex.items():
            rle_obj = None
            for alias in aliases:
                if seg_dict.get(alias):
                    rle_obj = seg_dict[alias]
                    break
            if rle_obj is None:
                continue
            raw_m = decode_coco_rle(rle_obj)
            if int(raw_m.sum()) == 0:
                continue
            m_lb = letterbox_mask_2d(raw_m, orig_w=orig_w, orig_h=orig_h, target_size=self.image_size)
            if self.box_to_box:
                m_lb = mask_to_tight_box_mask(m_lb)
            if float(m_lb.sum()) > 0.0:
                mask_chw[c_idx] = m_lb
                has_mask[c_idx] = 1.0

        if _HAS_TORCH:
            return {
                "image": torch.from_numpy(img_chw),
                "gt_mask": torch.from_numpy(mask_chw),
                "has_mask": torch.from_numpy(has_mask),
                "image_id": cxr_id,
            }
        return {
            "image": img_chw,
            "gt_mask": mask_chw,
            "has_mask": has_mask,
            "image_id": cxr_id,
        }
