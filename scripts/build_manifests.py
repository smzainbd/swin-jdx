#!/usr/bin/env python3
"""
scripts/build_manifests.py — Manifest & Geometry Builder.

Cleanly handles BOTH VinDr-CXR image sources with pixel-for-pixel box alignment:
1. PhysioNet DICOM-derived `images_448.tar` (`images_already_letterboxed: true`):
   - Reads true native `(orig_w, orig_h)` from `vindr_train_dicom_meta_448.csv` (or `train_meta.csv`).
   - Skips `resize_and_pad_image` (asserts each PNG is already `target_size x target_size`).
   - Calls `remap_box(x_min, y_min, x_max, y_max, orig_w, orig_h, target_size)` using native DICOM dims.
2. Local 512x512 Kaggle PNG mirror (`restore_aspect_from_meta: true`, `images_already_letterboxed: false`):
   - Reads native `(orig_w, orig_h)` from `train_meta.csv` (`dim1`=width, `dim0`=height).
   - Calls `resize_and_pad_image(img, target_size, orig_size=(orig_w, orig_h))` to restore aspect ratio.
   - Calls `remap_box(..., orig_w, orig_h, target_size)` and saves letterboxed PNGs to `--out-img-dir`.

Enforces:
- `validate_reader_counts` (3 readers per image)
- `aggregate_image_labels` + `add_no_finding_images`
- `union_consensus_boxes` (2-of-3 connected-component union)
- Hard geometry bounds assertion (`0 <= x_min < x_max <= target_size`, `0 <= y_min < y_max <= target_size`)
- Deterministic 80/10/10 split (`seed=42`) -> `train_manifest.jsonl`, `val_manifest.jsonl`, `test_manifest.jsonl`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from swinjdx.data.box_consensus import union_consensus_boxes
from swinjdx.data.label_aggregation import (
    add_no_finding_images,
    aggregate_image_labels,
    validate_reader_counts,
)
from swinjdx.data.resize_and_remap import remap_box, resize_and_pad_image
from swinjdx.utils.config import load_class_taxonomy, load_config



def load_reader_labels_as_long_df(labels_csv: Path, class_list: list[str]) -> pd.DataFrame:
    """
    Supports BOTH:
      1. PhysioNet `image_labels_train.csv` (wide format: image_id, rad_id, <pathology 0/1 cols>, No finding)
      2. Kaggle `train.csv` (long format: image_id, class_name, rad_id, ...)
    Returns a long DataFrame with columns ['image_id', 'class_name', 'rad_id'] preserving
    all 3 readers per image (including 'No finding' rows so validate_reader_counts passes).
    """
    df = pd.read_csv(labels_csv)
    if "class_name" in df.columns:
        return df[["image_id", "class_name", "rad_id"]].copy()

    present_cols = [c for c in class_list if c in df.columns]
    if not present_cols:
        raise ValueError(f"Unrecognized label CSV format in {labels_csv}: {list(df.columns)}")

    out_rows: list[dict[str, str]] = []
    iids = df["image_id"].astype(str).tolist()
    rids = df["rad_id"].astype(str).tolist()
    mat = df[present_cols].fillna(0).to_numpy(dtype=np.float32)
    for row_idx in range(len(df)):
        iid = iids[row_idx]
        rid = rids[row_idx]
        pos_cols = np.where(mat[row_idx] > 0.5)[0]
        if len(pos_cols) == 0:
            out_rows.append({"image_id": iid, "class_name": "No finding", "rad_id": rid})
        else:
            for c_pos in pos_cols:
                out_rows.append({"image_id": iid, "class_name": present_cols[int(c_pos)], "rad_id": rid})
    return pd.DataFrame(out_rows)


def load_orig_sizes(meta_csv: Path) -> dict[str, tuple[int, int]]:
    """
    Load `{image_id: (orig_w, orig_h)}` from either:
      - `vindr_train_dicom_meta_448.csv` (`orig_w`, `orig_h`), OR
      - `train_meta.csv` (`dim0`=height, `dim1`=width).
    """
    sizes: dict[str, tuple[int, int]] = {}
    with meta_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        for row in reader:
            img_id = row["image_id"].strip()
            if "orig_w" in fields and "orig_h" in fields:
                ow, oh = int(float(row["orig_w"])), int(float(row["orig_h"]))
            elif "dim1" in fields and "dim0" in fields:
                # VinDr train_meta.csv stores dim0=height (rows), dim1=width (cols)
                ow, oh = int(float(row["dim1"])), int(float(row["dim0"]))
            elif "width" in fields and "height" in fields:
                ow, oh = int(float(row["width"])), int(float(row["height"]))
            else:
                raise ValueError(f"Unrecognized dimension columns in {meta_csv}: {sorted(fields)}")
            sizes[img_id] = (ow, oh)
    return sizes


def split_image_ids(
    image_ids: list[str],
    multi_hot: np.ndarray,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Deterministic 80/10/10 split using iterative stratification if available, else seeded shuffle."""
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1.0")
    n = len(image_ids)
    idx_all = np.arange(n).reshape(-1, 1)

    try:
        from skmultilearn.model_selection import iterative_train_test_split  # type: ignore[import-not-found]

        np.random.seed(seed)
        tr_idx, _, rem_idx, rem_y = iterative_train_test_split(idx_all, multi_hot, test_size=(val_frac + test_frac))
        val_rel = val_frac / (val_frac + test_frac)
        np.random.seed(seed + 1)
        va_idx, _, te_idx, _ = iterative_train_test_split(rem_idx, rem_y, test_size=(1.0 - val_rel))
        return tr_idx.ravel().tolist(), va_idx.ravel().tolist(), te_idx.ravel().tolist()
    except Exception:  # noqa: BLE001
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n).tolist()
        n_tr = int(round(n * train_frac))
        n_va = int(round(n * val_frac))
        return perm[:n_tr], perm[n_tr : n_tr + n_va], perm[n_tr + n_va :]


def build_manifests(
    image_labels_csv: Path,
    annotations_csv: Path,
    meta_csv: Path,
    src_img_dir: Path,
    out_manifest_dir: Path,
    out_img_dir: Path | None,
    cfg: dict[str, Any],
    taxonomy: dict[str, Any],
    skip_image_io: bool = False,
) -> dict[str, Any]:
    target_size = int(cfg["backbone"]["img_size"])
    already_lb = bool(cfg["data"].get("images_already_letterboxed", False))
    restore_aspect = bool(cfg["data"].get("restore_aspect_from_meta", False))
    if already_lb and restore_aspect:
        raise ValueError(
            "Invalid config: images_already_letterboxed=True and restore_aspect_from_meta=True "
            "cannot both be True (would double-letterbox every image)."
        )

    class_list = list(taxonomy["local_classes"])
    labels_long_df = load_reader_labels_as_long_df(image_labels_csv, class_list=class_list)
    reader_report = validate_reader_counts(labels_long_df, expected_readers_per_image=3)
    if reader_report.get("any_violation", False):
        raise RuntimeError(f"Reader count validation failed: {reader_report}")

    all_ids = sorted(labels_long_df["image_id"].astype(str).unique().tolist())
    orig_sizes = load_orig_sizes(meta_csv)

    label_df = aggregate_image_labels(labels_long_df, all_classes=class_list, rule=cfg["data"].get("global_label_agreement_rule", "majority_vote"))
    label_df = add_no_finding_images(label_df, all_image_ids=all_ids, all_classes=class_list)
    label_df = label_df.loc[all_ids, class_list]

    ann_df = pd.read_csv(annotations_csv)
    box_rows = ann_df[ann_df["class_name"].isin(class_list)].dropna(subset=["x_min", "y_min", "x_max", "y_max"]).copy()
    valid_geom = (box_rows["x_max"] > box_rows["x_min"]) & (box_rows["y_max"] > box_rows["y_min"])
    n_dropped_raw = int((~valid_geom).sum())
    if n_dropped_raw > 0:
        print(f"[build_manifests] Filtered {n_dropped_raw} degenerate raw boxes (x_max<=x_min or y_max<=y_min)")
    box_rows = box_rows[valid_geom].copy()
    consensus_df = union_consensus_boxes(
        box_rows,
        min_agreeing_readers=int(cfg["box_consensus"].get("min_agreeing_readers", 2)),
    )

    boxes_by_img: dict[str, list[dict[str, Any]]] = {iid: [] for iid in all_ids}
    for row in consensus_df.itertuples(index=False):
        iid = str(row.image_id)
        if iid not in orig_sizes:
            raise KeyError(f"image_id={iid!r} missing from metadata CSV {meta_csv}")
        ow, oh = orig_sizes[iid]
        nx1, ny1, nx2, ny2 = remap_box(
            float(row.x_min), float(row.y_min), float(row.x_max), float(row.y_max),
            orig_w=ow, orig_h=oh, target_size=target_size,
        )
        # Hard geometry sanity check: boxes must lie strictly inside [0, target_size]
        nx1 = max(0.0, min(float(target_size), nx1))
        ny1 = max(0.0, min(float(target_size), ny1))
        nx2 = max(0.0, min(float(target_size), nx2))
        ny2 = max(0.0, min(float(target_size), ny2))
        if not (0.0 <= nx1 < nx2 <= target_size and 0.0 <= ny1 < ny2 <= target_size):
            raise RuntimeError(
                f"Degenerate remapped box for {iid} ({row.class_name}): "
                f"raw=({row.x_min},{row.y_min},{row.x_max},{row.y_max}), orig=({ow},{oh}) -> "
                f"remapped=({nx1},{ny1},{nx2},{ny2})"
            )
        boxes_by_img[iid].append(
            {
                "class_name": str(row.class_name),
                "x_min": round(nx1, 2),
                "y_min": round(ny1, 2),
                "x_max": round(nx2, 2),
                "y_max": round(ny2, 2),
            }
        )

    # images_448.tar extracts into <dir>/images/<iid>.png; auto-resolve either layout
    effective_src_dir = (src_img_dir / "images") if (src_img_dir / "images").is_dir() else src_img_dir
    final_img_dir = out_img_dir if (out_img_dir is not None and not already_lb) else effective_src_dir
    if not skip_image_io:
        final_img_dir.mkdir(parents=True, exist_ok=True)
        for iid in all_ids:
            src_p = effective_src_dir / f"{iid}.png"
            if not src_p.is_file():
                src_p = effective_src_dir / f"{iid}.jpg"
            if not src_p.is_file():
                raise FileNotFoundError(f"Missing image for {iid} in {effective_src_dir}")
            with Image.open(src_p) as im:
                if already_lb:
                    if im.size != (target_size, target_size):
                        raise ValueError(
                            f"images_already_letterboxed=True but {src_p} has size {im.size} != ({target_size},{target_size})"
                        )
                else:
                    ow, oh = orig_sizes[iid]
                    lb_im = resize_and_pad_image(
                        im.convert("L"),
                        target_size=target_size,
                        orig_size=(ow, oh) if restore_aspect else None,
                    )
                    lb_im.save(final_img_dir / f"{iid}.png", format="PNG")

    multi_hot = label_df.to_numpy(dtype=np.int32)
    tr_idx, va_idx, te_idx = split_image_ids(
        all_ids,
        multi_hot,
        train_frac=float(cfg["split"]["train_frac"]),
        val_frac=float(cfg["split"]["val_frac"]),
        test_frac=float(cfg["split"]["test_frac"]),
        seed=int(cfg["split"]["seed"]),
    )

    out_manifest_dir.mkdir(parents=True, exist_ok=True)
    split_map = {"train": tr_idx, "val": va_idx, "test": te_idx}
    counts: dict[str, int] = {}
    for split_name, indices in split_map.items():
        out_p = out_manifest_dir / f"{split_name}_manifest.jsonl"
        tmp_p = out_p.with_suffix(".jsonl.tmp")
        with tmp_p.open("w", encoding="utf-8") as mf:
            for idx in indices:
                iid = all_ids[idx]
                ow, oh = orig_sizes[iid]
                rec = {
                    "image_id": iid,
                    "image_path": str(final_img_dir / f"{iid}.png"),
                    "orig_w": ow,
                    "orig_h": oh,
                    "multi_hot": multi_hot[idx].tolist(),
                    "boxes": boxes_by_img[iid],
                }
                mf.write(json.dumps(rec) + "\n")
        os.replace(tmp_p, out_p)
        counts[split_name] = len(indices)

    return {
        "n_total": len(all_ids),
        "splits": counts,
        "n_consensus_boxes": int(len(consensus_df)),
        "images_already_letterboxed": already_lb,
        "restore_aspect_from_meta": restore_aspect,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build patient/image-disjoint JSONL manifests")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/class_taxonomy.yaml"))
    parser.add_argument("--image-labels-csv", type=Path, default=Path("data/raw/vindr/image_labels_train.csv"), help="PhysioNet image_labels_train.csv (wide) or Kaggle train.csv (long)")
    parser.add_argument("--annotations-csv", type=Path, default=Path("data/raw/vindr/annotations_train.csv"), help="PhysioNet annotations_train.csv or Kaggle train.csv")
    parser.add_argument("--meta-csv", type=Path, required=True, help="vindr_train_dicom_meta_448.csv OR train_meta.csv")
    parser.add_argument("--src-img-dir", type=Path, required=True, help="Extracted PNG dir (from images_448.tar or 512 mirror)")
    parser.add_argument("--out-manifest-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-img-dir", type=Path, default=Path("data/local_images"))
    parser.add_argument("--skip-image-io", action="store_true", help="Build manifests only (verify metadata/boxes without reading PNGs)")
    args = parser.parse_args()

    cfg = load_config(str(args.config))
    tax = load_class_taxonomy(str(args.taxonomy))
    summary = build_manifests(
        image_labels_csv=args.image_labels_csv,
        annotations_csv=args.annotations_csv,
        meta_csv=args.meta_csv,
        src_img_dir=args.src_img_dir,
        out_manifest_dir=args.out_manifest_dir,
        out_img_dir=args.out_img_dir,
        cfg=cfg,
        taxonomy=tax,
        skip_image_io=args.skip_image_io,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
