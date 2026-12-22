"""
Unit tests for swinjdx.data.dataset (CXRDataset, union masks, relative box area,
clinical-safe augmentations with zero horizontal flip, and local-SSD path resolution).
Run via `pytest tests/` or `PYTHONPATH=src python3 tests/test_dataset.py`.
"""
import json
import os
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from swinjdx.data.dataset import (
    CXRDataset,
    apply_clinical_cxr_transform,
    build_union_mask_and_area,
    resolve_image_path,
)
from swinjdx.utils.config import load_class_taxonomy


def _as_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def test_build_union_mask_and_area_multi_instance():
    classes = load_class_taxonomy()["local_classes"]
    # Two disjoint Nodule/Mass boxes on a 448x448 image:
    # Box 1: 10x20 = 200 px; Box 2: 20x15 = 300 px -> union = 500 px
    boxes = [
        {"class_name": "Nodule/Mass", "x_min": 10, "y_min": 20, "x_max": 20, "y_max": 40},
        {"class_name": "Nodule/Mass", "x_min": 200, "y_min": 100, "x_max": 220, "y_max": 115},
    ]
    mask, has_box, area_frac = build_union_mask_and_area(boxes, classes, image_size=448)
    nodule_idx = classes.index("Nodule/Mass")

    assert mask.shape == (14, 448, 448)
    assert has_box[nodule_idx] == 1.0
    assert has_box.sum() == 1.0
    assert int(mask[nodule_idx].sum()) == 500
    assert abs(float(area_frac[nodule_idx]) - (500.0 / (448.0 * 448.0))) < 1e-7


def test_clinical_transform_never_flips_horizontally():
    # Create an image and mask with a bright marker strictly in the LEFT lung (x in [40, 80])
    img = Image.new("L", (448, 448), color=20)
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 200, 80, 240], fill=240)

    mask = np.zeros((14, 448, 448), dtype=np.float32)
    mask[0, 200:240, 40:80] = 1.0

    rng = np.random.default_rng(123)
    for _ in range(10):
        _aug_img, aug_mask, aug_area = apply_clinical_cxr_transform(
            img, mask, rng=rng, max_rot_deg=5.0, brightness_jitter=0.1, contrast_jitter=0.1
        )
        _ys, xs = np.where(aug_mask[0] > 0.5)
        # Center of mass must ALWAYS stay on the left side (x < 120), never flipped to x > 320
        assert float(xs.mean()) < 120.0, f"Horizontal flip detected! Mean x = {xs.mean()}"
        assert float(aug_area[0]) > 0.0


def test_cxr_dataset_and_local_ssd_resolution():
    classes = load_class_taxonomy()["local_classes"]
    with tempfile.TemporaryDirectory() as tmpdir:
        drive_img_dir = os.path.join(tmpdir, "drive_images")
        ssd_img_dir = os.path.join(tmpdir, "local_ssd_images")
        os.makedirs(drive_img_dir, exist_ok=True)
        os.makedirs(ssd_img_dir, exist_ok=True)

        img_id = "test_scan_001"
        drive_path = os.path.join(drive_img_dir, f"{img_id}.png")
        ssd_path = os.path.join(ssd_img_dir, f"{img_id}.png")

        # Write pixel value 50 to Drive copy and 200 to SSD copy so we can verify SSD priority
        Image.new("L", (448, 448), color=50).save(drive_path)
        Image.new("L", (448, 448), color=200).save(ssd_path)

        resolved = resolve_image_path(drive_path, img_id, local_ssd_cache_dir=ssd_img_dir)
        assert resolved == ssd_path

        manifest_path = os.path.join(tmpdir, "test_manifest.jsonl")
        cardio_idx = classes.index("Cardiomegaly")
        mh = [0] * 14
        mh[cardio_idx] = 1
        rec = {
            "image_id": img_id,
            "image_path": drive_path,
            "boxes": [{"class_name": "Cardiomegaly", "x_min": 100, "y_min": 150, "x_max": 300, "y_max": 350}],
            "multi_hot": mh,
            "n_boxes": 1,
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        ds = CXRDataset(
            manifest_path=manifest_path,
            class_list=classes,
            image_size=448,
            is_train=False,
            local_ssd_cache_dir=ssd_img_dir,
            normalize_imagenet=False,
        )
        assert len(ds) == 1
        item = ds[0]
        img_arr = _as_np(item["image"])
        mh_arr = _as_np(item["multi_hot"])
        bm_arr = _as_np(item["box_mask"])
        hb_arr = _as_np(item["has_box"])
        af_arr = _as_np(item["box_area_frac"])

        assert img_arr.shape == (1, 448, 448)
        # Verify it read from SSD (200 / 255.0 ~= 0.784) rather than Drive (50 / 255.0 ~= 0.196)
        assert abs(float(img_arr.mean()) - (200.0 / 255.0)) < 1e-3
        assert mh_arr.shape == (14,) and mh_arr[cardio_idx] == 1.0
        assert bm_arr.shape == (14, 448, 448)
        assert hb_arr[cardio_idx] == 1.0
        expected_area = (200.0 * 200.0) / (448.0 * 448.0)
        assert abs(float(af_arr[cardio_idx]) - expected_area) < 1e-6


if __name__ == "__main__":
    test_build_union_mask_and_area_multi_instance()
    test_clinical_transform_never_flips_horizontally()
    test_cxr_dataset_and_local_ssd_resolution()
    print("ALL dataset TESTS PASSED!")
