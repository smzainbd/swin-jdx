"""
Unit tests for swinjdx.data.resize_and_remap.
Run via `pytest tests/` or `PYTHONPATH=src python3 tests/test_resize_and_remap.py`.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from swinjdx.data.resize_and_remap import (
    compute_resize_params,
    remap_box,
    resize_and_pad_image,
)


def test_resize_and_remap():
    orig_w, orig_h = 2000, 2500
    target = 448

    params = compute_resize_params(orig_w, orig_h, target)
    assert params["new_w"] <= target and params["new_h"] <= target
    assert params["new_h"] == target or params["new_w"] == target

    cx, cy = orig_w / 2, orig_h / 2
    box = (cx - 10, cy - 10, cx + 10, cy + 10)
    rx_min, ry_min, rx_max, ry_max = remap_box(*box, orig_w, orig_h, target)
    remapped_center_x = (rx_min + rx_max) / 2
    remapped_center_y = (ry_min + ry_max) / 2
    assert abs(remapped_center_x - target / 2) < 1.0
    assert abs(remapped_center_y - target / 2) < 1.0

    rx_min_tl, _, _, _ = remap_box(0, 0, 10, 10, orig_w, orig_h, target)
    assert params["pad_left"] > 0
    assert abs(rx_min_tl - params["pad_left"]) < 1.0

    img = Image.new("L", (orig_w, orig_h), color=128)
    draw = ImageDraw.Draw(img)
    draw.rectangle([cx - 10, cy - 10, cx + 10, cy + 10], fill=255)
    padded = resize_and_pad_image(img, target)
    assert padded.size == (target, target)

    arr = np.array(padded)
    ys, xs = np.where(arr > 200)
    assert abs(xs.mean() - remapped_center_x) < 3.0
    assert abs(ys.mean() - remapped_center_y) < 3.0

    sq_params = compute_resize_params(1000, 1000, target)
    assert sq_params["pad_left"] == 0 and sq_params["pad_top"] == 0

    squashed = img.resize((512, 512), Image.BILINEAR)
    restored = resize_and_pad_image(squashed, target, orig_size=(orig_w, orig_h))
    arr_restored = np.array(restored)
    ys_r, xs_r = np.where(arr_restored > 200)
    assert abs(xs_r.mean() - remapped_center_x) < 3.0
    assert abs(ys_r.mean() - remapped_center_y) < 3.0
    assert arr_restored[target // 2, params["pad_left"] // 2] == 0


if __name__ == "__main__":
    test_resize_and_remap()
    print("ALL resize_and_remap TESTS PASSED")
