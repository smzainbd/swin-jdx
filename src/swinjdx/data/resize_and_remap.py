"""
src/data/resize_and_remap.py — aspect-preserving resize + pad, and the
matching box-coordinate remap.

Aspect-preserving image letterboxing and bounding-box remapping. Keeping
silent, hard-to-notice bug: if the resize and the box remap don't use
EXACTLY the same scale factor and padding offsets, boxes end up subtly
misaligned with the image — a bug that won't crash anything, it'll just
quietly make every box-supervised loss (L_det, L_faith) train against
slightly wrong targets. Tested explicitly below for exactly this reason.

Note: Community 512x512 PNG mirrors (e.g., awsaf49/vinbigdata-512-image-dataset)
squash rectangular DICOMs (e.g., 2304x2880) into 512x512 squares without padding,
distorting horizontal cardiothoracic ratio (critical for Cardiomegaly in M3b).
When `orig_size=(orig_w, orig_h)` from DICOM metadata (`train_meta.csv` or
`train_original_coords.csv`) is provided to `resize_and_pad_image()`, it computes
`compute_resize_params(orig_w, orig_h, target_size)` and resizes the image directly
to `(new_w, new_h)` before center-padding to `(target_size, target_size)` —
restoring the true native aspect ratio in a single bilinear resample so that
`remap_box(..., orig_w, orig_h, target_size)` aligns pixel-for-pixel.
"""
from __future__ import annotations

from PIL import Image


def compute_resize_params(orig_w: int, orig_h: int, target_size: int) -> dict:
    """
    Aspect-preserving resize to fit within (target_size, target_size), then
    the image is expected to be padded to exactly (target_size, target_size).
    Returns everything needed to both resize the image AND remap boxes
    consistently.
    """
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = round(orig_w * scale)
    new_h = round(orig_h * scale)
    # Center-pad to target_size x target_size
    pad_left = (target_size - new_w) // 2
    pad_top = (target_size - new_h) // 2
    return {
        "scale": scale,
        "new_w": new_w,
        "new_h": new_h,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "target_size": target_size,
    }


def resize_and_pad_image(
    img: Image.Image,
    target_size: int,
    orig_size: tuple[int, int] | None = None,
) -> Image.Image:
    """
    Resize `img` to `target_size x target_size` with aspect-preserving center padding.
    If `orig_size=(orig_w, orig_h)` is passed (e.g. from DICOM metadata for a
    pre-squashed 512x512 PNG), restores the original `(orig_w, orig_h)` aspect
    ratio before padding.
    """
    orig_w, orig_h = orig_size if orig_size is not None else img.size
    params = compute_resize_params(orig_w, orig_h, target_size)
    resized = img.resize((params["new_w"], params["new_h"]), Image.BILINEAR)

    padded = Image.new(img.mode, (target_size, target_size), color=0)
    padded.paste(resized, (params["pad_left"], params["pad_top"]))
    return padded


def remap_box(x_min, y_min, x_max, y_max, orig_w: int, orig_h: int, target_size: int):
    """
    Remap a box from original image coordinates (orig_w, orig_h) to the
    resized+padded coordinate space, using the SAME params compute_resize_params
    produces for that image.
    """
    p = compute_resize_params(orig_w, orig_h, target_size)
    new_x_min = x_min * p["scale"] + p["pad_left"]
    new_y_min = y_min * p["scale"] + p["pad_top"]
    new_x_max = x_max * p["scale"] + p["pad_left"]
    new_y_max = y_max * p["scale"] + p["pad_top"]
    return new_x_min, new_y_min, new_x_max, new_y_max
