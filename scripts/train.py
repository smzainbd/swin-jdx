#!/usr/bin/env python3
"""
scripts/train.py — Unified CLI Training Entrypoint for SwinJDX.

Supports single-GPU training with gradient accumulation and mixed precision
and Google Colab L4 (bs=8, grad_accum=1, bf16), enforcing `effective_batch_size == 8`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from swinjdx.data.dataset import CXRDataset
from swinjdx.losses.faithfulness import compute_clamped_pos_weight
from swinjdx.models.swin_jdx import SwinJDXLite
from swinjdx.training.trainer import run_training, validate_effective_batch_size
from swinjdx.utils.config import load_class_taxonomy, load_config


RUN_SPECS = {
    "m2": {"lambda_faith": 0.0, "held_out": None, "is_cnn": False},
    "m3": {"lambda_faith": 1.0, "held_out": None, "is_cnn": False},
    "m3b_cardio": {"lambda_faith": 1.0, "held_out": "Cardiomegaly", "is_cnn": False},
    "m3b_pleural": {"lambda_faith": 1.0, "held_out": "Pleural effusion", "is_cnn": False},
    "m2_cnn": {"lambda_faith": 0.0, "held_out": None, "is_cnn": True},
    "m3_cnn": {"lambda_faith": 1.0, "held_out": None, "is_cnn": True},
}


def compute_pos_weight_from_manifest(manifest_path: Path, n_classes: int, max_weight: float = 20.0) -> np.ndarray:
    rows = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line)["multi_hot"])
    arr = np.asarray(rows, dtype=np.float32)
    return compute_clamped_pos_weight(arr, max_weight=max_weight)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SwinJDX models via unified CLI")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/class_taxonomy.yaml"))
    parser.add_argument("--run", type=str, required=True, choices=sorted(RUN_SPECS.keys()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone", type=str, default=None, help="Override backbone name (e.g. convnext_tiny.fb_in22k_ft_in1k)")
    parser.add_argument("--img-size", type=int, default=None, help="Override input image size (e.g. 640 for ConvNeXt resolution check)")
    parser.add_argument("--run-id", type=str, default=None, help="Override output run_id (defaults to <run>_s<seed>)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--local-img-dir", type=Path, default=None, help="Local NVMe image dir (auto-resolved if omitted)")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--smoke-epochs", type=int, default=0, help="If >0, run short smoke test only")
    parser.add_argument("--smoke-images", type=int, default=0, help="Subset size for smoke test (defaults to 200 when --smoke-epochs > 0)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config(str(args.config))
    tax = load_class_taxonomy(str(args.taxonomy))
    class_list = list(tax["local_classes"])
    powered_names = set(tax.get("powered_8_classes", [
        "Aortic enlargement", "Cardiomegaly", "Pulmonary fibrosis", "Pleural thickening",
        "Pleural effusion", "Lung Opacity", "Nodule/Mass", "Other lesion",
    ]))
    powered_indices = [i for i, c in enumerate(class_list) if c in powered_names]

    validate_effective_batch_size(
        args.batch_size,
        args.grad_accum,
        expected=int(cfg.get("train", {}).get("effective_batch_size", 8)),
    )

    spec = RUN_SPECS[args.run]
    if args.backbone:
        cfg["backbone"]["name"] = args.backbone
    elif spec["is_cnn"]:
        cfg["backbone"]["name"] = cfg.get("cnn_control", {}).get(
            "backbone_name", "convnext_tiny.fb_in22k_ft_in1k"
        )
    if args.img_size is not None:
        cfg["backbone"]["img_size"] = int(args.img_size)

    held_out_idx = class_list.index(spec["held_out"]) if spec["held_out"] else None
    base_run_id = args.run_id if args.run_id else f"{args.run}_s{args.seed}"
    run_id = base_run_id + ("_smoke" if args.smoke_epochs > 0 else "")

    train_manifest = args.data_dir / "train_manifest.jsonl"
    val_manifest = args.data_dir / "val_manifest.jsonl"
    local_img_dir = str(args.local_img_dir) if args.local_img_dir else cfg["data"].get(
        "local_ssd_cache_dir_local", "data/local_images"
    )
    img_size = int(cfg["backbone"]["img_size"])
    norm_img = bool(cfg["data"].get("normalize_imagenet", True))
    max_smoke = (
        int(args.smoke_images)
        if args.smoke_images > 0
        else (int(cfg.get("train", {}).get("smoke_test_images", 200)) if args.smoke_epochs > 0 else 0)
    )

    train_ds = CXRDataset(
        str(train_manifest),
        class_list=class_list,
        image_size=img_size,
        is_train=True,
        local_ssd_cache_dir=local_img_dir,
        seed=args.seed,
        normalize_imagenet=norm_img,
        max_samples=max_smoke,
    )
    val_ds = CXRDataset(
        str(val_manifest),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=local_img_dir,
        seed=args.seed,
        normalize_imagenet=norm_img,
        max_samples=min(max_smoke, 100) if max_smoke > 0 else 0,
    )

    pos_weight = compute_pos_weight_from_manifest(
        train_manifest,
        n_classes=len(class_list),
        max_weight=float(cfg["loss"].get("pos_weight_max", 20.0)),
    )
    model = SwinJDXLite(cfg, n_classes=len(class_list))

    lambda_faith_max = (
        float(cfg.get("loss", {}).get("lambda_faith_max", spec["lambda_faith"]))
        if spec["lambda_faith"] > 0.0
        else 0.0
    )
    if args.smoke_epochs > 0:
        epochs_target = int(args.smoke_epochs)
    elif spec["is_cnn"]:
        epochs_target = int(cfg.get("cnn_control", {}).get("epochs", 25))
    elif spec["held_out"] is not None:
        epochs_target = int(cfg.get("train", {}).get("epochs_M3b_per_class", 25))
    elif lambda_faith_max == 0.0:
        epochs_target = int(cfg.get("train", {}).get("epochs_M2", 25))
    else:
        epochs_target = int(cfg.get("train", {}).get("epochs_M3", 25))

    summary = run_training(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        cfg=cfg,
        run_id=run_id,
        seed=args.seed,
        lambda_faith_max=lambda_faith_max,
        held_out_class_idx=held_out_idx,
        powered_class_indices=powered_indices,
        pos_weight=pos_weight,
        ckpt_dir=args.ckpt_dir,
        results_dir=args.results_dir,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        amp_name=args.amp,
        num_workers=args.num_workers,
        epochs_override=epochs_target,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
