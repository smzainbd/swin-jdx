#!/usr/bin/env python3
"""
GAIN (Guided Attention Inference Network) explanation-supervision baseline
implemented on Swin-Tiny (448x448, 1-ch, 25 epochs, effective_batch_size=8)
with box-area Soft-Dice extra supervision + attention-mining loss.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from swinjdx.data.chexlocalize import CheXlocalizeDataset
from swinjdx.data.dataset import CXRDataset
from swinjdx.eval.localization import evaluate_instance_localization
from swinjdx.eval.stats import fast_roc_auc
from swinjdx.losses.faithfulness import box_area_quantile_soft_dice_loss, soft_dice_tau_schedule
from swinjdx.models.swin_jdx import to_nchw
from swinjdx.training.trainer import (
    compute_powered8_macro_auroc,
    resolve_amp_dtype,
    seed_everything,
    validate_effective_batch_size,
)
from swinjdx.utils.config import load_class_taxonomy, load_config


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def sample_outside_mask(gt_mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = gt_mask.shape
    gt_bool = gt_mask > 0.5
    k = int(gt_bool.sum())
    out_coords = np.argwhere(~gt_bool)
    if k == 0 or len(out_coords) == 0:
        return np.zeros_like(gt_bool, dtype=bool)
    k_eff = min(k, len(out_coords))
    side = max(1, int(round(np.sqrt(k_eff))))
    for _ in range(40):
        y0 = int(rng.integers(0, max(1, h - side + 1)))
        x0 = int(rng.integers(0, max(1, w - side + 1)))
        if not gt_bool[y0 : y0 + side, x0 : x0 + side].any():
            m = np.zeros_like(gt_bool, dtype=bool)
            m[y0 : y0 + side, x0 : x0 + side] = True
            return m
    chosen = rng.choice(len(out_coords), size=k_eff, replace=False)
    m = np.zeros_like(gt_bool, dtype=bool)
    pts = out_coords[chosen]
    m[pts[:, 0], pts[:, 1]] = True
    return m


def resolve_chex_test_json(path: Path) -> Path:
    if path.is_file():
        return path
    for hit in sorted(Path("data/raw/chexlocalize").rglob("gt_segmentations_test.json")):
        if hit.is_file():
            return hit
    raise FileNotFoundError(f"Could not find gt_segmentations_test.json near {path}")


def write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute_pos_weight(manifest_path: Path, max_weight: float = 20.0) -> np.ndarray:
    rows = [json.loads(line)["multi_hot"] for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    arr = np.asarray(rows, dtype=np.float32)
    pos = arr.sum(axis=0)
    neg = len(arr) - pos
    return np.clip(neg / np.maximum(pos, 1.0), 1.0, max_weight).astype(np.float32)


class GainSwinClassifier(nn.Module):
    """Single-branch Swin-Tiny GAP classifier exposing spatial P5 CAM for GAIN training."""

    def __init__(self, backbone_name: str, img_size: int = 448, in_chans: int = 1, n_classes: int = 14, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            features_only=True,
            out_indices=(3,),
            img_size=img_size,
        )
        self.p5_norm = nn.LayerNorm(768)
        self.classifier_head = nn.Linear(768, n_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p5_nhwc = self.backbone(x)[0]
        p5_nchw = to_nchw(p5_nhwc, 768)
        p5_norm = self.p5_norm(p5_nchw.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        cam_p5 = (
            torch.einsum("ck,bkhw->bchw", self.classifier_head.weight, p5_norm)
            + self.classifier_head.bias[None, :, None, None]
        )
        logits = cam_p5.mean(dim=(-2, -1))
        return logits, cam_p5


def train_gain(
    cfg: dict[str, Any],
    tax: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> Path:
    class_list = list(tax["local_classes"])
    powered_names = set(tax.get("powered_8_classes", [
        "Aortic enlargement", "Cardiomegaly", "Pulmonary fibrosis", "Pleural thickening",
        "Pleural effusion", "Lung Opacity", "Nodule/Mass", "Other lesion",
    ]))
    powered_idx = [i for i, c in enumerate(class_list) if c in powered_names]

    validate_effective_batch_size(args.batch_size, args.grad_accum, expected=8)
    seed_everything(args.seed)

    img_size = int(cfg["backbone"]["img_size"])
    norm_img = bool(cfg["data"].get("normalize_imagenet", True))
    max_smoke = int(args.smoke_images) if args.smoke_epochs > 0 else 0

    train_ds = CXRDataset(
        str(args.train_manifest), class_list=class_list, image_size=img_size,
        is_train=True, local_ssd_cache_dir=str(args.local_img_dir),
        seed=args.seed, normalize_imagenet=norm_img, max_samples=max_smoke,
    )
    val_ds = CXRDataset(
        str(args.val_manifest), class_list=class_list, image_size=img_size,
        is_train=False, local_ssd_cache_dir=str(args.local_img_dir),
        seed=args.seed, normalize_imagenet=norm_img,
        max_samples=min(max_smoke, 64) if max_smoke > 0 else 0,
    )

    run_id = f"gain_s{args.seed}" + ("_smoke" if args.smoke_epochs > 0 else "")
    ckpt_dir = args.ckpt_dir / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_pt = ckpt_dir / "best.pt"
    last_pt = ckpt_dir / "last.pt"
    metrics_jsonl = args.results_dir / "runs" / run_id / "metrics.jsonl"
    metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if args.eval_only or (best_pt.is_file() and not args.smoke_epochs and not args.force and not args.resume):
        assert best_pt.is_file(), f"Missing checkpoint {best_pt}"
        return best_pt

    model = GainSwinClassifier(
        backbone_name=str(cfg["backbone"]["name"]),
        img_size=img_size,
        in_chans=int(cfg["backbone"].get("in_chans", 1)),
        n_classes=len(class_list),
        pretrained=True,
    ).to(device)

    total_epochs = int(args.smoke_epochs) if args.smoke_epochs > 0 else int(cfg["train"].get("epochs_M3", 25))
    head_params = list(model.p5_norm.parameters()) + list(model.classifier_head.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(cfg["train"]["lr_backbone"])},
            {"params": head_params, "lr": float(cfg["train"]["lr_head"])},
        ],
        weight_decay=float(cfg["train"].get("weight_decay", 0.05)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)
    pos_weight = compute_pos_weight(args.train_manifest, max_weight=float(cfg["loss"].get("pos_weight_max", 20.0)))
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(pos_weight, dtype=torch.float32, device=device))
    amp_dtype = resolve_amp_dtype(args.amp, device)

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"), persistent_workers=False, generator=gen,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"), persistent_workers=(args.num_workers > 0),
    )

    start_epoch = 0
    best_val_auroc = -1.0
    if args.resume and last_pt.is_file():
        st = torch.load(last_pt, map_location=device, weights_only=False)
        model.load_state_dict(st["model_state_dict"])
        optimizer.load_state_dict(st["optimizer_state_dict"])
        scheduler.load_state_dict(st["scheduler_state_dict"])
        start_epoch = int(st["epoch"]) + 1
        best_val_auroc = float(st.get("best_val_auroc", -1.0))

    tau_start = float(cfg["loss"].get("soft_dice_tau_start", 1.0))
    tau_end = float(cfg["loss"].get("soft_dice_tau_end", 0.25))
    min_area = float(cfg["loss"].get("soft_dice_min_area_frac", 0.005))

    for epoch in range(start_epoch, total_epochs):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        model.train()
        tau = soft_dice_tau_schedule(epoch, total_epochs, tau_start=tau_start, tau_end=tau_end)
        ramp = min(1.0, float(epoch + 1) / float(max(1, int(cfg["loss"].get("lambda_faith_ramp_epochs", 5)))))
        lam_extra = float(args.lambda_extra) * ramp
        lam_am = float(args.lambda_am) * ramp

        optimizer.zero_grad(set_to_none=True)
        n_batches = len(train_loader)
        loss_cls_sum = loss_extra_sum = loss_am_sum = 0.0

        for step_idx, batch in enumerate(train_loader):
            imgs = batch["image"].to(device, non_blocking=True)
            targets = batch["multi_hot"].to(device, non_blocking=True)
            box_mask = batch["box_mask"].to(device, non_blocking=True)
            has_box = batch["has_box"].to(device, non_blocking=True)

            rem = n_batches % args.grad_accum
            in_tail = rem > 0 and step_idx >= (n_batches - rem)
            accum_div = rem if in_tail else args.grad_accum

            with torch.amp.autocast("cuda", dtype=(amp_dtype or torch.float32), enabled=(device.type == "cuda" and amp_dtype is not None)):
                logits, cam_p5 = model(imgs)
                l_cls = bce_fn(logits, targets)

            l_extra = torch.zeros((), device=device, dtype=torch.float32)
            if lam_extra > 0.0 and has_box.sum().item() > 0:
                cam_up = F.interpolate(cam_p5.float(), size=imgs.shape[-2:], mode="bilinear", align_corners=False)
                l_extra, _ = box_area_quantile_soft_dice_loss(
                    cam_up, box_mask.float(), has_box.float(), tau=tau, min_area_frac=min_area,
                )

            # Attention-mining loss (GAIN): mask top positive class CAM in input and penalize residual logit.
            l_am = torch.zeros((), device=device, dtype=torch.float32)
            pos_rows = torch.where(targets.sum(dim=1) > 0)[0]
            if lam_am > 0.0 and len(pos_rows) > 0:
                with torch.amp.autocast("cuda", dtype=(amp_dtype or torch.float32), enabled=(device.type == "cuda" and amp_dtype is not None)):
                    pos_targets = targets[pos_rows]
                    masked_logits = logits[pos_rows].detach().float().masked_fill(pos_targets < 0.5, -1e9)
                    top_cls = masked_logits.argmax(dim=1)
                    sel_cam = cam_p5[pos_rows, top_cls].unsqueeze(1).float()
                    sel_cam_up = F.interpolate(sel_cam, size=imgs.shape[-2:], mode="bilinear", align_corners=False)
                    c_min = sel_cam_up.amin(dim=(-2, -1), keepdim=True)
                    c_max = sel_cam_up.amax(dim=(-2, -1), keepdim=True)
                    norm_cam = (sel_cam_up - c_min) / (c_max - c_min + 1e-6)
                    soft_mask = torch.sigmoid(8.0 * (norm_cam - 0.5))
                    x_masked = imgs[pos_rows] * (1.0 - soft_mask.to(imgs.dtype))
                    z_am, _ = model(x_masked)
                    sel_z_am = z_am[torch.arange(len(pos_rows), device=device), top_cls]
                    l_am = torch.sigmoid(sel_z_am.float()).mean()

            total_loss = (l_cls.float() + lam_extra * l_extra + lam_am * l_am) / float(accum_div)
            total_loss.backward()

            loss_cls_sum += float(l_cls.item())
            loss_extra_sum += float(l_extra.item())
            loss_am_sum += float(l_am.item())

            if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()

        model.eval()
        val_probs, val_y = [], []
        with torch.inference_mode():
            for vb in val_loader:
                vz, _ = model(vb["image"].to(device, non_blocking=True))
                val_probs.append(torch.sigmoid(vz).float().cpu().numpy())
                val_y.append(vb["multi_hot"].numpy())
        p_val = np.concatenate(val_probs, axis=0)
        y_val = np.concatenate(val_y, axis=0)
        p8_auc, a14_auc = compute_powered8_macro_auroc(y_val, p_val, powered_idx)

        rec = {
            "run_id": run_id,
            "epoch": epoch,
            "seed": args.seed,
            "train_cls_loss": round(loss_cls_sum / max(1, n_batches), 5),
            "train_extra_loss": round(loss_extra_sum / max(1, n_batches), 5),
            "train_am_loss": round(loss_am_sum / max(1, n_batches), 5),
            "val_powered8_macro_auroc": round(p8_auc, 5),
            "val_all14_macro_auroc": round(a14_auc, 5),
            "t_epoch_sec": round(time.time() - t0, 2),
        }
        with metrics_jsonl.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")
        print(f"[{run_id}] ep={epoch+1}/{total_epochs} val_p8={p8_auc:.4f} cls={rec['train_cls_loss']:.4f} extra={rec['train_extra_loss']:.4f} am={rec['train_am_loss']:.4f}", flush=True)

        payload = {
            "epoch": epoch,
            "seed": args.seed,
            "best_val_auroc": max(best_val_auroc, p8_auc if math.isfinite(p8_auc) else -1.0),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        atomic_torch_save(payload, last_pt)
        if math.isfinite(p8_auc) and p8_auc > best_val_auroc:
            best_val_auroc = p8_auc
            atomic_torch_save(payload, best_pt)

    if not best_pt.is_file():
        atomic_torch_save(torch.load(last_pt, map_location="cpu", weights_only=False), best_pt)
    return best_pt


def evaluate_gain(
    cfg: dict[str, Any],
    tax: dict[str, Any],
    args: argparse.Namespace,
    best_pt: Path,
    device: torch.device,
) -> dict[str, Any]:
    class_list = list(tax["local_classes"])
    powered_names = set(tax.get("powered_8_classes", [
        "Aortic enlargement", "Cardiomegaly", "Pulmonary fibrosis", "Pleural thickening",
        "Pleural effusion", "Lung Opacity", "Nodule/Mass", "Other lesion",
    ]))
    powered_idx = [i for i, c in enumerate(class_list) if c in powered_names]
    img_size = int(cfg["backbone"]["img_size"])
    norm_img = bool(cfg["data"].get("normalize_imagenet", True))
    max_ev = int(args.smoke_images) if args.smoke_epochs > 0 else 0

    model = GainSwinClassifier(
        backbone_name=str(cfg["backbone"]["name"]),
        img_size=img_size,
        in_chans=int(cfg["backbone"].get("in_chans", 1)),
        n_classes=len(class_list),
        pretrained=False,
    ).to(device).eval()
    st = torch.load(best_pt, map_location=device, weights_only=False)
    model.load_state_dict(st["model_state_dict"])

    test_ds = CXRDataset(
        str(args.test_manifest), class_list=class_list, image_size=img_size,
        is_train=False, local_ssd_cache_dir=str(args.local_img_dir),
        normalize_imagenet=norm_img, max_samples=max_ev,
    )
    y_true_list, y_prob_list, v_rows = [], [], []
    rng = np.random.default_rng(42)

    with torch.inference_mode():
        for i in range(len(test_ds)):
            item = test_ds[i]
            x = item["image"].unsqueeze(0).to(device)
            z, cam_p5 = model(x)
            y_true_list.append(item["multi_hot"].numpy())
            y_prob_list.append(torch.sigmoid(z).float().squeeze(0).cpu().numpy())

            has_box = item["has_box"].numpy()
            pos = np.where(has_box > 0.5)[0]
            if len(pos) == 0:
                continue

            box_mask = item["box_mask"].numpy()
            cam_up = F.interpolate(cam_p5.float(), size=(img_size, img_size), mode="bilinear", align_corners=False)[0].cpu().numpy()
            fill_val = float(x.mean().item())
            p0_all = torch.sigmoid(z)[0].cpu().numpy()

            for c in pos:
                c = int(c)
                gt_m = box_mask[c] > 0.5
                out_m = sample_outside_mask(box_mask[c], rng)
                x_in = x.clone()
                x_in[0, 0, torch.from_numpy(gt_m).to(device)] = fill_val
                x_out = x.clone()
                x_out[0, 0, torch.from_numpy(out_m).to(device)] = fill_val
                z_in, _ = model(x_in)
                z_out, _ = model(x_out)
                p_in = float(torch.sigmoid(z_in[0, c]).item())
                p_out = float(torch.sigmoid(z_out[0, c]).item())

                loc = evaluate_instance_localization(cam_up[c], box_mask[c])
                v_rows.append({
                    "model": f"gain_s{args.seed}",
                    "image_id": item["image_id"],
                    "class_idx": c,
                    "class_name": class_list[c],
                    "miou_area": float(loc["miou_area_matched"]),
                    "pixel_auprc": float(loc["pixel_auprc"]),
                    "pointing_hr": float(loc["pointing_hit_rate"]),
                    "energy_in_box": float(loc["energy_in_box"]),
                    "prob_specificity": float((p0_all[c] - p_in) - (p0_all[c] - p_out)),
                })

    write_csv(v_rows, args.out_dir / f"control_gain_vindr_s{args.seed}.csv")
    y_true = np.asarray(y_true_list)
    y_prob = np.asarray(y_prob_list)
    p8_auc, a14_auc = compute_powered8_macro_auroc(y_true, y_prob, powered_idx)

    # CheXlocalize external eval
    chex_json = resolve_chex_test_json(args.chex_test_json)
    image_roots = [
        args.chex_img_root,
        args.chex_img_root / "test",
        args.chex_img_root / "valid",
        Path("data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXpert"),
    ]
    c_rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for mode, box_to_box in (("pixel_mask", False), ("box2box", True)):
            ds_c = CheXlocalizeDataset(
                gt_seg_json_path=chex_json, image_roots=image_roots, taxonomy=tax,
                image_size=img_size, frontal_only=True, box_to_box=box_to_box, normalize_imagenet=norm_img,
            )
            n_lim = min(len(ds_c), max_ev) if max_ev > 0 else len(ds_c)
            for i in range(n_lim):
                item = ds_c[i]
                x = torch.as_tensor(item["image"]).unsqueeze(0).to(device)
                _, cam_p5 = model(x)
                cam_up = F.interpolate(cam_p5.float(), size=(img_size, img_size), mode="bilinear", align_corners=False)[0].cpu().numpy()
                gt_masks = np.asarray(item["gt_mask"])
                has_mask = np.asarray(item["has_mask"])
                for c in np.where(has_mask > 0.5)[0]:
                    c = int(c)
                    loc = evaluate_instance_localization(cam_up[c], gt_masks[c])
                    c_rows.append({
                        "model": f"gain_s{args.seed}",
                        "mode": mode,
                        "image_id": item["image_id"],
                        "class_idx": c,
                        "class_name": class_list[c],
                        "miou_area": float(loc["miou_area_matched"]),
                        "pixel_auprc": float(loc["pixel_auprc"]),
                        "pointing_hr": float(loc["pointing_hit_rate"]),
                        "energy_in_box": float(loc["energy_in_box"]),
                    })

    write_csv(c_rows, args.out_dir / f"control_gain_chexlocalize_s{args.seed}.csv")

    v_non = [r for r in v_rows if r["class_name"] not in ("Cardiomegaly", "Aortic enlargement")]
    c_px = [r for r in c_rows if r["mode"] == "pixel_mask"]
    c_bx = [r for r in c_rows if r["mode"] == "box2box"]
    c_px_nc = [r for r in c_px if r["class_name"] != "Cardiomegaly"]

    return {
        "seed": int(args.seed),
        "vindr_test": {
            "n_images": int(len(test_ds)),
            "n_instances": int(len(v_rows)),
            "powered8_macro_auroc": round(p8_auc, 5),
            "all14_macro_auroc": round(a14_auc, 5),
            "mean_miou_area": round(float(np.mean([r["miou_area"] for r in v_rows])), 5) if v_rows else None,
            "ex_fixed_miou_area": round(float(np.mean([r["miou_area"] for r in v_non])), 5) if v_non else None,
            "mean_pointing_hr": round(float(np.mean([r["pointing_hr"] for r in v_rows])), 5) if v_rows else None,
            "mean_prob_specificity": round(float(np.mean([r["prob_specificity"] for r in v_rows])), 5) if v_rows else None,
        },
        "chexlocalize_pixel": {
            "n_instances": int(len(c_px)),
            "mean_miou_area": round(float(np.mean([r["miou_area"] for r in c_px])), 5) if c_px else None,
            "mean_pointing_hr": round(float(np.mean([r["pointing_hr"] for r in c_px])), 5) if c_px else None,
            "ex_cardio_miou_area": round(float(np.mean([r["miou_area"] for r in c_px_nc])), 5) if c_px_nc else None,
        },
        "chexlocalize_box2box": {
            "n_instances": int(len(c_bx)),
            "mean_miou_area": round(float(np.mean([r["miou_area"] for r in c_bx])), 5) if c_bx else None,
            "mean_pointing_hr": round(float(np.mean([r["pointing_hr"] for r in c_bx])), 5) if c_bx else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Swin-Tiny GAIN explanation-supervision baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/class_taxonomy.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--lambda-extra", type=float, default=0.5)
    parser.add_argument("--lambda-am", type=float, default=0.25)
    parser.add_argument("--train-manifest", type=Path, default=Path("data/processed/train_manifest.jsonl"))
    parser.add_argument("--val-manifest", type=Path, default=Path("data/processed/val_manifest.jsonl"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/processed/test_manifest.jsonl"))
    parser.add_argument("--local-img-dir", type=Path, default=Path("data/local_images"))
    parser.add_argument("--chex-test-json", type=Path, default=Path("data/raw/chexlocalize/gt_segmentations_test.json"))
    parser.add_argument("--chex-img-root", type=Path, default=Path("data/raw/chexpert"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--smoke-epochs", type=int, default=0)
    parser.add_argument("--smoke-images", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(str(args.config))
    tax = load_class_taxonomy(str(args.taxonomy))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_pt = train_gain(cfg, tax, args, device)
    res = evaluate_gain(cfg, tax, args, best_pt, device)

    if args.smoke_epochs == 0:
        ctrl_path = args.out_dir / "control_summary.json"
        existing = json.loads(ctrl_path.read_text(encoding="utf-8")) if ctrl_path.is_file() else {}
        gain_block = existing.get("gain_baseline", {})
        per_seed = gain_block.get("per_seed", {})
        per_seed[f"s{args.seed}"] = res
        gain_block["per_seed"] = per_seed
        if len(per_seed) >= 1:
            seeds_vals = list(per_seed.values())
            gain_block["aggregate"] = {
                "n_seeds": len(seeds_vals),
                "vindr_p8_auroc_mean": round(float(np.mean([s["vindr_test"]["powered8_macro_auroc"] for s in seeds_vals])), 5),
                "vindr_miou_mean": round(float(np.mean([s["vindr_test"]["mean_miou_area"] for s in seeds_vals])), 5),
                "vindr_hr_mean": round(float(np.mean([s["vindr_test"]["mean_pointing_hr"] for s in seeds_vals])), 5),
                "vindr_occ_spec_mean": round(float(np.mean([s["vindr_test"]["mean_prob_specificity"] for s in seeds_vals])), 5),
                "chex_pixel_miou_mean": round(float(np.mean([s["chexlocalize_pixel"]["mean_miou_area"] for s in seeds_vals])), 5),
                "chex_pixel_hr_mean": round(float(np.mean([s["chexlocalize_pixel"]["mean_pointing_hr"] for s in seeds_vals])), 5),
            }
        existing["gain_baseline"] = gain_block
        ctrl_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    print(json.dumps({"gain_baseline": res}, indent=2))


if __name__ == "__main__":
    main()
