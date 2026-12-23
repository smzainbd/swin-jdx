#!/usr/bin/env python3
"""
Block 1 — Close Logging Gaps (Eval-Only)
Evaluates existing 3-seed Swin-T CLS-only (m2_s*), Dual-Scale (m3_s*), and GAIN (gain_s*)
checkpoints to log:
  1. Missing CLS-only CAM_c(P5) Delta-rAOPC
  2. Separate rAOPC_attr (raopc_method), rAOPC_rand (raopc_random), and Delta-rAOPC
     overall, powered-8, fixed-mediastinal (Aortic enlargement, Cardiomegaly), and
     non-fixed (6 powered classes), using exact paired CRC32 seeds matching `eval_full.py`.
Resumable per run-id; writes results/v13_upgrade/block1_raopc_closure.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_gain_baseline import GainSwinClassifier
from v13_common import FIXED_CLASSES, NON_FIXED_POWERED6, POWERED8_CLASSES

from swinjdx.data.dataset import CXRDataset
from swinjdx.eval.aopc import evaluate_instance_deletion_aopc
from swinjdx.models.swin_jdx import SwinJDXLite
from swinjdx.utils.config import load_class_taxonomy, load_config


def fit_temperature_on_val(logits_val: np.ndarray, y_true_val: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    z = np.asarray(logits_val, dtype=np.float64)
    y = np.asarray(y_true_val, dtype=np.float64)

    def nll(t: float) -> float:
        zt = np.clip(z / max(t, 1e-3), -50.0, 50.0)
        loss = np.maximum(zt, 0) - zt * y + np.log1p(np.exp(-np.abs(zt)))
        return float(np.mean(loss))

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return float(res.x) if res.success else 1.0


@torch.no_grad()
def predict_dataset_logits(
    model: torch.nn.Module,
    dataset: CXRDataset,
    device: torch.device,
    is_gain: bool,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=2)
    all_logits, all_targets = [], []
    model.eval()
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        if is_gain:
            z, _ = model(x)
        else:
            z = model.forward_with_branches(x)["z_hat"]
        all_logits.append(z.float().cpu().numpy())
        all_targets.append(batch["multi_hot"].numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_targets, axis=0)


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n_instances": 0}
        return {
            "n_instances": len(subset),
            "raopc_attr_mean": float(np.mean([r["raopc_method"] for r in subset])),
            "raopc_rand_mean": float(np.mean([r["raopc_random"] for r in subset])),
            "delta_raopc_mean": float(np.mean([r["delta_raopc_excess"] for r in subset])),
            "delta_aopc_cal_mean": float(np.mean([r["delta_aopc_cal_excess"] for r in subset])),
            "delta_aopc_logit_mean": float(np.mean([r["delta_aopc_logit_excess"] for r in subset])),
        }

    by_class: dict[str, Any] = {}
    for cls in sorted({r["class_name"] for r in records}):
        by_class[cls] = _agg([r for r in records if r["class_name"] == cls])

    return {
        "overall_all14": _agg(records),
        "powered8": _agg([r for r in records if r["class_name"] in POWERED8_CLASSES]),
        "fixed_mediastinal": _agg([r for r in records if r["class_name"] in FIXED_CLASSES]),
        "non_fixed_powered6": _agg([r for r in records if r["class_name"] in NON_FIXED_POWERED6]),
        "per_class": by_class,
    }


def evaluate_run_cam_raopc(
    run_id: str,
    is_gain: bool,
    cfg: dict[str, Any],
    class_list: list[str],
    val_ds: CXRDataset,
    test_ds: CXRDataset,
    ckpt_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    img_size = int(cfg["backbone"]["img_size"])
    rcfg = json.loads(json.dumps(cfg))
    rcfg["backbone"]["pretrained"] = False

    if is_gain:
        model = GainSwinClassifier(
            backbone_name=str(rcfg["backbone"]["name"]),
            img_size=img_size,
            in_chans=int(rcfg["backbone"].get("in_chans", 1)),
            n_classes=len(class_list),
            pretrained=False,
        )
    else:
        model = SwinJDXLite(rcfg, n_classes=len(class_list))

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = state.get("model_state_dict", state)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    val_logits, val_y = predict_dataset_logits(model, val_ds, device, is_gain=is_gain)
    temp_val = fit_temperature_on_val(val_logits, val_y)

    @torch.no_grad()
    def predict_logits_np(x_batch_np: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy(x_batch_np).to(device, dtype=torch.float32)
        if is_gain:
            z, _ = model(xt)
        else:
            z = model.forward_with_branches(xt)["z_hat"]
        return z.float().cpu().numpy()

    records: list[dict[str, Any]] = []
    t0 = time.time()
    blur_sigma = 9.0 * (float(img_size) / 448.0)

    for idx in range(len(test_ds)):
        item = test_ds[idx]
        image_id = str(item["image_id"])
        has_box = item["has_box"].numpy()
        pos_classes = np.where(has_box > 0.5)[0]
        if len(pos_classes) == 0:
            continue

        x = item["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            if is_gain:
                _, cam_p5 = model(x)
            else:
                cam_p5 = model.forward_with_branches(x)["cam_p5"]
            cam_up = F.interpolate(
                cam_p5.float(),
                size=(img_size, img_size),
                mode="bilinear",
                align_corners=False,
            )[0].cpu().numpy()

        img_2d = item["image"][0].numpy()
        for c_idx in pos_classes:
            c_int = int(c_idx)
            paired_seed = zlib.crc32(f"{image_id}:{c_int}".encode()) & 0xFFFFFFFF
            res = evaluate_instance_deletion_aopc(
                image_2d=img_2d,
                heatmap_2d=cam_up[c_int],
                predict_logits_fn=predict_logits_np,
                class_idx=c_int,
                temperature_val=temp_val,
                blur_sigma_px=blur_sigma,
                seed=paired_seed,
            )
            res["class_name"] = class_list[c_int]
            records.append(res)

    return {
        "run_id": run_id,
        "is_gain": is_gain,
        "temperature_val": temp_val,
        "elapsed_sec": round(time.time() - t0, 1),
        "summary": summarize_records(records),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-img-dir", type=Path, default=Path("/content/local_data/images"))
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/v13_upgrade/block1_raopc_closure.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(str(REPO_ROOT / "configs/default.yaml"))
    tax = load_class_taxonomy(str(REPO_ROOT / "configs/class_taxonomy.yaml"))
    class_list = list(tax["local_classes"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_ds = CXRDataset(
        str(REPO_ROOT / "data/processed/val_manifest.jsonl"),
        class_list=class_list,
        image_size=int(cfg["backbone"]["img_size"]),
        is_train=False,
        local_ssd_cache_dir=str(args.local_img_dir),
        normalize_imagenet=bool(cfg["data"].get("normalize_imagenet", True)),
    )
    test_ds = CXRDataset(
        str(REPO_ROOT / "data/processed/test_manifest.jsonl"),
        class_list=class_list,
        image_size=int(cfg["backbone"]["img_size"]),
        is_train=False,
        local_ssd_cache_dir=str(args.local_img_dir),
        normalize_imagenet=bool(cfg["data"].get("normalize_imagenet", True)),
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    out_data: dict[str, Any] = {"runs": {}}
    if args.out_json.exists() and not args.force:
        out_data = json.loads(args.out_json.read_text(encoding="utf-8"))

    target_runs = [
        ("m2_s42", False), ("m2_s1337", False), ("m2_s2025", False),
        ("m3_s42", False), ("m3_s1337", False), ("m3_s2025", False),
        ("gain_s42", True), ("gain_s1337", True), ("gain_s2025", True),
    ]

    for run_id, is_gain in target_runs:
        if run_id in out_data["runs"] and not args.force:
            print(f"[SKIP] {run_id} already completed in {args.out_json.name}", flush=True)
            continue
        ckpt_path = REPO_ROOT / "checkpoints" / run_id / "best.pt"
        if not ckpt_path.is_file():
            print(f"[WARN] Missing checkpoint {ckpt_path}; skipping {run_id}", flush=True)
            continue
        print(f"[BLOCK 1] Evaluating CAM_c(P5) rAOPC decomposition for {run_id}...", flush=True)
        out_data["runs"][run_id] = evaluate_run_cam_raopc(
            run_id, is_gain, cfg, class_list, val_ds, test_ds, ckpt_path, device
        )
        args.out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")

    families = {
        "m2_cls_only": ["m2_s42", "m2_s1337", "m2_s2025"],
        "m3_dual_scale": ["m3_s42", "m3_s1337", "m3_s2025"],
        "gain_soft_dice": ["gain_s42", "gain_s1337", "gain_s2025"],
    }
    family_summary: dict[str, Any] = {}
    for fam, rids in families.items():
        present = [out_data["runs"][r]["summary"] for r in rids if r in out_data["runs"]]
        if not present:
            continue
        family_summary[fam] = {}
        for split_key in ["powered8", "fixed_mediastinal", "non_fixed_powered6"]:
            family_summary[fam][split_key] = {
                metric: {
                    "mean": float(np.mean([p[split_key][metric] for p in present])),
                    "sd": float(np.std([p[split_key][metric] for p in present], ddof=1)) if len(present) > 1 else 0.0,
                }
                for metric in ["raopc_attr_mean", "raopc_rand_mean", "delta_raopc_mean"]
                if metric in present[0][split_key]
            }
    out_data["family_3seed_summary"] = family_summary
    args.out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"[BLOCK 1 DONE] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
