#!/usr/bin/env python3
"""
Block 2 — Audit 2 Published External CXR Models (Eval-Only)
Runs the exact anatomical-prior residual + fixed/non-fixed + tiny-lesion (<1%) + deletion
faithfulness audit on:
  - TorchXRayVision `resnet50-res512-all` (512x512)
  - TorchXRayVision `densenet121-res224-all` (224x224)
across VinDr-CXR internal test and CheXlocalize external test.
Writes results/v13_upgrade/block2_external_models_audit.json.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from swinjdx.data.chexlocalize import CheXlocalizeDataset
from swinjdx.data.dataset import CXRDataset, build_union_mask_and_area
from swinjdx.eval.aopc import evaluate_instance_deletion_aopc
from swinjdx.eval.localization import (
    compute_class_mean_prior_map,
    evaluate_against_spatial_priors,
    map_torchxrayvision_targets_to_vindr,
    miou_area_matched,
)
from swinjdx.utils.config import load_class_taxonomy, load_config

FIXED_CLASSES = {"Cardiomegaly"}


def resolve_chex_json(root: Path) -> Path:
    candidates = [
        root / "data/raw/chexlocalize/gt_segmentations_test.json",
        root / "data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXlocalize/gt_segmentations_test.json",
        root / "data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/gt_segmentations_test.json",
    ]
    for c in candidates:
        if c.is_file():
            return c
    found = sorted((root / "data").rglob("gt_segmentations_test.json"))
    if found:
        return found[0]
    raise FileNotFoundError("Could not locate gt_segmentations_test.json under data/")


def to_txv_tensor(img_01_hw: np.ndarray, target_size: int) -> torch.Tensor:
    """Convert [0, 1] grayscale image to TorchXRayVision [-1024, 1024] [1, 1, S, S]."""
    t = torch.from_numpy(img_01_hw.astype(np.float32))[None, None, :, :]
    if t.shape[-1] != target_size or t.shape[-2] != target_size:
        t = F.interpolate(t, size=(target_size, target_size), mode="bilinear", align_corners=False)
    return t * 2048.0 - 1024.0


class ForwardActivationHook:
    """Inplace-safe forward-only hook (avoids PyTorch DenseNet full_backward_hook view-mutation crash)."""

    def __init__(self, target_layer: torch.nn.Module) -> None:
        self.acts: torch.Tensor | None = None
        self._h = target_layer.register_forward_hook(self._fwd)

    def _fwd(self, _m: Any, _inp: Any, out: torch.Tensor) -> None:
        self.acts = out

    def remove(self) -> None:
        self._h.remove()


def disable_inplace_relu(module: torch.nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, torch.nn.ReLU) and m.inplace:
            m.inplace = False


def compute_txv_gradcam(
    model: torch.nn.Module,
    model_name: str,
    hook: ForwardActivationHook | None,
    x_txv: torch.Tensor,
    txv_idx: int,
    out_size: int,
) -> np.ndarray:
    model.zero_grad(set_to_none=True)
    x_in = x_txv.detach().clone().requires_grad_(True)
    if model_name.startswith("densenet"):
        # Explicit out-of-place ReLU path avoids DenseNet functional F.relu(..., inplace=True) hook crash
        acts = model.features(x_in)
        out_relu = F.relu(acts, inplace=False)
        pooled = F.adaptive_avg_pool2d(out_relu, (1, 1)).flatten(1)
        logits = model.classifier(pooled)
        score = logits[0, txv_idx]
    else:
        assert hook is not None
        out = model(x_in)
        acts = hook.acts
        assert acts is not None
        score = out[0, txv_idx]
    grads = torch.autograd.grad(score, acts, retain_graph=False, create_graph=False)[0]
    weights = grads.detach().mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts.detach()).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam.float(), size=(out_size, out_size), mode="bilinear", align_corners=False)
    arr = cam[0, 0].cpu().numpy()
    max_v = float(np.max(arr))
    if max_v > 0.0:
        arr = arr / (max_v + 1e-8)
    return arr.astype(np.float32)


def build_train_priors(train_ds: CXRDataset, class_list: list[str], target_classes: list[str]) -> dict[str, np.ndarray]:
    buckets: dict[str, list[np.ndarray]] = {c: [] for c in target_classes}
    c_to_idx = {c: i for i, c in enumerate(class_list)}
    for idx in range(len(train_ds)):
        row = train_ds.records[idx]
        if not row.get("boxes"):
            continue
        mask_chw, has_box, _ = build_union_mask_and_area(
            row.get("boxes", []),
            class_list=class_list,
            image_size=train_ds.image_size,
            box_coord_size=train_ds.box_coord_size,
        )
        for c in target_classes:
            ci = c_to_idx[c]
            if has_box[ci] > 0.5:
                buckets[c].append(mask_chw[ci])
    priors: dict[str, np.ndarray] = {}
    for c, masks in buckets.items():
        if masks:
            priors[c] = compute_class_mean_prior_map(np.stack(masks, axis=0))
    return priors


def audit_txv_model(
    model_name: str,
    input_size: int,
    vindr_test: CXRDataset,
    chex_test: CheXlocalizeDataset | None,
    priors: dict[str, np.ndarray],
    class_list: list[str],
    device: torch.device,
) -> dict[str, Any]:
    import torchxrayvision as xrv

    print(f"[BLOCK 2] Loading TorchXRayVision model: {model_name} (res={input_size})", flush=True)
    if model_name == "resnet50-res512-all":
        model = xrv.models.ResNet(weights="resnet50-res512-all").to(device).eval()
        disable_inplace_relu(model)
        hook: ForwardActivationHook | None = ForwardActivationHook(model.model.layer4)
    elif model_name == "densenet121-res224-all":
        model = xrv.models.DenseNet(weights="densenet121-res224-all").to(device).eval()
        disable_inplace_relu(model)
        hook = None
    else:
        raise ValueError(f"Unsupported model_name={model_name}")

    txv_map = map_torchxrayvision_targets_to_vindr(list(model.pathologies))
    c_to_idx = {c: i for i, c in enumerate(class_list)}

    @torch.no_grad()
    def predict_logits_np(x_batch_np: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(x_batch_np).to(device, dtype=torch.float32)
        if t.shape[-1] != input_size:
            t = F.interpolate(t, size=(input_size, input_size), mode="bilinear", align_corners=False)
        t = t * 2048.0 - 1024.0
        probs = model(t).float().cpu().numpy()
        p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return np.log(p_clip / (1.0 - p_clip))

    def _run_cohort(dataset: Any, cohort_name: str, is_chex: bool) -> dict[str, Any]:
        per_class_hmaps: dict[str, list[np.ndarray]] = {}
        per_class_gts: dict[str, list[np.ndarray]] = {}
        tiny_records: list[dict[str, float]] = []
        aopc_records: list[dict[str, Any]] = []

        for idx in range(len(dataset)):
            item = dataset[idx]
            image_id = str(item["image_id"])
            img_raw = np.asarray(item["image"][0], dtype=np.float32)
            if getattr(dataset, "normalize_imagenet", False):
                img_01 = np.clip(img_raw * 0.226 + 0.449, 0.0, 1.0)
            else:
                img_01 = np.clip(img_raw, 0.0, 1.0)
            img_size = int(img_01.shape[0])
            x_txv = to_txv_tensor(img_01, input_size).to(device)

            # Schema-safe key dispatch: CheXlocalizeDataset uses has_mask/gt_mask; CXRDataset uses has_box/box_mask
            has_key = "has_mask" if is_chex else "has_box"
            mask_key = "gt_mask" if is_chex else "box_mask"
            has_box = np.asarray(item[has_key], dtype=np.float32)
            masks = np.asarray(item[mask_key], dtype=np.float32)

            for vindr_cls, meta in txv_map.items():
                if meta["status"] != "confirmed":
                    continue
                ci = c_to_idx[vindr_cls]
                if has_box[ci] < 0.5:
                    continue
                gt_mask = (masks[ci] > 0.5).astype(np.float32)
                area_frac = float(gt_mask.mean())
                if area_frac <= 0.0:
                    continue

                txv_idx = int(meta["txv_index"])
                hmap = compute_txv_gradcam(model, model_name, hook, x_txv, txv_idx, out_size=img_size)
                per_class_hmaps.setdefault(vindr_cls, []).append(hmap)
                per_class_gts.setdefault(vindr_cls, []).append(gt_mask)

                if area_frac < 0.01:
                    m_iou = miou_area_matched(hmap, gt_mask)
                    p_iou = miou_area_matched(priors[vindr_cls], gt_mask) if vindr_cls in priors else 0.0
                    tiny_records.append({
                        "class_name": vindr_cls,
                        "model_miou": float(m_iou),
                        "prior_miou": float(p_iou),
                        "delta_vs_prior": float(m_iou - p_iou),
                    })

                if not is_chex:
                    paired_seed = zlib.crc32(f"{image_id}:{ci}".encode()) & 0xFFFFFFFF
                    aopc = evaluate_instance_deletion_aopc(
                        image_2d=img_01,
                        heatmap_2d=hmap,
                        predict_logits_fn=predict_logits_np,
                        class_idx=txv_idx,
                        temperature_val=1.0,
                        blur_sigma_px=9.0 * (float(img_size) / 448.0),
                        seed=paired_seed,
                    )
                    aopc["class_name"] = vindr_cls
                    aopc_records.append(aopc)

        per_class_out: dict[str, Any] = {}
        for cls in sorted(per_class_hmaps.keys()):
            if cls not in priors:
                continue
            res = evaluate_against_spatial_priors(
                np.stack(per_class_hmaps[cls], axis=0),
                np.stack(per_class_gts[cls], axis=0),
                priors[cls],
                seed=42,
            )
            per_class_out[cls] = {
                "n_instances": res["n_instances"],
                "model_mean_miou": res["model_mean_miou"],
                "prior_mean_miou": res["prior_mean_miou"],
                "permuted_patient_mean_miou": res["permuted_patient_mean_miou"],
                "delta_vs_class_prior": res["delta_vs_class_prior"],
                "delta_vs_permuted_patient": res["delta_vs_permuted_patient"],
            }

        def _pool(cls_names: list[str]) -> dict[str, Any]:
            valid = [c for c in cls_names if c in per_class_out]
            if not valid:
                return {"n_classes": 0}
            return {
                "n_classes": len(valid),
                "macro_model_miou": float(np.mean([per_class_out[c]["model_mean_miou"] for c in valid])),
                "macro_prior_miou": float(np.mean([per_class_out[c]["prior_mean_miou"] for c in valid])),
                "macro_delta_vs_prior": float(np.mean([per_class_out[c]["delta_vs_class_prior"] for c in valid])),
                "macro_delta_vs_permuted": float(np.mean([per_class_out[c]["delta_vs_permuted_patient"] for c in valid])),
            }

        all_cls = list(per_class_out.keys())
        non_fixed_cls = [c for c in all_cls if c not in FIXED_CLASSES]
        out_cohort: dict[str, Any] = {
            "cohort": cohort_name,
            "pooled_all_mapped": _pool(all_cls),
            "fixed_mediastinal": _pool([c for c in all_cls if c in FIXED_CLASSES]),
            "non_fixed_mapped": _pool(non_fixed_cls),
            "tiny_lesion_lt1pct": {
                "n_instances": len(tiny_records),
                "model_miou_mean": float(np.mean([r["model_miou"] for r in tiny_records])) if tiny_records else None,
                "prior_miou_mean": float(np.mean([r["prior_miou"] for r in tiny_records])) if tiny_records else None,
                "delta_vs_prior_mean": float(np.mean([r["delta_vs_prior"] for r in tiny_records])) if tiny_records else None,
            },
            "per_class": per_class_out,
        }
        if aopc_records:
            def _agg_aopc(sub: list[dict[str, Any]]) -> dict[str, Any]:
                if not sub:
                    return {"n_instances": 0}
                return {
                    "n_instances": len(sub),
                    "raopc_attr_mean": float(np.mean([r["raopc_method"] for r in sub])),
                    "raopc_rand_mean": float(np.mean([r["raopc_random"] for r in sub])),
                    "delta_raopc_mean": float(np.mean([r["delta_raopc_excess"] for r in sub])),
                }
            out_cohort["deletion_faithfulness"] = {
                "overall": _agg_aopc(aopc_records),
                "fixed_mediastinal": _agg_aopc([r for r in aopc_records if r["class_name"] in FIXED_CLASSES]),
                "non_fixed": _agg_aopc([r for r in aopc_records if r["class_name"] not in FIXED_CLASSES]),
            }
        return out_cohort

    res: dict[str, Any] = {
        "model_name": model_name,
        "input_size": input_size,
        "mapped_classes": txv_map,
        "vindr_internal": _run_cohort(vindr_test, "vindr_internal", is_chex=False),
    }
    if chex_test is not None:
        res["chexlocalize_external"] = _run_cohort(chex_test, "chexlocalize_external", is_chex=True)
    if hook is not None:
        hook.remove()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-img-dir", type=Path, default=Path("/content/local_data/images"))
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/v13_upgrade/block2_external_models_audit.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(str(REPO_ROOT / "configs/default.yaml"))
    tax = load_class_taxonomy(str(REPO_ROOT / "configs/class_taxonomy.yaml"))
    class_list = list(tax["local_classes"])
    img_size = int(cfg["backbone"]["img_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = CXRDataset(
        str(REPO_ROOT / "data/processed/train_manifest.jsonl"),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=str(args.local_img_dir),
        normalize_imagenet=bool(cfg["data"].get("normalize_imagenet", True)),
    )
    test_ds = CXRDataset(
        str(REPO_ROOT / "data/processed/test_manifest.jsonl"),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=str(args.local_img_dir),
        normalize_imagenet=bool(cfg["data"].get("normalize_imagenet", True)),
    )

    chex_ds = None
    try:
        chex_json = resolve_chex_json(REPO_ROOT)
        img_roots = [
            REPO_ROOT / "data/raw/chexpert",
            REPO_ROOT / "data/raw/chexpert/valid",
            REPO_ROOT / "data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXpert",
            Path("/content/local_data/chexpert"),
        ]
        chex_ds = CheXlocalizeDataset(
            gt_seg_json_path=chex_json,
            image_roots=img_roots,
            taxonomy=tax,
            image_size=img_size,
            frontal_only=True,
            box_to_box=False,
            normalize_imagenet=bool(cfg["data"].get("normalize_imagenet", True)),
        )
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"[WARN] CheXlocalize dataset unavailable ({e}); auditing VinDr internal only.", flush=True)

    mapped_target_classes = [
        "Atelectasis", "Cardiomegaly", "Consolidation", "Lung Opacity", "Pleural effusion", "Pneumothorax"
    ]
    print("[BLOCK 2] Building VinDr training-set static anatomical priors...", flush=True)
    priors = build_train_priors(train_ds, class_list, mapped_target_classes)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    out_data: dict[str, Any] = {"models": {}}
    if args.out_json.exists() and not args.force:
        out_data = json.loads(args.out_json.read_text(encoding="utf-8"))

    for model_name, res_px in [
        ("resnet50-res512-all", 512),
        ("densenet121-res224-all", 224),
    ]:
        if model_name in out_data["models"] and not args.force:
            print(f"[SKIP] {model_name} already completed.", flush=True)
            continue
        t0 = time.time()
        out_data["models"][model_name] = audit_txv_model(
            model_name, res_px, test_ds, chex_ds, priors, class_list, device
        )
        out_data["models"][model_name]["elapsed_sec"] = round(time.time() - t0, 1)
        args.out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")

    print(f"[BLOCK 2 DONE] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
