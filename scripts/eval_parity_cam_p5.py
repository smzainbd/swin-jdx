#!/usr/bin/env python3
"""
Apples-to-apples cam_p5, unassisted fixed-threshold binary IoU, and GAIN parity
classification/calibration evaluator (zero retraining).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from swinjdx.data.chexlocalize import CheXlocalizeDataset
from swinjdx.data.dataset import CXRDataset
from swinjdx.eval.localization import evaluate_instance_localization
from swinjdx.models.swin_jdx import SwinJDXLite
from swinjdx.utils.config import load_class_taxonomy, load_config

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_full import fit_temperature_on_val, write_dua_safe_csv  # noqa: E402
from train_gain_baseline import GainSwinClassifier  # noqa: E402


def _binary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    p = np.asarray(pred_mask) > 0.5
    g = np.asarray(gt_mask) > 0.5
    union = float(np.sum(p | g))
    return float(np.sum(p & g)) / union if union > 0 else 0.0


def _norm_01(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    mn = float(a.min())
    mx = float(a.max())
    if mx - mn < 1e-8:
        return np.zeros_like(a, dtype=np.float32)
    return (a - mn) / (mx - mn)


def _resolve_chex_json(root: Path) -> Path:
    default_p = root / "data/raw/chexlocalize/gt_segmentations_test.json"
    if default_p.is_file():
        return default_p
    for hit in sorted((root / "data/raw/chexlocalize").rglob("gt_segmentations_test.json")):
        if hit.is_file():
            return hit
    raise FileNotFoundError("Could not locate gt_segmentations_test.json under data/raw/chexlocalize")


def _extract_cam_p5(model: Any, x: torch.Tensor, img_size: int, is_gain: bool) -> tuple[torch.Tensor, np.ndarray]:
    if is_gain:
        z, cam_p5 = model(x)
    else:
        out = model.forward_with_branches(x)
        z = out["z_hat"]
        cam_p5 = out["cam_p5"]
    cam_up = F.interpolate(cam_p5.float(), size=(img_size, img_size), mode="bilinear", align_corners=False)[0].cpu().numpy()
    return z, cam_up


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(str(root / "configs/default.yaml"))
    tax = load_class_taxonomy(str(root / "configs/class_taxonomy.yaml"))
    class_list = list(tax["local_classes"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    chex_json = _resolve_chex_json(root)
    img_roots = [
        root / "data/raw/chexpert",
        root / "data/raw/chexpert/valid",
        root / "data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXpert",
    ]

    ds_cache: dict[tuple[str, int], Any] = {}

    def get_vindr(split: str, img_size: int) -> CXRDataset:
        key = (f"vindr_{split}", img_size)
        if key not in ds_cache:
            img_dir = root / ("data/local_images_640" if img_size == 640 else "data/local_images")
            ds_cache[key] = CXRDataset(
                str(root / f"data/processed/{split}_manifest.jsonl"),
                class_list=class_list,
                image_size=img_size,
                is_train=False,
                local_ssd_cache_dir=str(img_dir),
                normalize_imagenet=bool(cfg["data"].get("normalize_imagenet", True)),
            )
        return ds_cache[key]

    def get_chex(mode: str, img_size: int) -> CheXlocalizeDataset:
        key = (f"chex_{mode}", img_size)
        if key not in ds_cache:
            ds_cache[key] = CheXlocalizeDataset(
                gt_seg_json_path=chex_json,
                image_roots=img_roots,
                taxonomy=tax,
                image_size=img_size,
                frontal_only=True,
                box_to_box=(mode == "box2box"),
                normalize_imagenet=bool(cfg["data"].get("normalize_imagenet", True)),
            )
        return ds_cache[key]

    swin_runs = [
        ("m2_s42", None, 448, False),
        ("m2_s1337", None, 448, False),
        ("m2_s2025", None, 448, False),
        ("m3_s42", None, 448, False),
        ("m3_s1337", None, 448, False),
        ("m3_s2025", None, 448, False),
        ("m2_cnn_s42", "convnext_tiny.fb_in22k_ft_in1k", 448, False),
        ("m2_cnn_s1337", "convnext_tiny.fb_in22k_ft_in1k", 448, False),
        ("m2_cnn_s2025", "convnext_tiny.fb_in22k_ft_in1k", 448, False),
        ("m3_cnn_s42", "convnext_tiny.fb_in22k_ft_in1k", 448, False),
        ("m3_cnn_s1337", "convnext_tiny.fb_in22k_ft_in1k", 448, False),
        ("m3_cnn_s2025", "convnext_tiny.fb_in22k_ft_in1k", 448, False),
        ("m2_cnn640_s42", "convnext_tiny.fb_in22k_ft_in1k", 640, False),
        ("m3_cnn640_s42", "convnext_tiny.fb_in22k_ft_in1k", 640, False),
        ("gain_s42", None, 448, True),
        ("gain_s1337", None, 448, True),
        ("gain_s2025", None, 448, True),
    ]

    fixed_thr_runs = {
        "m3_s42", "m3_s1337", "m3_s2025",
        "m3_cnn_s42", "m3_cnn_s1337", "m3_cnn_s2025",
        "gain_s42", "gain_s1337", "gain_s2025",
    }
    thr_grid = [round(0.1 * k, 1) for k in range(1, 10)]

    per_run: dict[str, Any] = {}
    fixed_thr_res: dict[str, Any] = {}
    gain_cls_summary: dict[str, Any] = {}

    for rid, backbone, img_size, is_gain in swin_runs:
        ckpt_path = root / "checkpoints" / rid / "best.pt"
        if not ckpt_path.is_file():
            print(f"[SKIP] Missing {ckpt_path}", flush=True)
            continue

        rcfg = json.loads(json.dumps(cfg))
        rcfg["backbone"]["pretrained"] = False
        rcfg["backbone"]["img_size"] = img_size
        if backbone:
            rcfg["backbone"]["name"] = backbone

        if is_gain:
            model = GainSwinClassifier(
                backbone_name=str(rcfg["backbone"]["name"]),
                img_size=img_size,
                in_chans=int(rcfg["backbone"].get("in_chans", 1)),
                n_classes=len(class_list),
                pretrained=False,
            ).to(device).eval()
        else:
            model = SwinJDXLite(rcfg, n_classes=len(class_list)).to(device).eval()

        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        seed = int(state.get("seed", rid.split("_s")[-1]))

        # Part A1: VinDr test cam_p5
        ds_v = get_vindr("test", img_size)
        v_miou, v_ex_miou, v_hr, v_en, v_auprc = [], [], [], [], []
        cls_rows_gain: list[dict[str, Any]] = []

        t_val = None
        if is_gain:
            ds_val = get_vindr("val", img_size)
            val_logits, val_y = [], []
            with torch.inference_mode():
                for i in range(len(ds_val)):
                    item = ds_val[i]
                    z, _ = _extract_cam_p5(model, item["image"].unsqueeze(0).to(device), img_size, True)
                    val_logits.append(z.float().squeeze(0).cpu().numpy())
                    val_y.append(item["multi_hot"].numpy())
            t_val = fit_temperature_on_val(np.asarray(val_logits), np.asarray(val_y))
            print(f"[{rid}] GAIN val T_val = {t_val:.4f}", flush=True)

        with torch.inference_mode():
            for i in range(len(ds_v)):
                item = ds_v[i]
                x = item["image"].unsqueeze(0).to(device)
                z, cam_up = _extract_cam_p5(model, x, img_size, is_gain)
                if is_gain and t_val is not None:
                    z_np = z.float().squeeze(0).cpu().numpy()
                    p_raw = 1.0 / (1.0 + np.exp(-np.clip(z_np, -40.0, 40.0)))
                    p_cal = 1.0 / (1.0 + np.exp(-np.clip(z_np / t_val, -40.0, 40.0)))
                    row: dict[str, Any] = {
                        "image_id": str(item["image_id"]),
                        "run_id": rid,
                        "seed": seed,
                        "t_val": round(t_val, 5),
                    }
                    for c in range(len(class_list)):
                        row[f"prob_c{c:02d}"] = float(p_raw[c])
                        row[f"prob_cal_c{c:02d}"] = float(p_cal[c])
                    cls_rows_gain.append(row)

                has_box = item["has_box"].numpy()
                bm = item["box_mask"].numpy()
                for c in np.where(has_box > 0.5)[0]:
                    c = int(c)
                    loc = evaluate_instance_localization(cam_up[c], bm[c])
                    v_miou.append(float(loc["miou_area_matched"]))
                    v_hr.append(float(loc["pointing_hit_rate"]))
                    v_en.append(float(loc["energy_in_box"]))
                    v_auprc.append(float(loc["normalized_pixel_auprc"]))
                    if class_list[c] not in ("Cardiomegaly", "Aortic enlargement"):
                        v_ex_miou.append(float(loc["miou_area_matched"]))

        if is_gain and cls_rows_gain:
            out_csv = root / f"results/per_image_cls_scores_{rid}_test_manifest.csv"
            write_dua_safe_csv(cls_rows_gain, out_csv)
            gain_cls_summary[rid] = {"t_val": round(float(t_val), 5), "n_images": len(cls_rows_gain), "csv": out_csv.name}

        # Part A2: CheXlocalize pixel_mask and box2box cam_p5
        chex_stats: dict[str, Any] = {}
        for mode in ("pixel_mask", "box2box"):
            ds_c = get_chex(mode, img_size)
            c_miou, c_ex_miou, c_hr, c_en, c_auprc = [], [], [], [], []
            with torch.inference_mode():
                for i in range(len(ds_c)):
                    item = ds_c[i]
                    x = torch.as_tensor(item["image"]).unsqueeze(0).to(device)
                    _, cam_up = _extract_cam_p5(model, x, img_size, is_gain)
                    gm = np.asarray(item["gt_mask"])
                    hm = np.asarray(item["has_mask"])
                    for c in np.where(hm > 0.5)[0]:
                        c = int(c)
                        loc = evaluate_instance_localization(cam_up[c], gm[c])
                        c_miou.append(float(loc["miou_area_matched"]))
                        c_hr.append(float(loc["pointing_hit_rate"]))
                        c_en.append(float(loc["energy_in_box"]))
                        c_auprc.append(float(loc["normalized_pixel_auprc"]))
                        if class_list[c] != "Cardiomegaly":
                            c_ex_miou.append(float(loc["miou_area_matched"]))
            chex_stats[mode] = {
                "n_instances": len(c_miou),
                "mean_miou_area": round(float(np.mean(c_miou)), 5),
                "ex_cardio_miou_area": round(float(np.mean(c_ex_miou)), 5),
                "mean_pointing_hr": round(float(np.mean(c_hr)), 5),
                "mean_energy_in_box": round(float(np.mean(c_en)), 5),
                "mean_norm_pixel_auprc": round(float(np.mean(c_auprc)), 5),
            }

        per_run[rid] = {
            "img_size": img_size,
            "is_gain": is_gain,
            "vindr_test": {
                "n_instances": len(v_miou),
                "mean_miou_area": round(float(np.mean(v_miou)), 5),
                "ex_fixed_miou_area": round(float(np.mean(v_ex_miou)), 5),
                "mean_pointing_hr": round(float(np.mean(v_hr)), 5),
                "mean_energy_in_box": round(float(np.mean(v_en)), 5),
                "mean_norm_pixel_auprc": round(float(np.mean(v_auprc)), 5),
            },
            "chexlocalize_pixel_mask": chex_stats["pixel_mask"],
            "chexlocalize_box2box": chex_stats["box2box"],
        }

        # Part B: Unassisted fixed-threshold binary IoU (tuned on val_manifest, tested on CheXlocalize pixel_mask)
        if rid in fixed_thr_runs:
            ds_val = get_vindr("val", img_size)
            val_ious_by_thr: dict[float, list[float]] = {t: [] for t in thr_grid}
            with torch.inference_mode():
                for i in range(len(ds_val)):
                    item = ds_val[i]
                    pos = np.where(item["has_box"].numpy() > 0.5)[0]
                    if len(pos) == 0:
                        continue
                    _, cam_up = _extract_cam_p5(model, item["image"].unsqueeze(0).to(device), img_size, is_gain)
                    bm = item["box_mask"].numpy()
                    for c in pos:
                        c = int(c)
                        cn = _norm_01(cam_up[c])
                        for t in thr_grid:
                            val_ious_by_thr[t].append(_binary_iou(cn >= t, bm[c]))

            best_thr = max(thr_grid, key=lambda t: float(np.mean(val_ious_by_thr[t])))
            best_val_iou = float(np.mean(val_ious_by_thr[best_thr]))

            ds_c_px = get_chex("pixel_mask", img_size)
            chex_bin_all, chex_bin_ex_c = [], []
            with torch.inference_mode():
                for i in range(len(ds_c_px)):
                    item = ds_c_px[i]
                    x = torch.as_tensor(item["image"]).unsqueeze(0).to(device)
                    _, cam_up = _extract_cam_p5(model, x, img_size, is_gain)
                    gm = np.asarray(item["gt_mask"])
                    hm = np.asarray(item["has_mask"])
                    for c in np.where(hm > 0.5)[0]:
                        c = int(c)
                        iou = _binary_iou(_norm_01(cam_up[c]) >= best_thr, gm[c])
                        chex_bin_all.append(iou)
                        if class_list[c] != "Cardiomegaly":
                            chex_bin_ex_c.append(iou)

            fixed_thr_res[rid] = {
                "val_best_threshold": best_thr,
                "val_vindr_mean_binary_iou": round(best_val_iou, 5),
                "chex_pixel_mean_binary_iou": round(float(np.mean(chex_bin_all)), 5),
                "chex_pixel_ex_cardio_binary_iou": round(float(np.mean(chex_bin_ex_c)), 5),
            }

        print(
            f"[PARITY] {rid:15s} | VinDr cam_p5={per_run[rid]['vindr_test']['mean_miou_area']:.4f} "
            f"(exFix={per_run[rid]['vindr_test']['ex_fixed_miou_area']:.4f}) HR={per_run[rid]['vindr_test']['mean_pointing_hr']:.3f} "
            f"| CheX px={per_run[rid]['chexlocalize_pixel_mask']['mean_miou_area']:.4f} "
            f"(exC={per_run[rid]['chexlocalize_pixel_mask']['ex_cardio_miou_area']:.4f})",
            flush=True,
        )

    families = {
        "m2": ["m2_s42", "m2_s1337", "m2_s2025"],
        "m3": ["m3_s42", "m3_s1337", "m3_s2025"],
        "m2_cnn": ["m2_cnn_s42", "m2_cnn_s1337", "m2_cnn_s2025"],
        "m3_cnn": ["m3_cnn_s42", "m3_cnn_s1337", "m3_cnn_s2025"],
        "gain": ["gain_s42", "gain_s1337", "gain_s2025"],
    }
    family_agg: dict[str, Any] = {}
    for fam, rids in families.items():
        present = [r for r in rids if r in per_run]
        if not present:
            continue
        v_vals = [per_run[r]["vindr_test"]["mean_miou_area"] for r in present]
        v_ex_vals = [per_run[r]["vindr_test"]["ex_fixed_miou_area"] for r in present]
        v_hr_vals = [per_run[r]["vindr_test"]["mean_pointing_hr"] for r in present]
        c_vals = [per_run[r]["chexlocalize_pixel_mask"]["mean_miou_area"] for r in present]
        c_ex_vals = [per_run[r]["chexlocalize_pixel_mask"]["ex_cardio_miou_area"] for r in present]
        c_hr_vals = [per_run[r]["chexlocalize_pixel_mask"]["mean_pointing_hr"] for r in present]
        bx_vals = [per_run[r]["chexlocalize_box2box"]["mean_miou_area"] for r in present]
        fam_entry: dict[str, Any] = {
            "n_seeds": len(present),
            "vindr_cam_p5_miou_mean": round(float(np.mean(v_vals)), 5),
            "vindr_cam_p5_miou_sd": round(float(np.std(v_vals, ddof=1)), 5) if len(present) > 1 else 0.0,
            "vindr_cam_p5_ex_fixed_mean": round(float(np.mean(v_ex_vals)), 5),
            "vindr_cam_p5_hr_mean": round(float(np.mean(v_hr_vals)), 5),
            "chex_pixel_cam_p5_miou_mean": round(float(np.mean(c_vals)), 5),
            "chex_pixel_cam_p5_miou_sd": round(float(np.std(c_vals, ddof=1)), 5) if len(present) > 1 else 0.0,
            "chex_pixel_cam_p5_ex_cardio_mean": round(float(np.mean(c_ex_vals)), 5),
            "chex_pixel_cam_p5_hr_mean": round(float(np.mean(c_hr_vals)), 5),
            "chex_box2box_cam_p5_miou_mean": round(float(np.mean(bx_vals)), 5),
        }
        ft_present = [r for r in present if r in fixed_thr_res]
        if ft_present:
            ft_all = [fixed_thr_res[r]["chex_pixel_mean_binary_iou"] for r in ft_present]
            ft_exc = [fixed_thr_res[r]["chex_pixel_ex_cardio_binary_iou"] for r in ft_present]
            fam_entry["chex_pixel_fixed_thr_binary_iou_mean"] = round(float(np.mean(ft_all)), 5)
            fam_entry["chex_pixel_fixed_thr_binary_iou_sd"] = round(float(np.std(ft_all, ddof=1)), 5) if len(ft_present) > 1 else 0.0
            fam_entry["chex_pixel_fixed_thr_ex_cardio_mean"] = round(float(np.mean(ft_exc)), 5)
        family_agg[fam] = fam_entry

    out_summary = {
        "per_run_cam_p5": per_run,
        "fixed_threshold_binary_iou": fixed_thr_res,
        "gain_cls_exports": gain_cls_summary,
        "family_aggregates": family_agg,
    }
    parity_path = root / "results/parity_cam_p5_summary.json"
    parity_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    ctrl_path = root / "results/control_summary.json"
    ctrl = json.loads(ctrl_path.read_text(encoding="utf-8")) if ctrl_path.is_file() else {}
    ctrl["cam_p5_parity"] = family_agg
    ctrl["fixed_threshold_binary_iou"] = fixed_thr_res
    ctrl_path.write_text(json.dumps(ctrl, indent=2), encoding="utf-8")
    print(f"Wrote {parity_path} and updated {ctrl_path}", flush=True)


if __name__ == "__main__":
    main()
