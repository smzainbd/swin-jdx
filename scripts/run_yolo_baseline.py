#!/usr/bin/env python3
"""
Plain box-supervised YOLOv8s detector baseline trained on VinDr-CXR (14 classes)
and evaluated on both VinDr-CXR test and zero-shot external CheXlocalize test.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from swinjdx.data.chexlocalize import CheXlocalizeDataset
from swinjdx.data.dataset import CXRDataset
from swinjdx.eval.localization import evaluate_instance_localization
from swinjdx.eval.stats import fast_roc_auc
from swinjdx.utils.config import load_class_taxonomy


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


def export_yolo_split(
    manifest_path: Path,
    local_img_dir: Path,
    img_out_dir: Path,
    lbl_out_dir: Path,
    class_list: list[str],
    img_size: int = 448,
    max_samples: int = 0,
) -> int:
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)
    c_map = {name: i for i, name in enumerate(class_list)}
    count = 0

    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            iid = str(rec["image_id"])
            src_img = (local_img_dir / f"{iid}.png").resolve()
            if not src_img.is_file():
                continue

            dst_img = img_out_dir / f"{iid}.png"
            if not dst_img.exists():
                os.symlink(src_img, dst_img)

            lbl_lines: list[str] = []
            for b in rec.get("boxes") or []:
                cname = b.get("class_name")
                if cname not in c_map:
                    continue
                cid = c_map[cname]
                x0 = float(np.clip(float(b["x_min"]), 0.0, float(img_size)))
                y0 = float(np.clip(float(b["y_min"]), 0.0, float(img_size)))
                x1 = float(np.clip(float(b["x_max"]), 0.0, float(img_size)))
                y1 = float(np.clip(float(b["y_max"]), 0.0, float(img_size)))
                bw = x1 - x0
                bh = y1 - y0
                if bw <= 0.5 or bh <= 0.5:
                    continue
                xc = ((x0 + x1) * 0.5) / float(img_size)
                yc = ((y0 + y1) * 0.5) / float(img_size)
                wn = bw / float(img_size)
                hn = bh / float(img_size)
                lbl_lines.append(f"{cid} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

            (lbl_out_dir / f"{iid}.txt").write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")
            count += 1
            if max_samples > 0 and count >= max_samples:
                break
    return count


def prepare_yolo_dataset(
    yolo_dir: Path,
    train_manifest: Path,
    val_manifest: Path,
    local_img_dir: Path,
    class_list: list[str],
    img_size: int = 448,
    max_train: int = 0,
    max_val: int = 0,
) -> Path:
    n_tr = export_yolo_split(
        train_manifest, local_img_dir, yolo_dir / "images" / "train", yolo_dir / "labels" / "train",
        class_list, img_size=img_size, max_samples=max_train,
    )
    n_va = export_yolo_split(
        val_manifest, local_img_dir, yolo_dir / "images" / "val", yolo_dir / "labels" / "val",
        class_list, img_size=img_size, max_samples=max_val,
    )
    yaml_path = yolo_dir / "dataset.yaml"
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(class_list))
    yaml_text = f"path: {yolo_dir.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names_block}\n"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"Prepared YOLO dataset at {yolo_dir} (train={n_tr}, val={n_va})", flush=True)
    return yaml_path


def rasterize_predictions(result: Any, n_classes: int, img_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (heatmaps [C, H, W], max_conf_per_class [C])."""
    hmaps = np.zeros((n_classes, img_size, img_size), dtype=np.float32)
    confs = np.zeros((n_classes,), dtype=np.float32)
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return hmaps, confs

    xyxy = boxes.xyxy.detach().cpu().numpy()
    cls_ids = boxes.cls.detach().cpu().numpy().astype(int)
    scores = boxes.conf.detach().cpu().numpy().astype(np.float32)
    for (x0, y0, x1, y1), cid, sc in zip(xyxy, cls_ids, scores):
        if not (0 <= cid < n_classes):
            continue
        confs[cid] = max(confs[cid], float(sc))
        ix0 = int(np.clip(np.floor(x0), 0, img_size))
        iy0 = int(np.clip(np.floor(y0), 0, img_size))
        ix1 = int(np.clip(np.ceil(x1), 0, img_size))
        iy1 = int(np.clip(np.ceil(y1), 0, img_size))
        if ix1 > ix0 and iy1 > iy0:
            # Center-peaked decay breaks row-major np.argmax ties so pointing_hit_rate
            # evaluates the predicted box center rather than its top-left corner.
            yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
            cy, cx = 0.5 * (y0 + y1), 0.5 * (x0 + x1)
            dist2 = ((yy - cy) / max(y1 - y0, 1.0)) ** 2 + ((xx - cx) / max(x1 - x0, 1.0)) ** 2
            vals = (float(sc) * (1.0 - 1e-3 * dist2)).astype(np.float32)
            hmaps[cid, iy0:iy1, ix0:ix1] = np.maximum(hmaps[cid, iy0:iy1, ix0:ix1], vals)
    return hmaps, confs


def score_map_safe(hmap: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    if float(np.max(hmap)) <= 0.0:
        y = (np.asarray(gt_mask) > 0.5)
        prevalence = float(y.mean()) if y.size > 0 else 0.0
        return {
            "miou_area": 0.0,
            "pixel_auprc": prevalence,
            "norm_pixel_auprc": 0.0,
            "pointing_hr": 0.0,
            "energy_in_box": 0.0,
            "det_present": 0,
            "det_hit_gt": 0,
        }
    m = evaluate_instance_localization(hmap, gt_mask)
    return {
        "miou_area": float(m["miou_area_matched"]),
        "pixel_auprc": float(m["pixel_auprc"]),
        "norm_pixel_auprc": float(m["normalized_pixel_auprc"]),
        "pointing_hr": float(m["pointing_hit_rate"]),
        "energy_in_box": float(m["energy_in_box"]),
        "det_present": 1,
        "det_hit_gt": int(float(m["miou_area_matched"]) > 0.0),
    }


def evaluate_yolo(
    model: Any,
    test_manifest: Path,
    local_img_dir: Path,
    chex_test_json: Path,
    chex_img_root: Path,
    taxonomy: dict[str, Any],
    img_size: int,
    out_dir: Path,
    max_eval: int = 0,
) -> dict[str, Any]:
    class_list = list(taxonomy["local_classes"])
    powered_names = set(taxonomy.get("powered_8_classes", [
        "Aortic enlargement", "Cardiomegaly", "Pulmonary fibrosis", "Pleural thickening",
        "Pleural effusion", "Lung Opacity", "Nodule/Mass", "Other lesion",
    ]))
    powered_idx = [i for i, c in enumerate(class_list) if c in powered_names]

    # 1. VinDr test
    ds_vindr = CXRDataset(
        str(test_manifest),
        class_list=class_list,
        image_size=img_size,
        is_train=False,
        local_ssd_cache_dir=str(local_img_dir),
        normalize_imagenet=False,
        max_samples=max_eval,
    )
    y_true_list = []
    y_score_list = []
    vindr_rows: list[dict[str, Any]] = []

    for i in range(len(ds_vindr)):
        item = ds_vindr[i]
        arr = item["image"].squeeze(0).numpy()
        rgb = np.repeat((np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8))[:, :, None], 3, axis=2)
        res = model.predict(source=rgb, imgsz=img_size, conf=0.001, iou=0.7, max_det=300, verbose=False)[0]
        hmaps, confs = rasterize_predictions(res, len(class_list), img_size)

        y_true_list.append(item["multi_hot"].numpy())
        y_score_list.append(confs)

        has_box = item["has_box"].numpy()
        box_mask = item["box_mask"].numpy()
        for c in np.where(has_box > 0.5)[0]:
            c = int(c)
            m = score_map_safe(hmaps[c], box_mask[c])
            vindr_rows.append({
                "model": "yolov8s_s42",
                "image_id": item["image_id"],
                "class_idx": c,
                "class_name": class_list[c],
                "max_conf": float(confs[c]),
                **m,
            })

    write_csv(vindr_rows, out_dir / "control_yolo_vindr.csv")

    y_true = np.asarray(y_true_list)
    y_score = np.asarray(y_score_list)
    aucs = {c: fast_roc_auc(y_true[:, c], y_score[:, c]) for c in range(len(class_list)) if 0 < y_true[:, c].sum() < len(y_true)}
    pow8_auc = float(np.mean([aucs[c] for c in powered_idx if c in aucs]))
    all14_auc = float(np.mean(list(aucs.values())))

    # 2. CheXlocalize zero-shot test
    image_roots = [
        chex_img_root,
        chex_img_root / "test",
        chex_img_root / "valid",
        Path("data/raw/chexlocalize/chexlocalize_dataset/chexlocalize/CheXpert"),
    ]
    chex_rows: list[dict[str, Any]] = []
    for mode, box_to_box in (("pixel_mask", False), ("box2box", True)):
        ds_c = CheXlocalizeDataset(
            gt_seg_json_path=chex_test_json,
            image_roots=image_roots,
            taxonomy=taxonomy,
            image_size=img_size,
            frontal_only=True,
            box_to_box=box_to_box,
            normalize_imagenet=False,
        )
        n_lim = min(len(ds_c), max_eval) if max_eval > 0 else len(ds_c)
        for i in range(n_lim):
            item = ds_c[i]
            arr = np.asarray(item["image"])[0]
            rgb = np.repeat((np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8))[:, :, None], 3, axis=2)
            res = model.predict(source=rgb, imgsz=img_size, conf=0.001, iou=0.7, max_det=300, verbose=False)[0]
            hmaps, confs = rasterize_predictions(res, len(class_list), img_size)

            gt_masks = np.asarray(item["gt_mask"])
            has_mask = np.asarray(item["has_mask"])
            for c in np.where(has_mask > 0.5)[0]:
                c = int(c)
                m = score_map_safe(hmaps[c], gt_masks[c])
                chex_rows.append({
                    "model": "yolov8s_s42",
                    "mode": mode,
                    "image_id": item["image_id"],
                    "class_idx": c,
                    "class_name": class_list[c],
                    "max_conf": float(confs[c]),
                    **m,
                })

    write_csv(chex_rows, out_dir / "control_yolo_chexlocalize.csv")

    summary: dict[str, Any] = {
        "vindr_test": {
            "n_images": int(len(ds_vindr)),
            "n_instances": int(len(vindr_rows)),
            "powered8_macro_auroc": round(pow8_auc, 5),
            "all14_macro_auroc": round(all14_auc, 5),
            "mean_miou_area": round(float(np.mean([r["miou_area"] for r in vindr_rows])), 5),
            "mean_pixel_auprc": round(float(np.mean([r["pixel_auprc"] for r in vindr_rows])), 5),
            "mean_pointing_hr": round(float(np.mean([r["pointing_hr"] for r in vindr_rows])), 5),
            "mean_energy_in_box": round(float(np.mean([r["energy_in_box"] for r in vindr_rows])), 5),
            "det_recall_any_box": round(float(np.mean([r["det_present"] for r in vindr_rows])), 4),
            "det_recall_gt_overlap": round(float(np.mean([r["det_hit_gt"] for r in vindr_rows])), 4),
        }
    }
    for mode in ("pixel_mask", "box2box"):
        sub = [r for r in chex_rows if r["mode"] == mode]
        sub_nc = [r for r in sub if r["class_name"] != "Cardiomegaly"]
        summary[f"chexlocalize_{mode}"] = {
            "n_instances": int(len(sub)),
            "mean_miou_area": round(float(np.mean([r["miou_area"] for r in sub])), 5),
            "mean_pixel_auprc": round(float(np.mean([r["pixel_auprc"] for r in sub])), 5),
            "mean_pointing_hr": round(float(np.mean([r["pointing_hr"] for r in sub])), 5),
            "mean_energy_in_box": round(float(np.mean([r["energy_in_box"] for r in sub])), 5),
            "ex_cardio_miou_area": round(float(np.mean([r["miou_area"] for r in sub_nc])), 5) if sub_nc else None,
            "ex_cardio_pointing_hr": round(float(np.mean([r["pointing_hr"] for r in sub_nc])), 5) if sub_nc else None,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate YOLOv8s box-supervised baseline on VinDr & CheXlocalize.")
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/class_taxonomy.yaml"))
    parser.add_argument("--train-manifest", type=Path, default=Path("data/processed/train_manifest.jsonl"))
    parser.add_argument("--val-manifest", type=Path, default=Path("data/processed/val_manifest.jsonl"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/processed/test_manifest.jsonl"))
    parser.add_argument("--local-img-dir", type=Path, default=Path("data/local_images"))
    parser.add_argument("--chex-test-json", type=Path, default=Path("data/raw/chexlocalize/gt_segmentations_test.json"))
    parser.add_argument("--chex-img-root", type=Path, default=Path("data/raw/chexpert"))
    parser.add_argument("--yolo-dir", type=Path, default=Path("data/yolo_vindr"))
    parser.add_argument("--project-dir", type=Path, default=Path("checkpoints/yolo_vindr"))
    parser.add_argument("--run-name", type=str, default="yolov8s_s42")
    parser.add_argument("--weights", type=str, default="yolov8s.pt")
    parser.add_argument("--img-size", type=int, default=448)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate existing weights")
    parser.add_argument("--smoke", action="store_true", help="Fast 1-epoch 24-image smoke test")
    args = parser.parse_args()

    from ultralytics import YOLO

    tax = load_class_taxonomy(str(args.taxonomy))
    class_list = list(tax["local_classes"])
    chex_json = resolve_chex_test_json(args.chex_test_json)

    max_tr = 24 if args.smoke else 0
    max_va = 12 if args.smoke else 0
    max_ev = 12 if args.smoke else 0
    epochs = 1 if args.smoke else int(args.epochs)
    yolo_dir = Path(f"{args.yolo_dir}_smoke") if args.smoke else args.yolo_dir
    run_name = f"{args.run_name}_smoke" if args.smoke else args.run_name

    best_pt = args.project_dir / run_name / "weights" / "best.pt"
    if not args.eval_only and (not best_pt.is_file() or args.force or args.smoke):
        yaml_path = prepare_yolo_dataset(
            yolo_dir=yolo_dir,
            train_manifest=args.train_manifest,
            val_manifest=args.val_manifest,
            local_img_dir=args.local_img_dir,
            class_list=class_list,
            img_size=int(args.img_size),
            max_train=max_tr,
            max_val=max_va,
        )
        det = YOLO(args.weights)
        # Keep fliplr=0.0 and flipud=0.0 to preserve CXR left/right cardiac anatomy.
        det.train(
            data=str(yaml_path),
            epochs=epochs,
            imgsz=int(args.img_size),
            batch=int(args.batch),
            seed=int(args.seed),
            workers=int(args.workers),
            fliplr=0.0,
            flipud=0.0,
            mosaic=0.0,
            amp=True,
            project=str(args.project_dir.resolve()),
            name=run_name,
            exist_ok=True,
        )

    assert best_pt.is_file(), f"Missing trained YOLO weights at {best_pt}"
    eval_model = YOLO(str(best_pt))
    summary = evaluate_yolo(
        model=eval_model,
        test_manifest=args.test_manifest,
        local_img_dir=args.local_img_dir,
        chex_test_json=chex_json,
        chex_img_root=args.chex_img_root,
        taxonomy=tax,
        img_size=int(args.img_size),
        out_dir=args.out_dir,
        max_eval=max_ev,
    )

    if not args.smoke:
        ctrl_path = args.out_dir / "control_summary.json"
        existing = json.loads(ctrl_path.read_text(encoding="utf-8")) if ctrl_path.is_file() else {}
        existing["yolo_baseline"] = summary
        ctrl_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(json.dumps({"yolo_baseline": summary}, indent=2))


if __name__ == "__main__":
    main()
