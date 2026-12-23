#!/usr/bin/env python3
"""
Block 3 — Box-Shuffled Supervision Negative Control (Seeds 42, 1337, 2025)
Trains Dual-Scale Swin-Tiny (`m3_shuffled_s{seed}`) with identical architecture, BCE loss,
and dual-scale Soft-Dice loss, EXCEPT every positive training image receives a deterministic
class-preserving deranged (shuffled) ground-truth box mask from another positive patient
of the same class.
Then runs `scripts/eval_full.py --run-aopc` and `scripts/eval_m7_chexlocalize.py`, reads
their exact DUA-safe CSV outputs via `v13_common`, and writes
`results/v13_upgrade/block3_shuffled_box_control.json`.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "src", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v13_common import summarize_eval_full_csvs, summarize_m7_chex_csv

from swinjdx.data.dataset import CXRDataset
from swinjdx.losses.faithfulness import compute_clamped_pos_weight
from swinjdx.models.swin_jdx import SwinJDXLite
from swinjdx.training.trainer import run_training
from swinjdx.utils.config import load_class_taxonomy, load_config


def apply_class_preserving_box_derangement(
    records: list[dict[str, Any]],
    class_list: list[str],
    shuffle_seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Pure helper: for every class c with >=2 positive training images, creates a deterministic
    strict derangement pi_c(i) != i and swaps image i's class-c boxes with image pi_c(i)'s.
    """
    rng = np.random.default_rng(int(shuffle_seed) + 99991)
    by_class_indices: dict[str, list[int]] = {c: [] for c in class_list}
    orig_boxes_by_rec_cls: dict[tuple[int, str], list[dict[str, Any]]] = {}

    for idx, rec in enumerate(records):
        per_cls: dict[str, list[dict[str, Any]]] = {}
        for b in rec.get("boxes", []):
            cname = str(b.get("class_name", ""))
            if cname in by_class_indices:
                per_cls.setdefault(cname, []).append(copy.deepcopy(b))
        for cname, blist in per_cls.items():
            by_class_indices[cname].append(idx)
            orig_boxes_by_rec_cls[(idx, cname)] = blist

    new_boxes_per_rec: list[list[dict[str, Any]]] = [[] for _ in records]
    for cname, idxs in by_class_indices.items():
        n = len(idxs)
        if n == 0:
            continue
        if n == 1:
            new_boxes_per_rec[idxs[0]].extend(orig_boxes_by_rec_cls[(idxs[0], cname)])
            continue
        perm = rng.permutation(n)
        for k in range(n):
            if perm[k] == k:
                swap_with = (k + 1) % n
                perm[k], perm[swap_with] = perm[swap_with], perm[k]
        for dst_pos, src_pos in enumerate(perm):
            dst_idx = idxs[dst_pos]
            src_idx = idxs[int(src_pos)]
            new_boxes_per_rec[dst_idx].extend(orig_boxes_by_rec_cls[(src_idx, cname)])

    return [dict(r, boxes=new_boxes_per_rec[i]) for i, r in enumerate(records)]


class ShuffledBoxCXRDataset(CXRDataset):
    def __init__(self, *args: Any, shuffle_seed: int = 42, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.shuffle_seed = int(shuffle_seed)
        self.records = apply_class_preserving_box_derangement(
            self.records, self.class_list, shuffle_seed=self.shuffle_seed
        )


def run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2025])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--local-img-dir", type=Path, default=Path("/content/local_data/images"))
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/v13_upgrade/block3_shuffled_box_control.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(str(REPO_ROOT / "configs/default.yaml"))
    tax = load_class_taxonomy(str(REPO_ROOT / "configs/class_taxonomy.yaml"))
    class_list = list(tax["local_classes"])
    powered_indices = [
        i for i, c in enumerate(class_list)
        if tax.get("vindr_train15k_consensus_box_images", {}).get(c, {}).get("powered_10pct_split", False)
    ]

    train_manifest = REPO_ROOT / "data/processed/train_manifest.jsonl"
    val_manifest = REPO_ROOT / "data/processed/val_manifest.jsonl"
    test_manifest = REPO_ROOT / "data/processed/test_manifest.jsonl"
    ckpt_dir = REPO_ROOT / "checkpoints"
    results_dir = REPO_ROOT / "results"

    rows = [json.loads(line) for line in train_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    y_mat = np.asarray([r["multi_hot"] for r in rows], dtype=np.float32)
    pos_weight = compute_clamped_pos_weight(
        y_mat, max_weight=float(cfg["loss"].get("pos_weight_max", 20.0))
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"runs": {}}
    if args.out_json.exists() and not args.force:
        summary = json.loads(args.out_json.read_text(encoding="utf-8"))

    for seed in args.seeds:
        run_id = f"m3_shuffled_s{seed}"
        best_ckpt = ckpt_dir / run_id / "best.pt"
        loc_csv = results_dir / f"per_image_loc_scores_{run_id}_test_manifest.csv"
        m7_csv = results_dir / f"per_image_m7_scores_{run_id}_pixel_mask.csv"

        if not (best_ckpt.is_file() and loc_csv.is_file()) or args.force:
            print(f"\n[BLOCK 3] Training Box-Shuffled Negative Control: {run_id}", flush=True)
            train_ds = ShuffledBoxCXRDataset(
                str(train_manifest),
                class_list=class_list,
                image_size=int(cfg["backbone"]["img_size"]),
                is_train=True,
                local_ssd_cache_dir=str(args.local_img_dir),
                seed=seed,
                shuffle_seed=seed,
                normalize_imagenet=bool(cfg["data"].get("normalize_imagenet", True)),
            )
            val_ds = CXRDataset(
                str(val_manifest),
                class_list=class_list,
                image_size=int(cfg["backbone"]["img_size"]),
                is_train=False,
                local_ssd_cache_dir=str(args.local_img_dir),
                seed=seed,
                normalize_imagenet=bool(cfg["data"].get("normalize_imagenet", True)),
            )
            model = SwinJDXLite(cfg, n_classes=len(class_list))
            run_training(
                model=model,
                train_dataset=train_ds,
                val_dataset=val_ds,
                cfg=cfg,
                run_id=run_id,
                seed=seed,
                lambda_faith_max=float(cfg["loss"].get("lambda_faith_max", 1.0)),
                held_out_class_idx=None,
                powered_class_indices=powered_indices,
                pos_weight=pos_weight,
                ckpt_dir=ckpt_dir,
                results_dir=results_dir,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                amp_name=args.amp,
                num_workers=args.num_workers,
                resume=True,
            )

        if not loc_csv.is_file() or args.force:
            run_cmd([
                sys.executable, str(REPO_ROOT / "scripts/eval_full.py"),
                "--run-id", run_id,
                "--ckpt", str(best_ckpt),
                "--local-img-dir", str(args.local_img_dir),
                "--run-aopc",
                "--out-dir", str(results_dir),
            ])

        if not m7_csv.is_file() or args.force:
            try:
                run_cmd([
                    sys.executable, str(REPO_ROOT / "scripts/eval_m7_chexlocalize.py"),
                    "--run-id", run_id,
                    "--ckpt", str(best_ckpt),
                    "--local-img-dir", str(args.local_img_dir),
                    "--out-dir", str(results_dir),
                ])
            except subprocess.CalledProcessError as e:
                print(f"[WARN] CheXlocalize eval skipped for {run_id}: {e}", flush=True)

        summary["runs"][run_id] = {
            "run_id": run_id,
            "seed": seed,
            "vindr_eval": summarize_eval_full_csvs(run_id, results_dir, test_manifest, class_list),
            "chex_eval": summarize_m7_chex_csv(run_id, results_dir, mode_tag="pixel_mask"),
        }
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[BLOCK 3 DONE] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
