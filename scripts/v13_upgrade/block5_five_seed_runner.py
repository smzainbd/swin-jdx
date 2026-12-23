#!/usr/bin/env python3
"""
Block 5 — Expand 3 -> 5 Seeds (+2 Seeds: 7, 99; 6 Runs Total)
Trains `m2_s7`, `m2_s99`, `m3_s7`, `m3_s99` (via existing `scripts/train.py --resume`)
and `gain_s7`, `gain_s99` (via existing `scripts/train_gain_baseline.py --resume`),
evaluates all 6 on VinDr-CXR (with --run-aopc) and CheXlocalize, reads the exact DUA-safe
CSV/control_summary outputs across all 5 seeds (42, 1337, 2025, 7, 99), and writes
`results/v13_upgrade/block5_five_seed_summary.json`.
"""
from __future__ import annotations

import argparse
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

from swinjdx.utils.config import load_class_taxonomy

ALL_FIVE_SEEDS = [42, 1337, 2025, 7, 99]


def run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 99])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--gain-batch-size", type=int, default=4)
    parser.add_argument("--gain-grad-accum", type=int, default=2)
    parser.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--local-img-dir", type=Path, default=Path("/content/local_data/images"))
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/v13_upgrade/block5_five_seed_summary.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    tax = load_class_taxonomy(str(REPO_ROOT / "configs/class_taxonomy.yaml"))
    class_list = list(tax["local_classes"])
    test_manifest = REPO_ROOT / "data/processed/test_manifest.jsonl"
    ckpt_dir = REPO_ROOT / "checkpoints"
    results_dir = REPO_ROOT / "results"

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"new_seeds": args.seeds, "runs": {}, "five_seed_aggregates": {}}
    if args.out_json.exists() and not args.force:
        summary = json.loads(args.out_json.read_text(encoding="utf-8"))

    # 1. Swin-T CLS-only (m2) and Dual-Scale (m3)
    for run_type in ["m2", "m3"]:
        for seed in args.seeds:
            run_id = f"{run_type}_s{seed}"
            best_ckpt = ckpt_dir / run_id / "best.pt"
            loc_csv = results_dir / f"per_image_loc_scores_{run_id}_test_manifest.csv"
            m7_csv = results_dir / f"per_image_m7_scores_{run_id}_pixel_mask.csv"

            if not (best_ckpt.is_file() and loc_csv.is_file()) or args.force:
                run_cmd([
                    sys.executable, str(REPO_ROOT / "scripts/train.py"),
                    "--run", run_type,
                    "--seed", str(seed),
                    "--run-id", run_id,
                    "--batch-size", str(args.batch_size),
                    "--grad-accum", str(args.grad_accum),
                    "--amp", args.amp,
                    "--local-img-dir", str(args.local_img_dir),
                    "--ckpt-dir", str(ckpt_dir),
                    "--results-dir", str(results_dir),
                    "--num-workers", str(args.num_workers),
                    "--resume",
                ])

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
                "vindr_eval": summarize_eval_full_csvs(run_id, results_dir, test_manifest, class_list),
                "chex_eval": summarize_m7_chex_csv(run_id, results_dir, mode_tag="pixel_mask"),
            }
            args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 2. GAIN+Soft-Dice baseline (writes results/control_gain_vindr_s{seed}.csv & results/control_summary.json)
    ctrl_path = results_dir / "control_summary.json"
    for seed in args.seeds:
        run_id = f"gain_s{seed}"
        gain_csv = results_dir / f"control_gain_vindr_s{seed}.csv"
        if not gain_csv.is_file() or args.force:
            run_cmd([
                sys.executable, str(REPO_ROOT / "scripts/train_gain_baseline.py"),
                "--seed", str(seed),
                "--batch-size", str(args.gain_batch_size),
                "--grad-accum", str(args.gain_grad_accum),
                "--amp", args.amp,
                "--local-img-dir", str(args.local_img_dir),
                "--ckpt-dir", str(ckpt_dir),
                "--results-dir", str(results_dir),
                "--out-dir", str(results_dir),
                "--num-workers", str(args.num_workers),
                "--resume",
            ])
        ctrl = json.loads(ctrl_path.read_text(encoding="utf-8")) if ctrl_path.is_file() else {}
        summary["runs"][run_id] = ctrl.get("gain_baseline", {}).get("per_seed", {}).get(f"s{seed}")
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 3. Aggregate ALL 5 seeds (42, 1337, 2025, 7, 99) for m2, m3, and gain
    agg: dict[str, Any] = {}
    for run_type in ["m2", "m3"]:
        seed_recs = []
        for s in ALL_FIVE_SEEDS:
            rid = f"{run_type}_s{s}"
            ev = summarize_eval_full_csvs(rid, results_dir, test_manifest, class_list)
            if ev is not None:
                seed_recs.append((s, ev))
        if seed_recs:
            aurocs = [ev["powered8_macro_auroc"] for _, ev in seed_recs if ev.get("powered8_macro_auroc") is not None]
            coupled_p8 = [ev["loc_powered8"].get("coupled_miou_area") for _, ev in seed_recs if ev["loc_powered8"].get("coupled_miou_area") is not None]
            raopc_p8 = [ev["loc_powered8"].get("delta_raopc_excess") for _, ev in seed_recs if ev["loc_powered8"].get("delta_raopc_excess") is not None]
            agg[run_type] = {
                "seeds_present": [s for s, _ in seed_recs],
                "powered8_auroc_mean": float(np.mean(aurocs)) if aurocs else None,
                "powered8_auroc_sd": float(np.std(aurocs, ddof=1)) if len(aurocs) > 1 else 0.0,
                "coupled_miou_p8_mean": float(np.mean(coupled_p8)) if coupled_p8 else None,
                "coupled_miou_p8_sd": float(np.std(coupled_p8, ddof=1)) if len(coupled_p8) > 1 else 0.0,
                "delta_raopc_p8_mean": float(np.mean(raopc_p8)) if raopc_p8 else None,
                "delta_raopc_p8_sd": float(np.std(raopc_p8, ddof=1)) if len(raopc_p8) > 1 else 0.0,
            }

    if ctrl_path.is_file():
        ctrl = json.loads(ctrl_path.read_text(encoding="utf-8"))
        agg["gain_baseline"] = ctrl.get("gain_baseline", {}).get("aggregate")

    summary["five_seed_aggregates"] = agg
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[BLOCK 5 DONE] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
