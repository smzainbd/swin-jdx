#!/usr/bin/env bash
# scripts/run_experiments.sh
# Resumable multi-seed and cross-architecture experiment runner:
#   Chunk 1: Core 3-seed coverage (Swin-T s2025; ConvNeXt-T s1337 & s2025)
#   Chunk 2: Box-supervised detector (YOLOv8s) + GAIN explanation-supervision (3 seeds)
#   Chunk 3: Extra M3b seeds + 640px ConvNeXt-Tiny resolution ablation
#   Final:   GT-box occlusion across all 12 core runs + tables/stats regeneration
#
# Usage:
#   bash scripts/run_experiments.sh              # Run all chunks
#   bash scripts/run_experiments.sh --chunk 1    # Run Chunk 1 only
#   bash scripts/run_experiments.sh --dry-run    # Print plan without running

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DRY_RUN=0
CHUNK="all"
ORIG_ARGS=("$@")

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --chunk) CHUNK="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$CHUNK" != "all" && "$CHUNK" != "1" && "$CHUNK" != "2" && "$CHUNK" != "3" ]]; then
  echo "Invalid --chunk='$CHUNK' (expected all, 1, 2, or 3)" >&2
  exit 2
fi

if [[ "$DRY_RUN" -eq 0 && -z "${PHASE2_INHIBITED:-}" ]] && command -v systemd-inhibit >/dev/null 2>&1; then
  if systemd-inhibit --list >/dev/null 2>&1; then
    export PHASE2_INHIBITED=1
    exec systemd-inhibit --what=idle:sleep --who="SwinJDX" --why="SwinJDX experiments" --mode=block "$0" "${ORIG_ARGS[@]}"
  fi
fi

mkdir -p logs checkpoints results
LOG_FILE="logs/phase2_$(date +%Y%m%d_%H%M%S).log"

log() {
  local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  echo "$msg" | tee -a "$LOG_FILE"
}

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "[DRY-RUN] $*"
    return 0
  fi
  log "[EXEC] $*"
  "$@" 2>&1 | tee -a "$LOG_FILE"
  local rc=${PIPESTATUS[0]}
  if [[ $rc -ne 0 ]]; then
    log "ERROR: Command exited with code $rc: $*"
    exit $rc
  fi
}

is_train_done() {
  local rid="$1"
  local ckpt="checkpoints/${rid}/best.pt"
  local met="results/runs/${rid}/metrics.jsonl"
  if [[ -f "$ckpt" && -f "$met" ]]; then
    local n_ep
    n_ep="$(wc -l < "$met" | tr -d ' ')"
    if [[ "$n_ep" -ge 25 ]]; then
      return 0
    fi
  fi
  return 1
}

train_if_needed() {
  local run_type="$1"
  local seed="$2"
  local rid="$3"
  local bs="$4"
  local ga="$5"
  local img_size="${6:-448}"
  local img_dir="${7:-data/local_images}"

  if is_train_done "$rid"; then
    log "[SKIP TRAIN] $rid already has >=25 epochs and best.pt"
    return 0
  fi

  local resume_flag=()
  if [[ -f "checkpoints/${rid}/last.pt" ]]; then
    resume_flag+=(--resume)
  fi

  local extra_args=()
  if [[ "$img_size" != "448" ]]; then
    extra_args+=(--img-size "$img_size" --local-img-dir "$img_dir" --run-id "$rid")
  fi

  run_cmd .venv/bin/python -u scripts/train.py \
    --run "$run_type" \
    --seed "$seed" \
    --batch-size "$bs" \
    --grad-accum "$ga" \
    --amp bf16 \
    "${extra_args[@]}" \
    "${resume_flag[@]}"
}

eval_vindr_if_needed() {
  local rid="$1"
  local with_aopc="$2"
  local is_cnn="$3"
  local img_size="${4:-448}"
  local img_dir="${5:-data/local_images}"

  local cls_csv="results/per_image_cls_scores_${rid}_test_manifest.csv"
  local loc_csv="results/per_image_loc_scores_${rid}_test_manifest.csv"
  if [[ -f "$cls_csv" && -f "$loc_csv" ]]; then
    log "[SKIP EVAL_FULL] $rid CSVs already exist"
    return 0
  fi

  local extra=()
  if [[ "$is_cnn" -eq 1 ]]; then
    extra+=(--backbone convnext_tiny.fb_in22k_ft_in1k)
  fi
  if [[ "$img_size" != "448" ]]; then
    extra+=(--img-size "$img_size" --local-img-dir "$img_dir")
  fi
  if [[ "$with_aopc" -eq 1 ]]; then
    extra+=(--run-aopc)
  fi

  run_cmd .venv/bin/python -u scripts/eval_full.py \
    --run-id "$rid" \
    --ckpt "checkpoints/${rid}/best.pt" \
    --ig-internal-bs 16 \
    --mean-p3-samples 256 \
    --out-dir results \
    "${extra[@]}"
}

eval_m7_if_needed() {
  local rid="$1"
  local is_cnn="$2"
  local img_size="${3:-448}"
  local img_dir="${4:-data/local_images}"

  local extra=()
  if [[ "$is_cnn" -eq 1 ]]; then
    extra+=(--backbone convnext_tiny.fb_in22k_ft_in1k)
  fi
  if [[ "$img_size" != "448" ]]; then
    extra+=(--img-size "$img_size" --local-img-dir "$img_dir")
  fi

  local px_csv="results/per_image_m7_scores_${rid}_pixel_mask.csv"
  if [[ ! -f "$px_csv" ]]; then
    run_cmd .venv/bin/python -u scripts/eval_m7_chexlocalize.py \
      --run-id "$rid" \
      --ckpt "checkpoints/${rid}/best.pt" \
      --ig-internal-bs 16 \
      --mean-p3-samples 256 \
      --out-dir results \
      "${extra[@]}"
  else
    log "[SKIP M7 pixel] $px_csv exists"
  fi

  local bx_csv="results/per_image_m7_scores_${rid}_box2box.csv"
  if [[ ! -f "$bx_csv" ]]; then
    run_cmd .venv/bin/python -u scripts/eval_m7_chexlocalize.py \
      --run-id "$rid" \
      --ckpt "checkpoints/${rid}/best.pt" \
      --ig-internal-bs 16 \
      --mean-p3-samples 256 \
      --box-to-box \
      --out-dir results \
      "${extra[@]}"
  else
    log "[SKIP M7 box2box] $bx_csv exists"
  fi
}

log "Experiment runner initialized (chunk=$CHUNK, dry_run=$DRY_RUN)"
if [[ "$DRY_RUN" -eq 0 ]]; then
  .venv/bin/python -m pytest tests/ -q 2>&1 | tee -a "$LOG_FILE"
fi

# ---------------------------------------------------------------------------
# CHUNK 1: Core 3-seed coverage (Swin s2025 + ConvNeXt s1337 & s2025)
# ---------------------------------------------------------------------------
if [[ "$CHUNK" == "all" || "$CHUNK" == "1" ]]; then
  log "=== CHUNK 1: Core 3-seed Swin-T & ConvNeXt-T runs ==="
  train_if_needed m2 2025 m2_s2025 8 1
  eval_vindr_if_needed m2_s2025 1 0
  eval_m7_if_needed m2_s2025 0

  train_if_needed m3 2025 m3_s2025 8 1
  eval_vindr_if_needed m3_s2025 1 0
  eval_m7_if_needed m3_s2025 0

  for sd in 1337 2025; do
    train_if_needed m2_cnn "$sd" "m2_cnn_s${sd}" 8 1
    eval_vindr_if_needed "m2_cnn_s${sd}" 1 1
    eval_m7_if_needed "m2_cnn_s${sd}" 1

    train_if_needed m3_cnn "$sd" "m3_cnn_s${sd}" 8 1
    eval_vindr_if_needed "m3_cnn_s${sd}" 1 1
    eval_m7_if_needed "m3_cnn_s${sd}" 1
  done
fi

# ---------------------------------------------------------------------------
# CHUNK 2: Box-supervised detector (YOLOv8s) + GAIN baseline (3 seeds)
# ---------------------------------------------------------------------------
if [[ "$CHUNK" == "all" || "$CHUNK" == "2" ]]; then
  log "=== CHUNK 2: YOLOv8s & GAIN Baselines ==="
  if [[ ! -f "results/control_yolo_vindr.csv" || ! -f "results/control_yolo_chexlocalize.csv" ]]; then
    run_cmd .venv/bin/python -u scripts/run_yolo_baseline.py --epochs 30 --batch 16 --seed 42
  else
    log "[SKIP YOLO] control_yolo_*.csv already exist"
  fi

  for sd in 42 1337 2025; do
    if [[ ! -f "results/control_gain_vindr_s${sd}.csv" || ! -f "results/control_gain_chexlocalize_s${sd}.csv" ]]; then
      resume_g=()
      if [[ -f "checkpoints/gain_s${sd}/last.pt" ]]; then
        resume_g+=(--resume)
      fi
      run_cmd .venv/bin/python -u scripts/train_gain_baseline.py \
        --seed "$sd" --batch-size 4 --grad-accum 2 --amp bf16 "${resume_g[@]}"
    else
      log "[SKIP GAIN s${sd}] control_gain_*_s${sd}.csv already exist"
    fi
  done
fi

# ---------------------------------------------------------------------------
# CHUNK 3: Extra M3b seeds + 640px ConvNeXt-Tiny resolution ablation
# ---------------------------------------------------------------------------
if [[ "$CHUNK" == "all" || "$CHUNK" == "3" ]]; then
  log "=== CHUNK 3: Extra M3b seeds & 640px Resolution Check ==="
  train_if_needed m3b_cardio 2025 m3b_cardio_s2025 8 1
  eval_vindr_if_needed m3b_cardio_s2025 0 0

  for sd in 1337 2025; do
    train_if_needed m3b_pleural "$sd" "m3b_pleural_s${sd}" 8 1
    eval_vindr_if_needed "m3b_pleural_s${sd}" 0 0
  done

  run_cmd .venv/bin/python -u scripts/prepare_images_640.py --size 640 --out-dir data/local_images_640 --workers 8

  train_if_needed m2_cnn 42 m2_cnn640_s42 4 2 640 data/local_images_640
  eval_vindr_if_needed m2_cnn640_s42 1 1 640 data/local_images_640
  eval_m7_if_needed m2_cnn640_s42 1 640 data/local_images_640

  train_if_needed m3_cnn 42 m3_cnn640_s42 4 2 640 data/local_images_640
  eval_vindr_if_needed m3_cnn640_s42 1 1 640 data/local_images_640
  eval_m7_if_needed m3_cnn640_s42 1 640 data/local_images_640
fi

# ---------------------------------------------------------------------------
# Finalization (when chunk == all)
# ---------------------------------------------------------------------------
if [[ "$CHUNK" == "all" ]]; then
  log "=== FINALIZATION: GT-Box Occlusion (all 12 core runs) & Table Regeneration ==="
  run_cmd .venv/bin/python -u scripts/eval_controls.py \
    --tasks occlusion \
    --occlusion-runs m2_s42 m2_s1337 m2_s2025 m3_s42 m3_s1337 m3_s2025 m2_cnn_s42 m2_cnn_s1337 m2_cnn_s2025 m3_cnn_s42 m3_cnn_s1337 m3_cnn_s2025

  run_cmd .venv/bin/python -u scripts/make_tables.py --results-dir results --n-resamples 9999
fi

log "All requested experiments completed."
