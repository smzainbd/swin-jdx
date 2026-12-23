# Changelog

## [1.1.0] - 2026-12-24

### Added
- `scripts/v13_upgrade/`: five-block audit scripts (`block1_raopc_closure.py`, `block2_external_models_audit.py`, `block3_train_shuffled_boxes.py`, `block4_single_factor_ablations.py`, `block5_five_seed_runner.py`, `v13_common.py`).
- `scripts/cmpb_eval/cmpb_eval_controls.py`: canonical v3 resumable evaluation script covering manifest anatomical predictability, cross-image permutation control, oracle-free localization metrics, thoracic-proxy-first deletion, and LayerNorm ablation backfill.
- `notebooks/SwinJDX_CMPB_OneClick_Eval_Colab.ipynb` and `notebooks/SwinJDX_v13_Bulletproof_Upgrade_Colab.ipynb` (outputs stripped and blinding regex sanitized for clean redistribution).

### Changed
- Updated `MODEL_CARD.md` with 5-seed (`42, 1337, 2025, 7, 99`), shuffled-box negative-control, same-readout permutation, and thoracic-proxy-first deletion results while preserving the 3-seed confirmatory reference table.
- Updated `README.md` with repository layout entries and CLI usage for `scripts/cmpb_eval/` and `scripts/v13_upgrade/`.
- Resolved all Ruff checks across the newly added scripts so `ruff check src/ tests/ scripts/` exits with 0 errors.

## [1.0.1] - 2026-12-23

### Changed
- Resolved all 148 Ruff lint checks across `src/`, `tests/`, and `scripts/`, including missing `Any` import in `src/swinjdx/eval/stats.py` and loop-variable closure binding in `scripts/eval_calibration_and_strata.py`.
- Narrowed broad exception handlers in `src/swinjdx/data/chexlocalize.py`, `src/swinjdx/utils/checkpoint.py`, and `scripts/eval_gain_and_figures.py`, and set executable permissions on CLI scripts with shebangs.
- Added a `ruff check src/ tests/ scripts/` step to GitHub Actions CI (`.github/workflows/tests.yml`) and status badges to `README.md`.
- Kept `/data/` root-anchored in `.gitignore` so `src/swinjdx/data/` remains tracked, and added local-only workspace ignores (`.claude/`, `.cursor/`, `_archive_to_delete/`).

## [1.0.0] - 2026-12-10

### Added
- Core `swinjdx` package (`src/swinjdx/`) with multi-radiologist 2-of-3 connected-component box consensus, majority-vote label aggregation, aspect-preserving letterbox resizing, and clinical augmentations.
- Dual-scale Swin-Tiny and ConvNeXt-Tiny architectures (`P3` LSE occurrence head + `P5` global head) and box-area-quantile Soft-Dice guidance loss with held-out class masking.
- Evaluation suite covering Coupled Layer-IG, `P5` Grad-CAM, intrinsic occurrence maps, area-matched mIoU, anatomical prior baselines, 10-step Gaussian-blur deletion/insertion AOPC, image-clustered BCa bootstrap, fast DeLong tests, and Holm step-down correction.
- Training and evaluation CLI scripts (`scripts/`), GAIN+SoftDice and YOLOv8s baseline runners, external zero-shot CheXlocalize evaluation, and deterministic table/figure builders.
- Ten unit and invariant test suites (`tests/`) and GitHub Actions CI workflow (`.github/workflows/tests.yml`).
