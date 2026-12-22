# Changelog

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
