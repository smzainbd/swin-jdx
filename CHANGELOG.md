# Changelog

## [1.0.0] - 2026-12-10

### Added
- Core `swinjdx` package (`src/swinjdx/`) with multi-radiologist 2-of-3 connected-component box consensus, majority-vote label aggregation, aspect-preserving letterbox resizing, and clinical augmentations.
- Dual-scale Swin-Tiny and ConvNeXt-Tiny architectures (`P3` LSE occurrence head + `P5` global head) and box-area-quantile Soft-Dice guidance loss with held-out class masking.
- Evaluation suite covering Coupled Layer-IG, `P5` Grad-CAM, intrinsic occurrence maps, area-matched mIoU, anatomical prior baselines, 10-step Gaussian-blur deletion/insertion AOPC, image-clustered BCa bootstrap, fast DeLong tests, and Holm step-down correction.
- Training and evaluation CLI scripts (`scripts/`), GAIN+SoftDice and YOLOv8s baseline runners, external zero-shot CheXlocalize evaluation, and deterministic table/figure builders.
- Ten unit and invariant test suites (`tests/`) and GitHub Actions CI workflow (`.github/workflows/tests.yml`).
