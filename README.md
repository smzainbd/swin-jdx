# SwinJDX — Box-Guided Chest X-Ray Classification and Attribution Faithfulness Audit

[![tests](https://github.com/smzainbd/swin-jdx/actions/workflows/tests.yml/badge.svg)](https://github.com/smzainbd/swin-jdx/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Reproducible PyTorch codebase for evaluating whether bounding-box guidance on intermediate chest radiograph feature maps improves post-hoc attribution localization and causal deletion faithfulness under zero-box-shot class hold-out (`Cardiomegaly` and `Pleural effusion`) and zero-shot cross-hospital domain shift (`CheXlocalize`), while maintaining multi-label classification macro-AUROC within a non-inferiority margin ($\delta_{\text{NI}} = -0.02$).

## Repository Layout

| Path | Description |
|---|---|
| `src/swinjdx/data/box_consensus.py` | 2-of-3 connected-component multi-radiologist bounding-box consensus |
| `src/swinjdx/data/label_aggregation.py` | Majority-vote image-level label aggregation and reader-count validation |
| `src/swinjdx/data/resize_and_remap.py` | Aspect-preserving letterbox resizing (`448×448` / `640×640`) and bounding-box remapping |
| `src/swinjdx/data/dataset.py` | PyTorch dataset, consensus union mask builder, and clinical augmentations (no horizontal flip) |
| `src/swinjdx/data/chexlocalize.py` | CheXlocalize external zero-shot dataset loader (pixel masks and tight box masks) |
| `src/swinjdx/models/swin_jdx.py` | Dual-scale Swin-Tiny / ConvNeXt-Tiny classifier (`P3` LSE occurrence head + `P5` global head) |
| `src/swinjdx/losses/faithfulness.py` | Clamped `BCEWithLogitsLoss` + box-area-quantile Soft-Dice guidance loss with held-out class masking |
| `src/swinjdx/eval/localization.py` | Area-matched mIoU, pixel AUPRC, pointing hit rate, energy-in-box, and anatomical prior baselines |
| `src/swinjdx/eval/attribution.py` | Coupled Layer-IG, `P5`-only Layer-IG, Grad-CAM (`P5`), intrinsic occurrence map $M_c$, and completeness checks |
| `src/swinjdx/eval/aopc.py` | 10-step Gaussian-blur deletion/insertion AOPC with paired random baselines (probability, calibrated, and logit space) |
| `src/swinjdx/eval/stats.py` | Image-clustered BCa bootstrap, fast DeLong tests, Holm step-down correction, and multi-seed aggregation |
| `src/swinjdx/training/trainer.py` | Fixed-schedule training loop with mixed precision and deterministic seeding |
| `src/swinjdx/utils/` | Configuration loader (`config.py`) and atomic checkpoint manager (`checkpoint.py`) |
| `scripts/` | Training (`train.py`, `train_gain_baseline.py`), evaluation (`eval_full.py`, `eval_m7_chexlocalize.py`, `eval_parity_cam_p5.py`, `eval_controls.py`, `eval_calibration_and_strata.py`, `eval_gain_and_figures.py`), and table/figure generation (`make_tables.py`, `make_paper_artifacts.py`) |
| `configs/` | Experiment configuration (`default.yaml`) and 14-class taxonomy mapping (`class_taxonomy.yaml`) |
| `tests/` | 10 unit and invariant test suites covering data, models, losses, attribution, AOPC, and statistics |

## Installation

```bash
# Local development and unit testing (CPU)
pip install -e ".[dev]"
make test

# GPU training environment (preserves existing CUDA PyTorch installation)
pip install -e ".[train]"
```

## Running Tests and Reproducing Tables

```bash
# Run all unit tests
make test

# Run linter
make lint

# Rebuild summary tables from saved per-image score CSVs
make tables
```

## License and Dataset Compliance

Source code is released under the **MIT License** (`LICENSE`). Raw radiographs, ground-truth labels, bounding boxes, and masks from **VinDr-CXR** (PhysioNet Credentialed Health Data License 1.5.0) and **CheXpert / CheXlocalize** (Stanford AIMI Research Use Agreement) are never committed to this repository or redistributed. See `MODEL_CARD.md` for dataset terms and clinical scope limitations.
