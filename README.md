# SwinJDX

**Evaluating Anatomical Priors and Deletion Baselines in Explainable Chest X-Ray Classifiers**

[![tests](https://github.com/smzainbd/swin-jdx/actions/workflows/tests.yml/badge.svg)](https://github.com/smzainbd/swin-jdx/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Reproducible PyTorch codebase for evaluating whether bounding-box guidance on intermediate chest radiograph feature maps improves post-hoc attribution localization and deletion-based faithfulness under zero-box-shot class hold-out (`Cardiomegaly` and `Pleural effusion`) and zero-shot cross-hospital domain shift (`CheXlocalize`), while maintaining multi-label classification macro-AUROC within a non-inferiority margin ($`\delta_{\mathrm{NI}} = -0.02`$).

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
| `scripts/` | Core training (`train.py`, `train_gain_baseline.py`), evaluation (`eval_full.py`, `eval_m7_chexlocalize.py`, `eval_parity_cam_p5.py`, `eval_controls.py`, `eval_calibration_and_strata.py`, `eval_gain_and_figures.py`), and table/figure generation (`make_tables.py`, `make_paper_artifacts.py`) |
| `scripts/v13_upgrade/` | Five-block audit suite: rAOPC curve decomposition (`block1_raopc_closure.py`), external TorchXRayVision audit (`block2_external_models_audit.py`), box-shuffled negative control (`block3_train_shuffled_boxes.py`), single-factor LayerNorm ablations (`block4_single_factor_ablations.py`), and 5-seed runner (`block5_five_seed_runner.py`, `v13_common.py`) |
| `scripts/cmpb_eval/` | Manifest anatomical predictability, cross-image permutation control, oracle-free localization, thoracic-proxy-first deletion, and ablation backfill (`cmpb_eval_controls.py`) |
| `notebooks/` | Colab setup (`00a_setup_vindr_dataset.ipynb`), 5-block upgrade (`SwinJDX_v13_Bulletproof_Upgrade_Colab.ipynb`), and one-click eval-only controls (`SwinJDX_CMPB_OneClick_Eval_Colab.ipynb`) |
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

## Running Tests, Audit Controls, and Reproducing Tables

```bash
# Run all unit tests
make test

# Run linter
make lint

# Rebuild summary tables from saved per-image score CSVs
make tables

# Run CMPB eval-only controls (Stages 1-4: anatomical predictability,
# cross-image permutation, thoracic-proxy-first deletion, ablation backfill)
PYTHONPATH=src:scripts:scripts/v13_upgrade python3 scripts/cmpb_eval/cmpb_eval_controls.py \
    --config configs/default.yaml \
    --taxonomy configs/class_taxonomy.yaml \
    --checkpoints-dir checkpoints \
    --local-img-dir data/local_images \
    --out-dir results/cmpb_eval
```

For the 5-block audit suite (`scripts/v13_upgrade/block1_*.py` through `block5_*.py`), see `notebooks/SwinJDX_v13_Bulletproof_Upgrade_Colab.ipynb` for exact CLI arguments and resumable execution order.

## Citation

If you use this codebase in your research, please cite:

```bibtex
@misc{zain2026swinjdx,
  author       = {Zain, S M and Yazdi, Mohammad},
  title        = {Evaluating Anatomical Priors and Deletion Baselines in Explainable Chest X-Ray Classifiers},
  year         = {2026},
  howpublished = {\url{https://github.com/smzainbd/swin-jdx}}
}
```

## License and Dataset Compliance

Source code is released under the **MIT License** (`LICENSE`). Raw radiographs, ground-truth labels, bounding boxes, and masks from **VinDr-CXR** (PhysioNet Credentialed Health Data License 1.5.0) and **CheXpert / CheXlocalize** (Stanford AIMI Research Use Agreement) are never committed to this repository or redistributed. See `MODEL_CARD.md` for dataset terms and clinical scope limitations.
