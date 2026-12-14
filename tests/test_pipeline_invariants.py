"""
tests/test_pipeline_invariants.py — End-to-End Pipeline Invariant & Regression Test Suite.

Run from repo root:
    PYTHONPATH=src pytest tests/test_pipeline_invariants.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def test_effective_batch_size_invariant() -> None:
    from swinjdx.training.trainer import validate_effective_batch_size

    validate_effective_batch_size(4, 2, expected=8)
    validate_effective_batch_size(8, 1, expected=8)
    raised = False
    try:
        validate_effective_batch_size(16, 1, expected=8)
    except ValueError:
        raised = True
    assert raised, "Must reject batch_size * grad_accum != 8"


def test_gate0_blocks_test_splits_and_evaluates_decision() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_gate0", "scripts/eval_gate0.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for forbidden in ["data/processed/test_manifest.jsonl", "data/raw/chexlocalize/gt_segmentations_test.json"]:
        blocked = False
        try:
            mod.assert_validation_only_path(Path(forbidden), "test")
        except RuntimeError:
            blocked = True
        assert blocked, f"Gate 0 failed to block {forbidden}"

    mod.assert_validation_only_path(Path("data/processed/val_manifest.jsonl"), "val")
    res_go = mod.evaluate_gate0_decision(0.02, 0.41, 0.30, 0.86, 0.865, 0.35, 0.27)
    assert res_go["gate0_pass"] is True
    res_nogo = mod.evaluate_gate0_decision(0.02, 0.29, 0.30, 0.86, 0.865, 0.35, 0.27)
    assert res_nogo["gate0_pass"] is False


def test_dua_safe_csv_blocks_ground_truth_columns(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_full", "scripts/eval_full.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_ok = tmp_path / "ok.csv"
    mod.write_dua_safe_csv([{"image_id": "a1", "run_id": "m2_s42", "prob_c00": 0.42}], out_ok)
    assert out_ok.exists()

    blocked = False
    try:
        mod.write_dua_safe_csv([{"image_id": "a1", "y_true": 1, "prob_c00": 0.42}], tmp_path / "bad.csv")
    except RuntimeError:
        blocked = True
    assert blocked, "DUA guard must block y_true column"


def test_dataset_per_epoch_augmentation_variation(tmp_path: Path) -> None:
    from swinjdx.data.dataset import CXRDataset

    img_p = tmp_path / "img0.png"
    Image.fromarray(np.full((224, 224), 120, dtype=np.uint8)).save(img_p)
    man_p = tmp_path / "train.jsonl"
    man_p.write_text(
        json.dumps({"image_id": "img0", "image_path": str(img_p), "multi_hot": [1] + [0] * 13, "boxes": []}) + "\n",
        encoding="utf-8",
    )
    ds = CXRDataset(str(man_p), [f"c{i}" for i in range(14)], image_size=224, is_train=True, seed=42)
    ds.set_epoch(0)
    a0 = np.asarray(ds[0]["image"])
    ds.set_epoch(1)
    a1 = np.asarray(ds[0]["image"])
    assert not np.allclose(a0, a1), "Clinical augmentation must vary across epochs"


def test_nchw_and_nhwc_channel_reduction() -> None:
    from swinjdx.eval.attribution import reduce_ig_channels

    fake_nchw = np.random.default_rng(0).standard_normal((1, 192, 14, 14)).astype(np.float32)
    fake_nhwc = np.transpose(fake_nchw, (0, 2, 3, 1))
    m_nchw = reduce_ig_channels(fake_nchw, layout="nchw")
    m_nhwc = reduce_ig_channels(fake_nhwc, layout="nhwc")
    assert m_nchw.shape == (14, 14) and m_nhwc.shape == (14, 14)
    assert np.allclose(m_nchw, m_nhwc, atol=1e-6)
