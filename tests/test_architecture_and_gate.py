"""
tests/test_architecture_and_gate.py — Unit tests for dual-scale architecture, losses, and validation gate.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def test_bfull_swinjdx_identities_and_ig_linearity() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from swinjdx.eval.attribution import compute_branch_attribution_decomposition, compute_layer_ig
    from swinjdx.models.swin_jdx import SwinJDXLite

    cfg = {
        "backbone": {"name": "swin_tiny_patch4_window7_224", "in_chans": 1, "pretrained": False, "img_size": 224},
        "occurrence_head": {"lse_r": 5.0},
        "train": {"gradient_checkpointing": False},
    }
    model = SwinJDXLite(cfg, n_classes=14).eval()
    x = torch.randn(1, 1, 224, 224)
    with torch.no_grad():
        out = model.forward_with_branches(x)
        z_fwd, m_fwd, p3_nhwc = model(x)
        br = model.forward_branches_from_p3(p3_nhwc)

    assert set(out.keys()) == {"z_hat", "z_p5", "z_p3", "m_p3", "cam_p5", "p3_nhwc"}
    assert out["cam_p5"].shape == (1, 14, 7, 7)
    assert out["m_p3"].shape == (1, 14, 28, 28)

    cam_mean = out["cam_p5"].mean(dim=(-2, -1))
    assert torch.allclose(cam_mean, out["z_p5"], atol=1e-5)
    assert torch.allclose(z_fwd, br["z_hat"], atol=1e-5)
    assert torch.allclose(m_fwd, br["m_p3"], atol=1e-5)

    # Spatial [1, H3, W3, C] mean-P3 baseline and exact linear branch decomposition
    spatial_mean_p3 = torch.randn_like(p3_nhwc) * 0.25
    decomp = compute_branch_attribution_decomposition(
        model,
        p3_nhwc,
        class_idx=1,
        steps=12,
        max_tol=0.05,
        max_steps=24,
        baseline_mode="train_mean_p3_feature",
        mean_p3_baseline=spatial_mean_p3,
        internal_batch_size=4,
        target_size=224,
    )
    assert decomp["max_abs_decomposition_diff"] < 1e-4

    # Missing baseline must fail loudly rather than falling back silently to zeros
    with pytest.raises(ValueError, match="mean_p3_baseline"):
        compute_layer_ig(
            model,
            p3_nhwc,
            class_idx=1,
            steps=8,
            baseline_mode="train_mean_p3_feature",
            mean_p3_baseline=None,
            target_size=224,
        )


def test_vectorized_soft_dice_matches_numpy_and_masks_held_out() -> None:
    torch = pytest.importorskip("torch")
    from swinjdx.losses.faithfulness import box_area_quantile_soft_dice_loss

    rng = np.random.default_rng(7)
    occ_np = rng.standard_normal((2, 4, 14, 14)).astype(np.float32)
    gt_np = np.zeros((2, 4, 56, 56), dtype=np.float32)
    gt_np[0, 1, 10:26, 12:30] = 1.0
    gt_np[1, 3, 20:38, 18:40] = 1.0
    hb_np = np.array([[0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float32)

    held = [0, 0, 0, 1]
    loss_np, meta_np = box_area_quantile_soft_dice_loss(occ_np, gt_np, hb_np, held_out_class_mask=held, tau=0.6)
    loss_pt, meta_pt = box_area_quantile_soft_dice_loss(
        torch.from_numpy(occ_np),
        torch.from_numpy(gt_np),
        torch.from_numpy(hb_np),
        held_out_class_mask=held,
        tau=0.6,
    )
    assert meta_np["n_active_instances"] == 1
    assert meta_pt["n_active_instances"] == 1
    assert abs(float(loss_pt.item()) - float(loss_np)) < 1e-2


def test_gate0_strict_leakage_and_branch_health_rules() -> None:
    spec = importlib.util.spec_from_file_location("eval_gate0", "scripts/eval_gate0.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for forbidden in [
        "data/processed/official_test_manifest.jsonl",
        "data/raw/chexlocalize/hb_segmentations_test.json",
        "data/raw/chexpert/test/patient00001/study1/view1_frontal.jpg",
    ]:
        with pytest.raises(RuntimeError):
            mod.assert_validation_only_path(Path(forbidden), "test")

    bad_branch = mod.evaluate_gate0_decision(
        0.01, 0.25, 0.18, 0.95, 0.955, 0.16, 0.10,
        median_p5_ig_delta_comp=0.01, val_p3_auroc_m3=0.52, val_corr_p5_p3_m3=-0.4,
    )
    assert bad_branch["branch_health_pass"] is False
    assert bad_branch["gate0_pass"] is False

    bad_p5_comp = mod.evaluate_gate0_decision(
        0.01, 0.25, 0.18, 0.95, 0.955, 0.16, 0.10,
        median_p5_ig_delta_comp=0.20, val_p3_auroc_m3=0.88, val_corr_p5_p3_m3=0.6,
    )
    assert bad_p5_comp["ig_completeness_pass"] is False
    assert bad_p5_comp["gate0_pass"] is False

    all_ok = mod.evaluate_gate0_decision(
        0.01, 0.25, 0.18, 0.95, 0.955, 0.16, 0.10,
        median_p5_ig_delta_comp=0.02, val_p3_auroc_m3=0.88, val_corr_p5_p3_m3=0.6,
    )
    assert all_ok["branch_health_pass"] is True
    assert all_ok["ig_completeness_pass"] is True
    assert all_ok["gate0_pass"] is True


def test_aopc_random_tie_breaking_on_zero_map() -> None:
    from swinjdx.eval.aopc import evaluate_instance_deletion_aopc

    img = np.linspace(0.0, 1.0, 32 * 32, dtype=np.float32).reshape(32, 32)
    hmap = np.zeros((32, 32), dtype=np.float32)
    hmap[20:24, 20:24] = 1.0

    seen_top_means = []

    def _pred(stack: np.ndarray) -> np.ndarray:
        # Compare step 2 (20% masked) mean intensity in top 4 rows: under mergesort raster bias,
        # top rows were always deleted at the very first zero-pixel step.
        seen_top_means.append(float(stack[2, 0, :4, :].mean()))
        return np.zeros((stack.shape[0], 2), dtype=np.float32)

    evaluate_instance_deletion_aopc(img, hmap, _pred, class_idx=0, blur_sigma_px=3.0, seed=1)
    evaluate_instance_deletion_aopc(img, hmap, _pred, class_idx=0, blur_sigma_px=3.0, seed=999)
    assert abs(seen_top_means[0] - seen_top_means[1]) > 1e-6


def test_chexlocalize_bilateral_tight_box_preserves_gap() -> None:
    from swinjdx.data.chexlocalize import mask_to_tight_box_mask

    m = np.zeros((32, 32), dtype=np.float32)
    m[8:14, 2:7] = 1.0
    m[10:16, 24:29] = 1.0
    boxed = mask_to_tight_box_mask(m)
    assert boxed[8:14, 2:7].min() == 1.0
    assert boxed[10:16, 24:29].min() == 1.0
    assert boxed[:, 10:20].sum() == 0.0


def test_stats_single_class_delong_jackknife_matches_exact_delong() -> None:
    from swinjdx.eval.stats import fast_delong_paired_test, paired_auroc_ci_and_delong

    rng = np.random.default_rng(123)
    y = np.zeros((80, 2), dtype=int)
    y[:15, 0] = 1
    y[20:45, 1] = 1
    s_on = rng.normal(0.0, 1.0, size=(80, 2)) + 0.8 * y
    s_off = rng.normal(0.0, 1.0, size=(80, 2)) + 0.5 * y

    dl = fast_delong_paired_test(y[:, 0], s_on[:, 0], s_off[:, 0])
    macro = paired_auroc_ci_and_delong(
        y, s_on, s_off, powered_class_indices=[0], n_resamples=100, seed=7
    )
    assert abs(macro["macro_se_delong"] - dl["se_delong"]) < 1e-10


def test_make_tables_validates_m7_and_generates_confirmatory_stats(tmp_path: Path) -> None:
    import json

    import pandas as pd

    spec = importlib.util.spec_from_file_location("make_tables", "scripts/make_tables.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Create synthetic private manifest
    rng = np.random.default_rng(11)
    n_imgs = 40
    manifest_p = tmp_path / "test_manifest.jsonl"
    lines = []
    y_mat = (rng.random((n_imgs, 14)) > 0.7).astype(int)
    for i in range(n_imgs):
        lines.append(json.dumps({"image_id": f"img_{i:03d}", "multi_hot": y_mat[i].tolist()}))
    manifest_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res_dir = tmp_path / "results"
    res_dir.mkdir()
    for rid, seed, boost in [("m2_s42", 42, 0.0), ("m2_s1337", 1337, 0.0), ("m3_s42", 42, 0.12), ("m3_s1337", 1337, 0.12)]:
        cls_rows = []
        for i in range(n_imgs):
            row = {"image_id": f"img_{i:03d}", "run_id": rid, "seed": seed, "t_val": 1.0}
            for c in range(14):
                row[f"prob_c{c:02d}"] = float(np.clip(0.2 + 0.6 * y_mat[i, c] + rng.normal(0, 0.1), 0.01, 0.99))
            cls_rows.append(row)
        pd.DataFrame(cls_rows).to_csv(res_dir / f"per_image_cls_scores_{rid}_test_manifest.csv", index=False)

        loc_rows = [
            {
                "image_id": f"img_{i:03d}",
                "run_id": rid,
                "seed": seed,
                "class_idx": 1,
                "class_name": "Cardiomegaly",
                "coupled_miou_area": float(0.20 + boost + 0.01 * (i % 3)),
                "p5_miou_area": float(0.18 + boost),
                "mc_miou_area": float(0.05 + 2.0 * boost),
                "gradcam_miou_area": float(0.04 + boost),
            }
            for i in range(20)
        ]
        pd.DataFrame(loc_rows).to_csv(res_dir / f"per_image_loc_scores_{rid}_test_manifest.csv", index=False)

        m7_rows = [
            {
                "image_id": f"cx_{i:03d}",
                "run_id": rid,
                "seed": seed,
                "mode": "pixel_mask",
                "class_idx": 1,
                "class_name": "Cardiomegaly",
                "coupled_miou_area": float(0.11 + 0.5 * boost),
                "p5_miou_area": float(0.10 + 0.5 * boost),
                "mc_miou_area": float(0.04 + boost),
            }
            for i in range(15)
        ]
        pd.DataFrame(m7_rows).to_csv(res_dir / f"per_image_m7_scores_{rid}_pixel_mask.csv", index=False)

    out = mod.generate_tables(res_dir, manifest_p, Path("configs/class_taxonomy.yaml"), n_resamples=100)
    assert "table1_classification" in out
    assert "table2_localization" in out
    assert "table3_m7_chexlocalize" in out
    assert "confirmatory_stats_summary" in out
    stats_obj = json.loads(Path(out["confirmatory_stats_summary"]).read_text(encoding="utf-8"))
    assert stats_obj["overall_gatekeeping"]["h4_passed"] is True

    # DUA guard must block label column in M7 CSV
    pd.DataFrame([{"image_id": "cx_000", "run_id": "bad", "seed": 42, "mode": "pixel_mask", "label": 1}]).to_csv(
        res_dir / "per_image_m7_scores_bad_pixel_mask.csv", index=False
    )
    with pytest.raises(ValueError, match="DUA VIOLATION"):
        mod.generate_tables(res_dir, manifest_p, Path("configs/class_taxonomy.yaml"), n_resamples=50)
