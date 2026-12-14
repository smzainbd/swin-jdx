"""
Unit tests for swinjdx.eval.localization, swinjdx.eval.attribution, swinjdx.eval.aopc,
and scripts/make_tables.py DUA guardrails:
- Verifies that an oracle map achieves `miou_area_matched == 1.0`, `pixel_auprc == 1.0`,
  `normalized_pixel_auprc == 1.0`, and `pointing_hit_rate == 1.0` even on a small 2% box.
- Verifies Zero-Compute Trivial Anatomical Prior (`compute_class_mean_prior_map`) and
  Permuted-Patient Heatmap Baseline (`evaluate_against_spatial_priors`).
- Verifies Layer-IG completeness delta (`delta_comp < 0.01`), step-up logic, and the
  2-epoch smoke completeness gate (`evaluate_smoke_ig_completeness_gate`).
- Verifies 10-step (0..100%) deletion AOPC (`delta_raopc_excess > 0.18`).
- Verifies DUA guardrail in `scripts/make_tables.py` rejecting ground-truth columns in `results/`.
Run via `pytest tests/` or `PYTHONPATH=src python3 tests/test_localization_and_aopc.py`.
"""
import os
import sys
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from swinjdx.eval.localization import (
    miou_area_matched,
    miou_top20,
    pixel_auprc,
    normalized_pixel_auprc,
    pointing_hit_rate,
    energy_in_box,
    evaluate_instance_localization,
    compute_class_mean_prior_map,
    evaluate_against_spatial_priors,
    map_torchxrayvision_targets_to_vindr,
    evaluate_external_baseline_predictions,
)
from swinjdx.eval.attribution import (
    compute_layer_ig,
    compute_grad_cam_p3,
    extract_intrinsic_occurrence_map,
    evaluate_smoke_ig_completeness_gate,
    compute_branch_attribution_decomposition,
)
from swinjdx.eval.aopc import evaluate_instance_deletion_aopc
from swinjdx.models.swin_jdx import SwinJDXLiteNumpyRef
from make_tables import validate_dua_safe_score_csv
from run_yolo_baseline import rasterize_predictions


def test_oracle_localization_metrics_and_small_box_ceiling():
    gt = np.zeros((100, 100), dtype=np.float32)
    gt[30:40, 40:60] = 1.0

    rng = np.random.default_rng(42)
    oracle = rng.uniform(0.0, 0.2, size=(100, 100)).astype(np.float32)
    oracle[30:40, 40:60] = rng.uniform(0.8, 1.0, size=(10, 20)).astype(np.float32)

    res = evaluate_instance_localization(oracle, gt, top_k_pct=0.20)
    assert abs(res["relative_box_area"] - 0.02) < 1e-6
    assert abs(res["miou_area_matched"] - 1.0) < 1e-6
    assert abs(res["pixel_auprc"] - 1.0) < 1e-6
    assert abs(res["normalized_pixel_auprc"] - 1.0) < 1e-6
    assert abs(res["pointing_hit_rate"] - 1.0) < 1e-6
    assert abs(res["miou_top20"] - 0.10) < 1e-6

    const_map = np.ones((100, 100), dtype=np.float32)
    assert abs(normalized_pixel_auprc(const_map, gt) - 0.0) < 1e-6
    assert abs(energy_in_box(const_map, gt) - 0.02) < 1e-6


def test_trivial_class_mean_prior_and_permuted_patient_baseline():
    # Simulate 6 positive images where each patient's lesion shifts across the mediastinum/thorax
    h, w = 80, 80
    train_masks = np.zeros((6, h, w), dtype=np.float32)
    test_gts = np.zeros((6, h, w), dtype=np.float32)
    patient_specific_hmaps = np.zeros((6, h, w), dtype=np.float32)

    offsets = [(10, 10), (15, 25), (25, 15), (35, 35), (45, 20), (20, 45)]
    for i, (y0, x0) in enumerate(offsets):
        train_masks[i, y0 : y0 + 20, x0 : x0 + 20] = 1.0
        test_gts[i, y0 : y0 + 20, x0 : x0 + 20] = 1.0
        patient_specific_hmaps[i, y0 : y0 + 20, x0 : x0 + 20] = 5.0

    prior_map = compute_class_mean_prior_map(train_masks)
    assert prior_map.shape == (h, w)

    # 1. Patient-specific model beats both static prior and permuted-patient baseline by a wide margin
    res_spec = evaluate_against_spatial_priors(patient_specific_hmaps, test_gts, prior_map, seed=42)
    assert abs(res_spec["model_mean_miou"] - 1.0) < 1e-6
    assert res_spec["delta_vs_class_prior"] > 0.40
    assert res_spec["delta_vs_permuted_patient"] > 0.50

    # 2. A model that only outputs the static class-mean prior on every image gets 0 gain over prior/permuted
    static_hmaps = np.broadcast_to(prior_map[None, :, :], (6, h, w)).copy()
    res_static = evaluate_against_spatial_priors(static_hmaps, test_gts, prior_map, seed=42)
    assert abs(res_static["delta_vs_class_prior"]) < 1e-6
    assert abs(res_static["delta_vs_permuted_patient"]) < 1e-6


def test_layer_ig_completeness_and_smoke_gate():
    rng = np.random.default_rng(7)
    model = SwinJDXLiteNumpyRef(img_size=224, n_classes=14, lse_r=5.0, seed=7)
    x = rng.normal(0.0, 1.0, size=(1, 1, 224, 224)).astype(np.float32)
    _, m_p3, p3_nhwc = model.forward(x)

    ig_out = compute_layer_ig(model, p3_nhwc, class_idx=3, steps=24, max_tol=0.05, max_steps=48, target_size=224)
    assert ig_out["heatmap"].shape == (224, 224)
    assert ig_out["completeness_delta"] < 0.01

    mc_map = extract_intrinsic_occurrence_map(m_p3, class_idx=3, target_size=224)
    gc_map = compute_grad_cam_p3(model, p3_nhwc, class_idx=3, target_size=224)
    assert mc_map.shape == (224, 224) and gc_map.shape == (224, 224)

    g1 = evaluate_smoke_ig_completeness_gate([0.01, 0.02, 0.03], max_median_tol=0.05)
    assert g1["selected_readout"] == "integrated_gradients" and g1["selected_baseline"] == "zero"

    g2 = evaluate_smoke_ig_completeness_gate([0.12, 0.15, 0.18], [0.02, 0.03, 0.025], max_median_tol=0.05)
    assert g2["selected_readout"] == "integrated_gradients" and g2["selected_baseline"] == "train_mean_p3_feature"

    g3 = evaluate_smoke_ig_completeness_gate([0.12, 0.15, 0.18], [0.09, 0.11, 0.14], max_median_tol=0.05)
    assert g3["selected_readout"] == "occurrence_map"

    # Verify P5-only Layer-IG vs Supervised M_c vs Coupled Layer-IG decomposition
    decomp = compute_branch_attribution_decomposition(
        model, p3_nhwc, class_idx=3, steps=24, max_tol=0.05, max_steps=48, target_size=224
    )
    assert decomp["max_abs_decomposition_diff"] < 1e-6
    assert decomp["coupled_ig"]["completeness_delta"] < 0.01
    assert decomp["p5_only_ig"]["completeness_delta"] < 0.01
    assert decomp["p3_only_ig"]["completeness_delta"] < 0.01
    assert decomp["p5_only_ig"]["heatmap"].shape == (224, 224)
    assert decomp["intrinsic_mc"].shape == (224, 224)
    assert 0.0 < decomp["p5_logit_magnitude_share"] < 1.0


def test_external_public_baselines_and_target_mapping():
    pathologies = ["Atelectasis", "Cardiomegaly", "Effusion", "Consolidation", "Pneumothorax", "Lung Opacity"]
    mapping = map_torchxrayvision_targets_to_vindr(pathologies)
    assert mapping["Cardiomegaly"]["txv_index"] == 1
    assert mapping["Pleural effusion"]["txv_index"] == 2
    assert mapping["Lung Opacity"]["txv_index"] == 5

    h, w = 60, 60
    gt_masks = np.zeros((4, h, w), dtype=np.float32)
    m3_maps = np.zeros((4, h, w), dtype=np.float32)
    xrv_chex_maps = np.zeros((4, h, w), dtype=np.float32)
    xrv_all_maps = np.zeros((4, h, w), dtype=np.float32)
    hb_maps = np.zeros((4, h, w), dtype=np.float32)

    for i in range(4):
        gt_masks[i, 15:35, 20:40] = 1.0
        m3_maps[i, 15:35, 20:40] = 5.0
        xrv_chex_maps[i, 18:38, 22:42] = 4.0
        xrv_all_maps[i, 20:40, 25:45] = 3.0
        hb_maps[i, 15:35, 20:40] = 1.0

    ext_res = evaluate_external_baseline_predictions(
        baseline_heatmaps_by_model={
            "densenet121-res224-chex": xrv_chex_maps,
            "densenet121-res224-all": xrv_all_maps,
            "chexlocalize_human_benchmark": hb_maps,
        },
        gt_masks_nhw=gt_masks,
        m3_heatmaps_nhw=m3_maps,
    )
    assert ext_res["densenet121-res224-chex"]["m3_minus_baseline_miou_mean"] > 0.15
    assert ext_res["densenet121-res224-all"]["m3_minus_baseline_miou_mean"] > 0.30
    assert abs(ext_res["chexlocalize_human_benchmark"]["m3_minus_baseline_miou_mean"]) < 1e-6
    assert abs(ext_res["chexlocalize_human_benchmark"]["mean_miou_area_matched"] - 1.0) < 1e-6


def test_deletion_aopc_and_dua_guardrail():
    img = np.zeros((64, 64), dtype=np.float32)
    img[10:20, 10:20] = 1.0
    hmap = np.zeros((64, 64), dtype=np.float32)
    hmap[10:20, 10:20] = 10.0

    def dummy_predictor(batch_n1hw: np.ndarray) -> np.ndarray:
        signal = batch_n1hw[:, 0, 10:20, 10:20].mean(axis=(1, 2))
        logits = np.zeros((len(batch_n1hw), 2), dtype=np.float32)
        logits[:, 0] = 4.0 * signal - 1.0
        return logits

    aopc_res = evaluate_instance_deletion_aopc(
        img, hmap, predict_logits_fn=dummy_predictor, class_idx=0, blur_sigma_px=5.0, seed=42
    )
    assert aopc_res["delta_raopc_excess"] > 0.18 and aopc_res["delta_aopc_cal_excess"] > 0.18
    assert aopc_res["delta_aopc_logit_excess"] > 0.50

    safe_df = pd.DataFrame([{"image_id": "id_1", "model": "M3", "seed": 42, "pred_prob": 0.82}])
    validate_dua_safe_score_csv(safe_df)

    bad_df = pd.DataFrame([{"image_id": "id_1", "pred_prob": 0.82, "y_true": 1}])
    try:
        validate_dua_safe_score_csv(bad_df)
        raise AssertionError("Expected ValueError for y_true column in results CSV")
    except ValueError as e:
        assert "DUA VIOLATION" in str(e)


def test_yolo_rasterize_center_peaked_pointing_hr():
    import types

    class _TensorWrap:
        def __init__(self, arr: np.ndarray):
            self._arr = arr

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _MockBoxes:
        xyxy = _TensorWrap(np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32))
        cls = _TensorWrap(np.array([0], dtype=np.int64))
        conf = _TensorWrap(np.array([0.85], dtype=np.float32))

        def __len__(self):
            return 1

    res = types.SimpleNamespace(boxes=_MockBoxes())

    hmaps, confs = rasterize_predictions(res, n_classes=2, img_size=64)
    assert abs(float(confs[0]) - 0.85) < 1e-6

    gt = np.zeros((64, 64), dtype=np.float32)
    gt[20:40, 20:40] = 1.0
    assert pointing_hit_rate(hmaps[0], gt) == 1.0


if __name__ == "__main__":
    test_oracle_localization_metrics_and_small_box_ceiling()
    test_trivial_class_mean_prior_and_permuted_patient_baseline()
    test_layer_ig_completeness_and_smoke_gate()
    test_external_public_baselines_and_target_mapping()
    test_deletion_aopc_and_dua_guardrail()
    test_yolo_rasterize_center_peaked_pointing_hr()
    print("ALL localization, spatial-prior, attribution, external-baseline, AOPC & DUA guardrail TESTS PASSED!")
