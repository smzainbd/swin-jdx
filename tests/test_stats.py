"""
Unit tests for swinjdx.eval.stats:
- Verifies single-class and cluster BCa bootstrap + simultaneous Bonferroni CIs
- Verifies exact Sun & Xu (2014) fast DeLong test and unbiased 2-seed M2 mean-of-AUROCs
  (`0.5 * (AUROC_s42 + AUROC_s1337)`, proving it avoids the ensemble inflation of averaging M2 scores)
- Verifies two-seed positivity check and Holm step-down gate
- Verifies correlated-class Tier-1 non-inferiority gate power simulation across true_delta_auroc.
Run via `pytest tests/` or `PYTHONPATH=src python3 tests/test_stats.py`.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from swinjdx.eval.stats import (
    check_multi_seed_consistency,
    check_two_seed_consistency,
    cluster_paired_ci_and_pvalue,
    evaluate_m3b_dual_anatomy_holm,
    fast_delong_paired_test,
    fast_roc_auc,
    holm_stepdown_tier2_gate,
    paired_auroc_ci_and_delong,
    paired_single_class_ci_and_pvalue,
    simulate_tier1_ni_gate_power,
)
from swinjdx.utils.config import load_class_taxonomy, load_config


def test_single_and_cluster_bca_bootstrap():
    rng = np.random.default_rng(42)

    s_off = rng.uniform(0.1, 0.4, size=60)
    s_on = s_off + rng.normal(0.08, 0.05, size=60)
    res_single = paired_single_class_ci_and_pvalue(s_on, s_off, k_family=8, n_resamples=999, seed=42)
    assert res_single["delta"] > 0.04
    assert res_single["ci_sim_low"] <= res_single["ci95_low"] < res_single["delta"] < res_single["ci95_high"] <= res_single["ci_sim_high"]
    assert 0.0 < res_single["p_raw"] <= res_single["p_bonf"] <= 1.0

    rows = []
    for img_idx in range(50):
        n_inst = rng.integers(1, 4)
        img_shift = rng.normal(0.07, 0.04)
        for _ in range(n_inst):
            base = rng.uniform(0.1, 0.5)
            rows.append({
                "image_id": f"img_{img_idx:03d}",
                "score_off": base,
                "score_on": base + img_shift + rng.normal(0.0, 0.01),
            })
    df = pd.DataFrame(rows)
    res_cluster = cluster_paired_ci_and_pvalue(df, k_family=4, n_resamples=999, seed=42)
    assert res_cluster["n_clusters"] == 50
    assert res_cluster["n_instances"] == len(df)
    assert res_cluster["ci_sim_low"] <= res_cluster["ci95_low"] < res_cluster["delta"] < res_cluster["ci95_high"] <= res_cluster["ci_sim_high"]
    assert 0.0 < res_cluster["p_value"] < 0.01


def test_delong_and_unbiased_two_seed_auroc():
    rng = np.random.default_rng(42)
    n_imgs, n_cls = 150, 6
    y_true = (rng.uniform(size=(n_imgs, n_cls)) < 0.25).astype(int)
    for c in range(n_cls):
        if y_true[:, c].sum() == 0:
            y_true[:5, c] = 1
    y_off_42 = y_true * 0.6 + rng.normal(0.0, 0.35, size=(n_imgs, n_cls))
    y_off_1337 = y_true * 0.6 + rng.normal(0.0, 0.35, size=(n_imgs, n_cls))
    y_on = y_true * 0.65 + rng.normal(0.0, 0.35, size=(n_imgs, n_cls))

    # Verify that 2-seed DeLong computes exact 0.5 * (AUC_s42 + AUC_s1337), NOT AUC(0.5*(s42 + s1337))
    dl0 = fast_delong_paired_test(y_true[:, 0], y_on[:, 0], y_off_42[:, 0], y_off_1337[:, 0])
    expected_off_mean = 0.5 * (fast_roc_auc(y_true[:, 0], y_off_42[:, 0]) + fast_roc_auc(y_true[:, 0], y_off_1337[:, 0]))
    ensemble_auc = fast_roc_auc(y_true[:, 0], 0.5 * (y_off_42[:, 0] + y_off_1337[:, 0]))
    assert abs(dl0["auc_off"] - expected_off_mean) < 1e-9
    assert ensemble_auc > expected_off_mean, "Averaging predictions creates an artificial ensemble boost!"

    auroc_res = paired_auroc_ci_and_delong(
        y_true,
        y_on,
        y_off_42,
        y_score_off_s1337=y_off_1337,
        powered_class_indices=[0, 1, 2, 3],
        n_resamples=299,
        seed=42,
    )
    assert auroc_res["baseline_aggregation"] == "mean_of_per_seed_aurocs"
    assert auroc_res["on_model_aggregation"] == "single_seed"
    assert auroc_res["ci95_low"] < auroc_res["macro_auroc_delta"] < auroc_res["ci95_high"]
    assert auroc_res["primary_class_indices"] == [0, 1, 2, 3]

    # Verify symmetric 2-seed vs 2-seed DeLong (`c = [0.5, 0.5, -0.5, -0.5]^T`)
    y_on_1337 = y_true * 0.65 + rng.normal(0.0, 0.35, size=(n_imgs, n_cls))
    dl_2v2 = fast_delong_paired_test(
        y_true[:, 0], y_on[:, 0], y_off_42[:, 0], y_off_1337[:, 0], y_on_1337[:, 0]
    )
    expected_on_mean = 0.5 * (fast_roc_auc(y_true[:, 0], y_on[:, 0]) + fast_roc_auc(y_true[:, 0], y_on_1337[:, 0]))
    assert abs(dl_2v2["auc_on"] - expected_on_mean) < 1e-9
    assert abs(dl_2v2["auc_off"] - expected_off_mean) < 1e-9
    assert abs(dl_2v2["delta"] - (expected_on_mean - expected_off_mean)) < 1e-9

    auroc_2v2 = paired_auroc_ci_and_delong(
        y_true,
        y_on,
        y_off_42,
        y_score_off_s1337=y_off_1337,
        y_score_on_s1337=y_on_1337,
        powered_class_indices=[0, 1, 2, 3],
        n_resamples=299,
        seed=42,
    )
    assert auroc_2v2["baseline_aggregation"] == "mean_of_per_seed_aurocs"
    assert auroc_2v2["on_model_aggregation"] == "mean_of_per_seed_aurocs"
    assert auroc_2v2["ci95_low"] < auroc_2v2["macro_auroc_delta"] < auroc_2v2["ci95_high"]


def test_two_seed_consistency_and_holm_gate():
    s_m2_42 = np.array([0.20, 0.25, 0.30])
    s_m2_1337 = np.array([0.22, 0.27, 0.31])
    s_m3_good = np.array([0.30, 0.35, 0.40])
    s_m3_good_1337 = np.array([0.29, 0.34, 0.39])
    s_m3_mixed = np.array([0.21, 0.26, 0.305])

    c_good = check_two_seed_consistency(s_m3_good, s_m2_42, s_m2_1337)
    assert c_good["both_seeds_positive"] is True
    assert c_good["model_aggregation"] == "single_seed"

    c_good_2v2 = check_two_seed_consistency(s_m3_good, s_m2_42, s_m2_1337, s_m3_good_1337)
    assert c_good_2v2["both_seeds_positive"] is True
    assert c_good_2v2["model_aggregation"] == "two_seed_mean_of_metrics"
    assert c_good_2v2["delta_seed_matched_s42"] > 0.0 and c_good_2v2["delta_seed_matched_s1337"] > 0.0

    c_mixed = check_two_seed_consistency(s_m3_mixed, s_m2_42, s_m2_1337)
    assert c_mixed["both_seeds_positive"] is False

    # Verify dual-anatomy Holm step-down across Cardiomegaly & Pleural effusion
    m3b_dual = evaluate_m3b_dual_anatomy_holm(0.008, True, 0.032, True)
    assert m3b_dual["both_anatomies_passed"] is True
    assert m3b_dual["anatomy_outcome_code"] == "Dual_Anatomy_Transfer"

    m3b_cardio_only = evaluate_m3b_dual_anatomy_holm(0.011, True, 0.14, True)
    assert m3b_cardio_only["cardio_passed"] is True and m3b_cardio_only["pleural_passed"] is False
    assert m3b_cardio_only["any_anatomy_passed"] is True
    assert m3b_cardio_only["anatomy_outcome_code"] == "Cardiomegaly_Only_Boundary"

    g_dual = holm_stepdown_tier2_gate(True, True, 0.012, True, 0.038, True)
    assert g_dual["outcome_code"] == "Outcome_A_Dual"
    assert g_dual["auroc_preservation_status"] == "non_inferior_preserved"

    g_blocked = holm_stepdown_tier2_gate(True, True, 0.012, False, 0.038, True)
    assert g_blocked["h3_passed"] is False and g_blocked["h4_passed"] is False
    assert g_blocked["outcome_code"] == "Outcome_B_InDist_Only"


def test_config_and_taxonomy_loaders():
    cfg = load_config()
    tax = load_class_taxonomy()
    assert cfg["data"]["image_size"] == 448
    assert len(tax["local_classes"]) == 14
    assert cfg["m3b"]["held_out_classes"] == ["Cardiomegaly", "Pleural effusion"]
    assert cfg["robustness"]["seed_replication"]["core_mandatory_runs"] == 9
    assert cfg["xai_eval"]["branch_decomposition"]["enabled"] is True
    assert cfg["m7"]["external_public_baselines"]["enabled"] is True


def test_tier1_ni_gate_power_simulation():
    sim0_2v2 = simulate_tier1_ni_gate_power(
        paired_score_corr=0.85, inter_class_corr=0.25, true_delta_auroc=0.0, n_trials=80, seed=42, n_on_seeds=2
    )
    sim0_1v2 = simulate_tier1_ni_gate_power(
        paired_score_corr=0.85, inter_class_corr=0.25, true_delta_auroc=0.0, n_trials=80, seed=42, n_on_seeds=1
    )
    sim_neg01 = simulate_tier1_ni_gate_power(
        paired_score_corr=0.85, inter_class_corr=0.25, true_delta_auroc=-0.01, n_trials=80, seed=42, n_on_seeds=2
    )
    assert sim0_2v2["powered_8_mean_se"] < sim0_2v2["all_14_mean_se"]
    assert sim0_2v2["powered_8_mean_se"] < sim0_1v2["powered_8_mean_se"], "2-seed M3 must reduce SE relative to 1-seed M3!"
    assert sim0_2v2["powered_8_pass_rate"] >= sim0_2v2["all_14_pass_rate"]
    assert sim0_2v2["powered_8_pass_rate"] > sim_neg01["powered_8_pass_rate"]


def test_three_seed_delong_and_ni_pvalue():
    rng = np.random.default_rng(123)
    n_imgs, n_cls = 160, 6
    y_true = (rng.uniform(size=(n_imgs, n_cls)) < 0.30).astype(int)
    for c in range(n_cls):
        if y_true[:, c].sum() == 0:
            y_true[:5, c] = 1
    y_off_3 = np.stack([y_true * 0.55 + rng.normal(0.0, 0.35, size=(n_imgs, n_cls)) for _ in range(3)], axis=0)
    y_on_3 = np.stack([y_true * 0.62 + rng.normal(0.0, 0.35, size=(n_imgs, n_cls)) for _ in range(3)], axis=0)

    dl = fast_delong_paired_test(y_true[:, 0], y_on_3[:, :, 0], y_off_3[:, :, 0])
    assert dl["n_seeds_on"] == 3 and dl["n_seeds_off"] == 3
    exp_on = float(np.mean([fast_roc_auc(y_true[:, 0], y_on_3[s, :, 0]) for s in range(3)]))
    exp_off = float(np.mean([fast_roc_auc(y_true[:, 0], y_off_3[s, :, 0]) for s in range(3)]))
    assert abs(dl["auc_on"] - exp_on) < 1e-9
    assert abs(dl["auc_off"] - exp_off) < 1e-9

    auroc_3v3 = paired_auroc_ci_and_delong(
        y_true,
        y_on_3,
        y_off_3,
        powered_class_indices=[0, 1, 2, 3],
        ni_margin=-0.02,
        n_resamples=199,
        seed=42,
    )
    assert auroc_3v3["n_seeds_on"] == 3 and auroc_3v3["n_seeds_off"] == 3
    assert 0.0 < auroc_3v3["macro_p_delong_ni"] < 1e-3
    assert auroc_3v3["non_inferior_at_minus_0_02"] is True

    mcons = check_multi_seed_consistency(
        {"42": np.array([0.30, 0.35]), "1337": np.array([0.31, 0.36]), "2025": np.array([0.32, 0.37])},
        {"42": np.array([0.20, 0.25]), "1337": np.array([0.21, 0.26]), "2025": np.array([0.22, 0.27])},
    )
    assert mcons["n_seeds_on"] == 3 and mcons["n_seeds_off"] == 3
    assert mcons["all_seeds_positive"] is True


if __name__ == "__main__":
    test_single_and_cluster_bca_bootstrap()
    test_delong_and_unbiased_two_seed_auroc()
    test_two_seed_consistency_and_holm_gate()
    test_config_and_taxonomy_loaders()
    test_tier1_ni_gate_power_simulation()
    test_three_seed_delong_and_ni_pvalue()
    print("ALL stats & config TESTS PASSED!")
