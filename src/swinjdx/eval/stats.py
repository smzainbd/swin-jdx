"""
Statistical evaluation primitives for SwinJDX.

Implements:
1. paired_single_class_ci_and_pvalue & cluster_paired_ci_and_pvalue:
   Single-class and image-cluster Efron (1987) BCa bootstrap (with exact leave-one-cluster-out
   jackknife acceleration and bias correction z0) + sign-flip permutation test + Bonferroni
   simultaneous (1 - alpha/K) BCa CIs.
2. fast_delong_paired_test & paired_auroc_ci_and_delong:
   Exact Sun & Xu (2014) fast DeLong test and paired patient-level BCa bootstrap (using the
   O(N log N) DeLong structural-component influence-function jackknife approximation).
   Supports both symmetric 2-seed vs. 2-seed (`c = [0.5, 0.5, -0.5, -0.5]^T` for 2-seed M3 or
   2-seed M3b-Cardiomegaly vs. 2-seed M2) and 1-seed vs. 2-seed (`c = [1.0, -0.5, -0.5]^T` for
   1-seed M3b-Pleural-Effusion vs. 2-seed M2).
   Unbiased multi-seed aggregation rule:
   Whenever a model condition has 2 seeds (`s42` and `s1337`), its multi-seed AUROC is defined
   strictly as the **average of the two per-seed AUROCs**:
       AUROC_bar_{M,c} = 0.5 * [ AUROC(y_c, s_{M,42,c}) + AUROC(y_c, s_{M,1337,c}) ]
   (and in DeLong's test, averaging the structural components V10, V01 of each seed), NEVER
   averaging the raw predicted probabilities before computing AUROC (which would turn a 2-seed
   model into a 2-model ensemble and distort AUROC by ~0.008-0.010).
   Similarly, for localization metrics (`miou_area_matched`, etc.), multi-seed aggregation
   averages the two seeds' per-image scalar metric scores, never ensembling their heatmaps.
3. check_two_seed_consistency, evaluate_m3b_dual_anatomy_holm & holm_stepdown_tier2_gate:
   Enforces the Per-Seed Positivity Guardrail across both 1-seed vs. 2-seed and symmetric
   2-seed vs. 2-seed comparisons, executes Holm step-down across the 2 M3b held-out anatomies
   (`Cardiomegaly` n=181 & `Pleural effusion` n=62), and executes the Two-Tier Gatekeeping +
   Holm Step-Down procedure across Tier 2 ({H3, H4}).
4. simulate_tier1_ni_gate_power:
   Monte Carlo power simulator for the H2 non-inferiority gate (`ci95_low > -0.02`) modeling
   both inter-class patient correlation (`inter_class_corr = 0.25`) and realistic multi-task
   accuracy trade-offs (`true_delta_auroc in {0.000, -0.005, -0.010}`) using the unbiased
   mean-of-AUROCs estimator (for both `n_on_seeds=2` symmetric 2v2 and `n_on_seeds=1` 1v2).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import bootstrap, norm, permutation_test, rankdata


def fast_roc_auc(y_true_1d: np.ndarray, y_score_1d: np.ndarray) -> float:
    """
    Exact Mann-Whitney U / Wilcoxon rank-sum computation of binary ROC AUC in O(N log N)
    with tie handling (identical to sklearn.metrics.roc_auc_score, zero sklearn dependency).
    """
    y = np.asarray(y_true_1d, dtype=int)
    s = np.asarray(y_score_1d, dtype=float)
    pos = y == 1
    n_pos = int(np.sum(pos))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    u_stat = np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def _bca_interval_from_boots_and_jackknife(
    point_est: float,
    boot_ests: np.ndarray,
    jackknife_ests: np.ndarray,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """
    Compute Efron (1987) BCa confidence interval endpoints.
    """
    boot_ests = np.asarray(boot_ests, dtype=float)
    boot_ests = boot_ests[np.isfinite(boot_ests)]
    if len(boot_ests) == 0 or np.allclose(boot_ests, boot_ests[0]):
        return float(point_est), float(point_est)

    prop_less = np.clip(
        np.mean(boot_ests < point_est),
        1.0 / (2.0 * len(boot_ests)),
        1.0 - 1.0 / (2.0 * len(boot_ests)),
    )
    z0 = float(norm.ppf(prop_less))

    jk = np.asarray(jackknife_ests, dtype=float)
    jk_mean = float(np.mean(jk))
    diff = jk_mean - jk
    denom = 6.0 * (np.sum(diff ** 2) ** 1.5)
    a = float(np.sum(diff ** 3) / denom) if denom > 1e-18 else 0.0

    alpha_tail = (1.0 - confidence_level) / 2.0
    z_low = float(norm.ppf(alpha_tail))
    z_high = float(norm.ppf(1.0 - alpha_tail))

    def _adj_pct(z_alpha: float) -> float:
        num = z0 + z_alpha
        den = 1.0 - a * num
        if abs(den) < 1e-12:
            return float(norm.cdf(z_alpha))
        return float(np.clip(norm.cdf(z0 + num / den), 0.0, 1.0))

    q_low = _adj_pct(z_low)
    q_high = _adj_pct(z_high)
    low, high = np.quantile(boot_ests, [q_low, q_high])
    return float(low), float(high)


def paired_single_class_ci_and_pvalue(
    scores_on: np.ndarray,
    scores_off: np.ndarray,
    k_family: int = 1,
    alpha: float = 0.05,
    n_resamples: int = 9999,
    seed: int = 42,
) -> dict:
    diff = np.asarray(scores_on, dtype=float) - np.asarray(scores_off, dtype=float)
    point_est = float(np.mean(diff))
    if np.allclose(diff, diff[0]):
        ci95_low = ci95_high = ci_sim_low = ci_sim_high = point_est
    else:
        ci_95 = bootstrap(
            (diff,),
            statistic=np.mean,
            n_resamples=n_resamples,
            confidence_level=1.0 - alpha,
            method="BCa",
            random_state=seed,
        ).confidence_interval
        ci_sim = (
            bootstrap(
                (diff,),
                statistic=np.mean,
                n_resamples=n_resamples,
                confidence_level=1.0 - (alpha / k_family),
                method="BCa",
                random_state=seed,
            ).confidence_interval
            if k_family > 1
            else ci_95
        )
        ci95_low, ci95_high = float(ci_95.low), float(ci_95.high)
        ci_sim_low, ci_sim_high = float(ci_sim.low), float(ci_sim.high)

    perm = permutation_test(
        (scores_on, scores_off),
        statistic=lambda x, y, axis=-1: np.mean(x - y, axis=axis),
        permutation_type="samples",
        vectorized=True,
        n_resamples=n_resamples,
        random_state=seed,
        alternative="two-sided",
    )
    p_raw = float(perm.pvalue)
    return {
        "n_images": len(diff),
        "delta": point_est,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "ci_sim_level": float(1.0 - alpha / k_family),
        "ci_sim_low": ci_sim_low,
        "ci_sim_high": ci_sim_high,
        "p_raw": p_raw,
        "p_bonf": float(min(1.0, p_raw * k_family)),
    }


def cluster_paired_ci_and_pvalue(
    df: pd.DataFrame,
    col_on: str = "score_on",
    col_off: str = "score_off",
    cluster_col: str = "image_id",
    k_family: int = 1,
    alpha: float = 0.05,
    n_resamples: int = 9999,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    work = df[[cluster_col, col_on, col_off]].copy()
    work["_diff"] = work[col_on].astype(float) - work[col_off].astype(float)
    grp = work.groupby(cluster_col, sort=False)["_diff"]
    sum_diff = grp.sum().to_numpy(dtype=float)
    counts = grp.size().to_numpy(dtype=float)
    n_clusters = len(sum_diff)
    total_sum = float(sum_diff.sum())
    total_count = float(counts.sum())
    point_est = total_sum / total_count

    idx = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    boot_means = (sum_diff[idx].sum(axis=1)) / (counts[idx].sum(axis=1))

    jk_ests = (total_sum - sum_diff) / np.maximum(total_count - counts, 1.0)
    ci95_low, ci95_high = _bca_interval_from_boots_and_jackknife(
        point_est, boot_means, jk_ests, confidence_level=1.0 - alpha
    )
    sim_level = 1.0 - (alpha / k_family)
    if k_family > 1:
        ci_sim_low, ci_sim_high = _bca_interval_from_boots_and_jackknife(
            point_est, boot_means, jk_ests, confidence_level=sim_level
        )
    else:
        ci_sim_low, ci_sim_high = ci95_low, ci95_high

    signs = rng.choice([-1.0, 1.0], size=(n_resamples, n_clusters))
    perm_stats = (signs * sum_diff[None, :]).sum(axis=1) / total_count
    p_raw = float((1 + np.sum(np.abs(perm_stats) >= abs(point_est))) / (n_resamples + 1))
    return {
        "n_clusters": int(n_clusters),
        "n_instances": int(total_count),
        "delta": float(point_est),
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "ci_sim_level": float(sim_level),
        "ci_sim_low": ci_sim_low,
        "ci_sim_high": ci_sim_high,
        "p_value": p_raw,
        "p_bonf": float(min(1.0, p_raw * k_family)),
    }


def _delong_structural_components(
    y_true_1d: np.ndarray, scores_2d: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true_1d, dtype=int)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    m = len(pos_idx)
    n = len(neg_idx)
    if m == 0 or n == 0:
        raise ValueError("Both positive and negative samples are required for DeLong test.")

    k_models = scores_2d.shape[0]
    aucs = np.empty(k_models, dtype=float)
    v10 = np.empty((k_models, m), dtype=float)
    v01 = np.empty((k_models, n), dtype=float)

    for k in range(k_models):
        s_pos = scores_2d[k, pos_idx]
        s_neg = scores_2d[k, neg_idx]
        s_all = np.concatenate([s_pos, s_neg])
        tz = rankdata(s_all, method="average")
        tx = rankdata(s_pos, method="average")
        ty = rankdata(s_neg, method="average")
        v10[k] = (tz[:m] - tx) / float(n)
        v01[k] = 1.0 - (tz[m:] - ty) / float(m)
        aucs[k] = float(np.mean(v10[k]))

    return aucs, v10, v01


def fast_delong_paired_test(
    y_true_1d: np.ndarray,
    y_score_on_1d: np.ndarray | Sequence[np.ndarray],
    y_score_off_1d: np.ndarray | Sequence[np.ndarray],
    y_score_off_s1337_1d: np.ndarray | None = None,
    y_score_on_s1337_1d: np.ndarray | None = None,
) -> dict:
    """
    Exact paired DeLong test (DeLong et al. 1988; Sun & Xu 2014).
    Supports arbitrary S_on >= 1 vs S_off >= 1 seeds (via 2D `(S, N)` arrays or
    legacy s42/s1337 arguments) with contrast weights `1/S_on` and `-1/S_off`.
    NEVER averages predicted probabilities across seeds before ROC computation.
    """
    y = np.asarray(y_true_1d, dtype=int)

    def _to_seed_list(primary: Any, extra: np.ndarray | None) -> list[np.ndarray]:
        arr = np.asarray(primary, dtype=float)
        if arr.ndim == 2:
            lst = [arr[i] for i in range(arr.shape[0])]
        else:
            lst = [arr]
        if extra is not None:
            lst.append(np.asarray(extra, dtype=float))
        return lst

    on_list = _to_seed_list(y_score_on_1d, y_score_on_s1337_1d)
    off_list = _to_seed_list(y_score_off_1d, y_score_off_s1337_1d)
    s_on = len(on_list)
    s_off = len(off_list)
    scores = np.vstack(on_list + off_list)
    contrast = np.array([1.0 / s_on] * s_on + [-1.0 / s_off] * s_off, dtype=float)

    aucs, v10, v01 = _delong_structural_components(y, scores)
    m = v10.shape[1]
    n = v01.shape[1]
    k_m = len(contrast)
    s10 = np.cov(v10, ddof=1) if m > 1 else np.zeros((k_m, k_m))
    s01 = np.cov(v01, ddof=1) if n > 1 else np.zeros((k_m, k_m))
    cov_mat = (s10 / m) + (s01 / n)

    auc_on = float(np.mean(aucs[:s_on]))
    auc_off = float(np.mean(aucs[s_on:]))

    delta = float(contrast @ aucs)
    var_delta = float(contrast @ cov_mat @ contrast)
    if var_delta <= 1e-18:
        z_stat = 0.0
        p_two_sided = 1.0
    else:
        se_delta = float(np.sqrt(var_delta))
        z_stat = float(delta / se_delta)
        p_two_sided = float(2.0 * norm.sf(abs(z_stat)))

    res: dict = {
        "auc_on": auc_on,
        "auc_off": auc_off,
        "delta": delta,
        "se_delong": float(np.sqrt(max(var_delta, 0.0))),
        "z_stat": z_stat,
        "p_delong": p_two_sided,
        "n_seeds_on": s_on,
        "n_seeds_off": s_off,
        "per_seed_auc_on": [float(a) for a in aucs[:s_on]],
        "per_seed_auc_off": [float(a) for a in aucs[s_on:]],
    }
    if s_off == 2:
        res["auc_off_s42"] = float(aucs[s_on])
        res["auc_off_s1337"] = float(aucs[s_on + 1])
        res["delta_vs_s42"] = float(auc_on - aucs[s_on])
        res["delta_vs_s1337"] = float(auc_on - aucs[s_on + 1])
    if s_on == 2:
        res["auc_on_s42"] = float(aucs[0])
        res["auc_on_s1337"] = float(aucs[1])
        if s_off == 2:
            res["delta_seed_matched_s42"] = float(aucs[0] - aucs[s_on])
            res["delta_seed_matched_s1337"] = float(aucs[1] - aucs[s_on + 1])
    return res


def paired_auroc_ci_and_delong(
    y_true: np.ndarray,
    y_score_on: np.ndarray,
    y_score_off: np.ndarray,
    y_score_off_s1337: np.ndarray | None = None,
    powered_class_indices: Sequence[int] | None = None,
    ni_margin: float = -0.02,
    n_resamples: int = 9999,
    seed: int = 42,
    y_score_on_s1337: np.ndarray | None = None,
) -> dict:
    """
    Computes paired macro-AUROC and per-class AUROC differences via:
      1. Exact paired DeLong test per class + multi-label patient-level structural covariance.
      2. Supports arbitrary S_on >= 1 and S_off >= 1 seeds (via `(S, N, C)` arrays or
         legacy s42/s1337 arguments), averaging single-seed AUROCs (never probabilities).
      3. Evaluates H2 non-inferiority (`ni_margin = -0.02`) and computes both two-sided
         superiority `macro_p_delong` and one-sided non-inferiority `macro_p_delong_ni`.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)

    def _to_3d_list(primary: np.ndarray, extra: np.ndarray | None) -> list[np.ndarray]:
        arr = np.asarray(primary, dtype=float)
        if arr.ndim == 3:
            lst = [arr[i] for i in range(arr.shape[0])]
        else:
            lst = [arr]
        if extra is not None:
            lst.append(np.asarray(extra, dtype=float))
        return lst

    on_list = _to_3d_list(y_score_on, y_score_on_s1337)
    off_list = _to_3d_list(y_score_off, y_score_off_s1337)
    s_on = len(on_list)
    s_off = len(off_list)
    contrast_c = np.array([1.0 / s_on] * s_on + [-1.0 / s_off] * s_off, dtype=float)

    n_imgs, n_cls = y_true.shape
    valid_cls = [c for c in range(n_cls) if 0 < y_true[:, c].sum() < n_imgs]
    if powered_class_indices is not None:
        primary_cls = [c for c in powered_class_indices if c in valid_cls]
    else:
        primary_cls = list(valid_cls)

    per_class_delong = {}
    jk_influence_map: dict[int, np.ndarray] = {}
    for c in valid_cls:
        on_c = np.vstack([a[:, c] for a in on_list])
        off_c = np.vstack([a[:, c] for a in off_list])
        dl = fast_delong_paired_test(y_true[:, c], on_c, off_c)
        per_class_delong[c] = dl
        yc = y_true[:, c]
        pos_idx = np.where(yc == 1)[0]
        neg_idx = np.where(yc == 0)[0]
        scores_c = np.vstack([on_c, off_c])

        _, v10, v01 = _delong_structural_components(yc, scores_c)
        d_v10 = (contrast_c @ v10) - dl["delta"]
        d_v01 = (contrast_c @ v01) - dl["delta"]

        m_pos = len(pos_idx)
        n_neg = len(neg_idx)
        inf_c = np.zeros(n_imgs, dtype=float)
        inf_c[pos_idx] = d_v10 / np.sqrt(max(m_pos * (m_pos - 1), 1))
        inf_c[neg_idx] = d_v01 / np.sqrt(max(n_neg * (n_neg - 1), 1))
        jk_influence_map[c] = inf_c

    def _summarize_subset(cls_subset: list[int]) -> dict:
        point_delta = float(np.mean([per_class_delong[c]["delta"] for c in cls_subset]))
        inf_mat = np.column_stack([jk_influence_map[c] for c in cls_subset])
        macro_inf = inf_mat.mean(axis=1)
        macro_var = float(np.sum(macro_inf ** 2))
        macro_se = float(np.sqrt(max(macro_var, 0.0)))
        macro_z = float(point_delta / macro_se) if macro_se > 1e-12 else 0.0
        macro_p = float(2.0 * norm.sf(abs(macro_z)))
        macro_p_ni = float(norm.sf((point_delta - ni_margin) / macro_se)) if macro_se > 1e-12 else (0.0 if point_delta > ni_margin else 1.0)
        return {
            "delta": point_delta,
            "inf": macro_inf,
            "se": macro_se,
            "p": macro_p,
            "p_ni": macro_p_ni,
        }

    prim_sum = _summarize_subset(primary_cls)
    all_sum = _summarize_subset(valid_cls)

    boot_prim = np.empty(n_resamples, dtype=float)
    boot_all = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        b_idx = rng.integers(0, n_imgs, size=n_imgs)
        d_map = {}
        for c in valid_cls:
            yt = y_true[b_idx, c]
            if 0 < yt.sum() < len(b_idx):
                auc_on_b = float(np.mean([fast_roc_auc(yt, a[b_idx, c]) for a in on_list]))
                auc_off_b = float(np.mean([fast_roc_auc(yt, a[b_idx, c]) for a in off_list]))
                d_map[c] = auc_on_b - auc_off_b
        prim_vals = [d_map[c] for c in primary_cls if c in d_map]
        all_vals = [d_map[c] for c in valid_cls if c in d_map]
        boot_prim[b] = float(np.mean(prim_vals)) if prim_vals else prim_sum["delta"]
        boot_all[b] = float(np.mean(all_vals)) if all_vals else all_sum["delta"]

    jk_prim = prim_sum["delta"] - prim_sum["inf"]
    ci95_low, ci95_high = _bca_interval_from_boots_and_jackknife(
        prim_sum["delta"], boot_prim, jk_prim, confidence_level=0.95
    )

    jk_all = all_sum["delta"] - all_sum["inf"]
    all_ci95_low, all_ci95_high = _bca_interval_from_boots_and_jackknife(
        all_sum["delta"], boot_all, jk_all, confidence_level=0.95
    )

    return {
        "macro_auroc_delta": prim_sum["delta"],
        "ci95_low": float(ci95_low),
        "ci95_high": float(ci95_high),
        "macro_se_delong": prim_sum["se"],
        "macro_p_delong": prim_sum["p"],
        "macro_p_delong_ni": prim_sum["p_ni"],
        "non_inferior_at_minus_0_02": bool(ci95_low > ni_margin),
        "n_seeds_on": s_on,
        "n_seeds_off": s_off,
        "baseline_aggregation": "mean_of_per_seed_aurocs" if s_off > 1 else "single_seed",
        "on_model_aggregation": "mean_of_per_seed_aurocs" if s_on > 1 else "single_seed",
        "primary_class_indices": list(primary_cls),
        "all_classes_macro_auroc_delta": all_sum["delta"],
        "all_classes_ci95_low": float(all_ci95_low),
        "all_classes_ci95_high": float(all_ci95_high),
        "all_classes_se_delong": all_sum["se"],
        "all_classes_p_delong": all_sum["p"],
        "all_classes_p_delong_ni": all_sum["p_ni"],
        "per_class_delong": per_class_delong,
    }


def check_multi_seed_consistency(
    scores_model_by_seed: dict[str, np.ndarray],
    scores_off_by_seed: dict[str, np.ndarray],
) -> dict:
    """
    Per-Seed Positivity Guardrail across arbitrary S_on >= 1 vs S_off >= 1 seeds on
    per-instance scalar metric scores (never ensembling heatmaps).
    Checks that:
      1. Model mean beats every baseline seed,
      2. Every model seed beats the baseline mean, and
      3. Every matched seed pair (`s` in both dicts) is strictly positive.
    """
    on_keys = sorted(scores_model_by_seed.keys())
    off_keys = sorted(scores_off_by_seed.keys())
    on_arrs = [np.asarray(scores_model_by_seed[k], dtype=float) for k in on_keys]
    off_arrs = [np.asarray(scores_off_by_seed[k], dtype=float) for k in off_keys]

    s_mod = np.mean(on_arrs, axis=0)
    s_off = np.mean(off_arrs, axis=0)

    deltas_vs_off = {f"delta_vs_{k}": float(np.mean(s_mod - scores_off_by_seed[k])) for k in off_keys}
    deltas_on_vs_off_mean = {f"delta_{k}_vs_off_mean": float(np.mean(scores_model_by_seed[k] - s_off)) for k in on_keys}
    shared = [k for k in on_keys if k in scores_off_by_seed]
    deltas_matched = {
        f"delta_matched_{k}": float(np.mean(scores_model_by_seed[k] - scores_off_by_seed[k]))
        for k in shared
    }

    all_pos = bool(
        float(np.mean(s_mod - s_off)) > 0.0
        and all(v > 0.0 for v in deltas_vs_off.values())
        and all(v > 0.0 for v in deltas_on_vs_off_mean.values())
        and all(v > 0.0 for v in deltas_matched.values())
    )
    return {
        "model_mean_scores": s_mod,
        "off_mean_scores": s_off,
        "n_seeds_on": len(on_keys),
        "n_seeds_off": len(off_keys),
        "delta_mean": float(np.mean(s_mod - s_off)),
        "deltas_vs_off": deltas_vs_off,
        "deltas_on_vs_off_mean": deltas_on_vs_off_mean,
        "deltas_matched": deltas_matched,
        "all_seeds_positive": all_pos,
    }


def check_two_seed_consistency(
    scores_model: np.ndarray,
    scores_m2_s42: np.ndarray,
    scores_m2_s1337: np.ndarray,
    scores_model_s1337: np.ndarray | None = None,
) -> dict:
    """
    Per-Seed Positivity Guardrail on per-instance scalar metric scores (never ensembling heatmaps):
    `scores_m2_s42` and `scores_m2_s1337` are the scalar evaluation scores (e.g. `miou_area_matched`)
    computed independently on each M2 seed's heatmap.
    When `scores_model_s1337` is also provided (symmetric 2-seed vs. 2-seed for M3 and
    M3b-Cardiomegaly), `s_mod = 0.5 * (scores_model_s42 + scores_model_s1337)` averages the
    two per-seed scalar metric scores (never ensembling heatmaps) and checks that:
      1. The 2-seed model mean beats each M2 seed (`delta_vs_m2_s42 > 0` and `delta_vs_m2_s1337 > 0`),
      2. Each individual model seed beats the 2-seed M2 mean (`delta_mod_s42_vs_m2_mean > 0` and
         `delta_mod_s1337_vs_m2_mean > 0`), and
      3. Both seed-matched deltas (`42 vs 42` and `1337 vs 1337`) are strictly positive.
    """
    s_mod_42 = np.asarray(scores_model, dtype=float)
    s_42 = np.asarray(scores_m2_s42, dtype=float)
    s_1337 = np.asarray(scores_m2_s1337, dtype=float)
    s_mean = 0.5 * (s_42 + s_1337)

    if scores_model_s1337 is None:
        s_mod = s_mod_42
        delta_mean = float(np.mean(s_mod - s_mean))
        delta_42 = float(np.mean(s_mod - s_42))
        delta_1337 = float(np.mean(s_mod - s_1337))
        consistent = bool(delta_42 > 0.0 and delta_1337 > 0.0)
        return {
            "model_mean_scores": s_mod,
            "model_aggregation": "single_seed",
            "m2_mean_scores": s_mean,
            "delta_vs_m2_mean": delta_mean,
            "delta_vs_m2_s42": delta_42,
            "delta_vs_m2_s1337": delta_1337,
            "both_seeds_positive": consistent,
        }

    s_mod_1337 = np.asarray(scores_model_s1337, dtype=float)
    s_mod = 0.5 * (s_mod_42 + s_mod_1337)
    delta_mean = float(np.mean(s_mod - s_mean))
    delta_42 = float(np.mean(s_mod - s_42))
    delta_1337 = float(np.mean(s_mod - s_1337))
    delta_seed_matched_s42 = float(np.mean(s_mod_42 - s_42))
    delta_seed_matched_s1337 = float(np.mean(s_mod_1337 - s_1337))
    delta_mod_s42_vs_m2_mean = float(np.mean(s_mod_42 - s_mean))
    delta_mod_s1337_vs_m2_mean = float(np.mean(s_mod_1337 - s_mean))
    consistent = bool(
        delta_42 > 0.0
        and delta_1337 > 0.0
        and delta_seed_matched_s42 > 0.0
        and delta_seed_matched_s1337 > 0.0
        and delta_mod_s42_vs_m2_mean > 0.0
        and delta_mod_s1337_vs_m2_mean > 0.0
    )
    return {
        "model_mean_scores": s_mod,
        "model_aggregation": "two_seed_mean_of_metrics",
        "m2_mean_scores": s_mean,
        "delta_vs_m2_mean": delta_mean,
        "delta_vs_m2_s42": delta_42,
        "delta_vs_m2_s1337": delta_1337,
        "delta_seed_matched_s42": delta_seed_matched_s42,
        "delta_seed_matched_s1337": delta_seed_matched_s1337,
        "delta_mod_s42_vs_m2_mean": delta_mod_s42_vs_m2_mean,
        "delta_mod_s1337_vs_m2_mean": delta_mod_s1337_vs_m2_mean,
        "both_seeds_positive": consistent,
    }


def evaluate_m3b_dual_anatomy_holm(
    cardio_p_value: float,
    cardio_both_seeds_positive: bool,
    pleural_p_value: float | None = None,
    pleural_both_seeds_positive: bool = True,
    alpha: float = 0.05,
) -> dict:
    """
    Within-M3b (H3) Holm-Bonferroni step-down across the 2 held-out anatomies:
      1. `Cardiomegaly` (n=181 boxes on internal_1500, central mediastinal silhouette, 2 seeds [42, 1337])
      2. `Pleural effusion` (n=62 boxes on internal_1500, lateral/basal costophrenic angles, 1 core seed [42])
    Testing the two held-out anatomies via Holm step-down (p_(1) < alpha/2, p_(2) < alpha) avoids
    an all-or-nothing IUT power penalty while strictly controlling within-family Type I error and
    distinguishing dual-anatomy transfer from an empirical anatomical boundary condition.
    """
    eff_p_cardio = float(cardio_p_value) if cardio_both_seeds_positive else 1.0
    if pleural_p_value is None:
        cardio_passed = bool(eff_p_cardio < alpha)
        return {
            "n_anatomies_tested": 1,
            "cardio_passed": cardio_passed,
            "pleural_passed": False,
            "any_anatomy_passed": cardio_passed,
            "both_anatomies_passed": False,
            "cardio_p_holm": float(min(1.0, eff_p_cardio)),
            "pleural_p_holm": None,
            "effective_h3_p_value": float(min(1.0, eff_p_cardio)),
            "effective_h3_seeds_positive": bool(cardio_both_seeds_positive),
            "anatomy_outcome_code": "Cardiomegaly_Single_Anatomy_Transfer" if cardio_passed else "No_HeldOut_Transfer",
        }

    eff_p_pleural = float(pleural_p_value) if pleural_both_seeds_positive else 1.0
    if eff_p_cardio <= eff_p_pleural:
        cardio_p_holm = float(min(1.0, 2.0 * eff_p_cardio))
        pleural_p_holm = float(min(1.0, max(cardio_p_holm, eff_p_pleural)))
        cardio_passed = bool(eff_p_cardio < (alpha / 2.0))
        pleural_passed = bool(cardio_passed and (eff_p_pleural < alpha))
    else:
        pleural_p_holm = float(min(1.0, 2.0 * eff_p_pleural))
        cardio_p_holm = float(min(1.0, max(pleural_p_holm, eff_p_cardio)))
        pleural_passed = bool(eff_p_pleural < (alpha / 2.0))
        cardio_passed = bool(pleural_passed and (eff_p_cardio < alpha))

    any_passed = bool(cardio_passed or pleural_passed)
    both_passed = bool(cardio_passed and pleural_passed)
    if both_passed:
        code = "Dual_Anatomy_Transfer"
    elif cardio_passed:
        code = "Cardiomegaly_Only_Boundary"
    elif pleural_passed:
        code = "Pleural_Effusion_Only_Transfer"
    else:
        code = "No_HeldOut_Transfer"

    effective_h3_p = float(min(cardio_p_holm, pleural_p_holm))
    return {
        "n_anatomies_tested": 2,
        "cardio_passed": cardio_passed,
        "pleural_passed": pleural_passed,
        "any_anatomy_passed": any_passed,
        "both_anatomies_passed": both_passed,
        "cardio_p_holm": cardio_p_holm,
        "pleural_p_holm": pleural_p_holm,
        "effective_h3_p_value": effective_h3_p,
        "effective_h3_seeds_positive": bool(
            (eff_p_cardio <= eff_p_pleural and cardio_both_seeds_positive)
            or (eff_p_pleural < eff_p_cardio and pleural_both_seeds_positive)
        ),
        "anatomy_outcome_code": code,
    }


def holm_stepdown_tier2_gate(
    tier1_h1_passed: bool,
    tier1_h2_passed: bool,
    p_h3: float,
    h3_both_seeds_positive: bool,
    p_h4: float,
    h4_both_seeds_positive: bool,
    alpha: float = 0.05,
    allow_tier2_under_quantified_auroc_tradeoff: bool = False,
) -> dict:
    """
    Two-Tier Gatekeeping + Holm Step-Down Decision Rule:
      - By default (`allow_tier2_under_quantified_auroc_tradeoff=False`), both H1 and H2 must pass
        in Tier 1 before Tier 2 ({H3, H4}) is tested.
      - Also records `auroc_preservation_status` (`"non_inferior_preserved"` if `tier1_h2_passed`
        else `"quantified_multitask_tradeoff"`) so that if H1 passes and a minor multi-task AUROC
        trade-off occurs (where power at true Delta_AUROC = -0.010 is ~58-72% under 2-seed M3), the
        localization generalization results can still be reported transparently in sensitivity analysis.
    """
    tier1_passed = bool(
        tier1_h1_passed and (tier1_h2_passed or allow_tier2_under_quantified_auroc_tradeoff)
    )
    auroc_status = "non_inferior_preserved" if tier1_h2_passed else "quantified_multitask_tradeoff"
    if not tier1_passed:
        return {
            "tier1_passed": False,
            "h3_passed": False,
            "h4_passed": False,
            "auroc_preservation_status": auroc_status,
            "outcome_code": "Outcome_C_Tier1_Failed",
        }

    eff_p_h3 = float(p_h3) if h3_both_seeds_positive else 1.0
    eff_p_h4 = float(p_h4) if h4_both_seeds_positive else 1.0

    if eff_p_h3 <= eff_p_h4:
        h3_passed = bool(eff_p_h3 < (alpha / 2.0))
        h4_passed = bool(h3_passed and (eff_p_h4 < alpha))
    else:
        h4_passed = bool(eff_p_h4 < (alpha / 2.0))
        h3_passed = bool(h4_passed and (eff_p_h3 < alpha))

    if h3_passed and h4_passed:
        outcome = "Outcome_A_Dual"
    elif h3_passed:
        outcome = "Outcome_A_Transfer"
    elif h4_passed:
        outcome = "Outcome_A_External"
    else:
        outcome = "Outcome_B_InDist_Only"

    return {
        "tier1_passed": True,
        "h3_passed": h3_passed,
        "h4_passed": h4_passed,
        "auroc_preservation_status": auroc_status,
        "outcome_code": outcome,
    }


def simulate_tier1_ni_gate_power(
    n_total: int = 1500,
    powered_pos_counts: Sequence[int] = (234, 181, 98, 80, 62, 49, 38, 33),
    exploratory_pos_counts: Sequence[int] = (21, 18, 15, 12, 6, 6),
    true_auroc: float = 0.85,
    paired_score_corr: float = 0.85,
    inter_class_corr: float = 0.25,
    true_delta_auroc: float = 0.0,
    ni_margin: float = -0.02,
    n_trials: int = 250,
    seed: int = 42,
    n_on_seeds: int = 2,
) -> dict[str, float]:
    """
    Monte Carlo power simulator for the Tier-1 H2 non-inferiority gate (`ci95_low > -0.02`)
    on `internal_1500` (N=1,500) using:
      1. The UNBIASED 2-seed M2 baseline: `0.5 * (AUROC_s42 + AUROC_s1337)` and, when
         `n_on_seeds=2` (default for 2-seed comparisons), the unbiased 2-seed estimator
         `0.5 * (AUROC_M3_s42 + AUROC_M3_s1337)` (never ensembling probabilities).
      2. Positive inter-class patient correlation (`inter_class_corr = 0.25`) across the 14
         pathologies on the same patient, accounting for cross-class covariance in macro-AUROC.
      3. Configurable `true_delta_auroc` (e.g. `0.000`, `-0.005`, `-0.010`) to quantify gate
         pass rates under both zero trade-off and realistic minor multi-task trade-offs.
    """
    if n_on_seeds not in (1, 2):
        raise ValueError(f"n_on_seeds must be 1 or 2, got {n_on_seeds}")
    rng = np.random.default_rng(seed)
    all_counts = list(powered_pos_counts) + list(exploratory_pos_counts)
    k_pow = len(powered_pos_counts)
    k_all = len(all_counts)

    mu_off = float(np.sqrt(2.0) * norm.ppf(true_auroc))
    mu_on = float(np.sqrt(2.0) * norm.ppf(np.clip(true_auroc + true_delta_auroc, 0.51, 0.99)))
    rho_seed = float(np.clip(paired_score_corr, 0.0, 0.999))
    rho_cls = float(np.clip(inter_class_corr, 0.0, 0.999))

    pow8_deltas = np.empty(n_trials, dtype=float)
    pow8_ses = np.empty(n_trials, dtype=float)
    all14_deltas = np.empty(n_trials, dtype=float)
    all14_ses = np.empty(n_trials, dtype=float)

    for t in range(n_trials):
        # Correlated patient-level disease liability across classes
        g_pat = rng.standard_normal((n_total, 1))
        z_cls = np.sqrt(rho_cls) * g_pat + np.sqrt(1.0 - rho_cls) * rng.standard_normal((n_total, k_all))
        y_mat = np.zeros((n_total, k_all), dtype=int)
        for c_idx, np_c in enumerate(all_counts):
            thresh = np.quantile(z_cls[:, c_idx], 1.0 - float(np_c) / float(n_total))
            y_mat[:, c_idx] = (z_cls[:, c_idx] >= thresh).astype(int)

        # Shared patient scan features + correlated seed noise across classes
        u_shared = rng.standard_normal((n_total, k_all))
        e_m3_42 = np.sqrt(rho_cls) * rng.standard_normal((n_total, 1)) + np.sqrt(1.0 - rho_cls) * rng.standard_normal((n_total, k_all))
        e_42 = np.sqrt(rho_cls) * rng.standard_normal((n_total, 1)) + np.sqrt(1.0 - rho_cls) * rng.standard_normal((n_total, k_all))
        e_1337 = np.sqrt(rho_cls) * rng.standard_normal((n_total, 1)) + np.sqrt(1.0 - rho_cls) * rng.standard_normal((n_total, k_all))

        s_m3_42 = np.sqrt(rho_seed) * u_shared + np.sqrt(1.0 - rho_seed) * e_m3_42 + y_mat * mu_on
        s_42 = np.sqrt(rho_seed) * u_shared + np.sqrt(1.0 - rho_seed) * e_42 + y_mat * mu_off
        s_1337 = np.sqrt(rho_seed) * u_shared + np.sqrt(1.0 - rho_seed) * e_1337 + y_mat * mu_off
        if n_on_seeds == 2:
            e_m3_1337 = np.sqrt(rho_cls) * rng.standard_normal((n_total, 1)) + np.sqrt(1.0 - rho_cls) * rng.standard_normal((n_total, k_all))
            s_m3_1337 = np.sqrt(rho_seed) * u_shared + np.sqrt(1.0 - rho_seed) * e_m3_1337 + y_mat * mu_on

        inf_mat = np.zeros((n_total, k_all), dtype=float)
        cls_deltas = np.zeros(k_all, dtype=float)
        for c_idx in range(k_all):
            yc = y_mat[:, c_idx]
            pos_idx = np.where(yc == 1)[0]
            neg_idx = np.where(yc == 0)[0]
            if n_on_seeds == 1:
                aucs, v10, v01 = _delong_structural_components(
                    yc, np.vstack([s_m3_42[:, c_idx], s_42[:, c_idx], s_1337[:, c_idx]])
                )
                d_c = float(aucs[0] - 0.5 * (aucs[1] + aucs[2]))
                d_v10 = v10[0] - 0.5 * (v10[1] + v10[2]) - d_c
                d_v01 = v01[0] - 0.5 * (v01[1] + v01[2]) - d_c
            else:
                aucs, v10, v01 = _delong_structural_components(
                    yc, np.vstack([s_m3_42[:, c_idx], s_m3_1337[:, c_idx], s_42[:, c_idx], s_1337[:, c_idx]])
                )
                d_c = float(0.5 * (aucs[0] + aucs[1]) - 0.5 * (aucs[2] + aucs[3]))
                d_v10 = 0.5 * (v10[0] + v10[1]) - 0.5 * (v10[2] + v10[3]) - d_c
                d_v01 = 0.5 * (v01[0] + v01[1]) - 0.5 * (v01[2] + v01[3]) - d_c
            cls_deltas[c_idx] = d_c
            inf_mat[pos_idx, c_idx] = d_v10 / max(len(pos_idx), 1)
            inf_mat[neg_idx, c_idx] = d_v01 / max(len(neg_idx), 1)

        pow8_deltas[t] = float(np.mean(cls_deltas[:k_pow]))
        p8_inf = inf_mat[:, :k_pow].mean(axis=1)
        pow8_ses[t] = float(np.sqrt(np.sum(p8_inf ** 2) * (n_total / max(n_total - 1, 1))))

        all14_deltas[t] = float(np.mean(cls_deltas))
        a14_inf = inf_mat.mean(axis=1)
        all14_ses[t] = float(np.sqrt(np.sum(a14_inf ** 2) * (n_total / max(n_total - 1, 1))))

    z_95 = float(norm.ppf(0.975))
    pow8_ci_low = pow8_deltas - z_95 * pow8_ses
    all14_ci_low = all14_deltas - z_95 * all14_ses

    return {
        "n_trials": int(n_trials),
        "n_on_seeds": int(n_on_seeds),
        "true_delta_auroc": float(true_delta_auroc),
        "inter_class_corr": float(rho_cls),
        "powered_8_mean_se": float(np.mean(pow8_ses)),
        "all_14_mean_se": float(np.mean(all14_ses)),
        "powered_8_pass_rate": float(np.mean(pow8_ci_low > ni_margin)),
        "all_14_pass_rate": float(np.mean(all14_ci_low > ni_margin)),
        "powered_8_analytic_power": float(norm.sf(z_95 - (true_delta_auroc - ni_margin) / np.mean(pow8_ses))),
        "all_14_analytic_power": float(norm.sf(z_95 - (true_delta_auroc - ni_margin) / np.mean(all14_ses))),
    }
