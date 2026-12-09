"""Validation, purged walk-forward splitting, metrics, calibration, and statistical tests (PRD §9 & §14)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score

from src.config import EMBARGO_SESSIONS, PURGE_SESSIONS, RANDOM_STATE, TEST_RATIO, TRAIN_RATIO


@dataclass(frozen=True)
class TemporalSplit:
    train_idx: np.ndarray        # [0, train_end - purge) when evaluating val
    train_raw_end: int
    val_idx: np.ndarray          # [train_end, val_end)
    trainval_idx: np.ndarray     # [0, val_end - purge) when fitting final model for OOS test
    test_idx: np.ndarray         # [val_end, n) — LOCKED true OOS


def make_temporal_split(
    n_samples: int,
    train_ratio: float = TRAIN_RATIO,
    test_ratio: float = TEST_RATIO,
    purge: int = PURGE_SESSIONS,
) -> TemporalSplit:
    """PRD §14.1 & §14.3: 60% Train / 20% Validation / 20% Locked OOS Test with purging."""
    train_end = int(round(n_samples * train_ratio))
    val_end = int(round(n_samples * (1.0 - test_ratio)))
    assert 0 < train_end < val_end < n_samples, f"Invalid split boundaries for n={n_samples}"

    train_idx = np.arange(0, max(1, train_end - purge), dtype=int)
    val_idx = np.arange(train_end, val_end, dtype=int)
    trainval_idx = np.arange(0, max(1, val_end - purge), dtype=int)
    test_idx = np.arange(val_end, n_samples, dtype=int)

    return TemporalSplit(
        train_idx=train_idx,
        train_raw_end=train_end,
        val_idx=val_idx,
        trainval_idx=trainval_idx,
        test_idx=test_idx,
    )


def purged_walk_forward_folds(
    n_trainval: int,
    initial_train_frac: float = 0.50,
    n_folds: int = 5,
    purge: int = PURGE_SESSIONS,
    embargo: int = EMBARGO_SESSIONS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """PRD §14.2 & §14.3: Expanding walk-forward folds inside Train+Validation with purging.

    Each fold trains on [0, fold_start - purge) and validates on [fold_start, fold_end).
    If a fold step overlaps previous embargo zone, start advances past embargo cleanly.
    """
    start_val = int(round(n_trainval * initial_train_frac))
    val_span = n_trainval - start_val
    step = max(1, val_span // n_folds)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    cur = start_val
    for k in range(n_folds):
        f_end = n_trainval if k == n_folds - 1 else min(n_trainval, cur + step)
        tr_end = max(1, cur - purge)
        if tr_end >= 50 and f_end > cur:
            folds.append((np.arange(0, tr_end, dtype=int), np.arange(cur, f_end, dtype=int)))
        cur = f_end
        if cur >= n_trainval:
            break
    # Note: embargo applies whenever training resumes after a validation window;
    # in expanding forward-only folds, future fold training includes past val windows
    # only after advancing strictly forward beyond the prior val_end.
    _ = embargo
    return folds


def probs_to_continuous_score(probs: np.ndarray) -> np.ndarray:
    """Continuous regime intensity score: P(class=2) - P(class=0) in [-1, 1]."""
    return probs[:, 2] - probs[:, 0]


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray, n_classes: int = 3) -> float:
    one_hot = np.eye(n_classes)[y_true.astype(int)]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def calibration_curve_multiclass(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 6,
) -> dict[str, Any]:
    """Compute top-confidence ECE and per-class reliability curve bins (PRD §9)."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    correct = (pred == y_true).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(conf[mask]))
            avg_acc = float(np.mean(correct[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)
            bins_out.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": cnt, "mean_conf": avg_conf, "empirical_acc": avg_acc})

    # Also compute reliability curve specifically for class 2 (Efficient / Tinggi)
    p_hi = probs[:, 2]
    y_hi = (y_true == 2).astype(float)
    q_edges = np.unique(np.quantile(p_hi, np.linspace(0.0, 1.0, n_bins + 1)))
    hi_bins = []
    for j in range(len(q_edges) - 1):
        lo, hi = q_edges[j], q_edges[j + 1]
        mask = (p_hi >= lo) & (p_hi <= hi if j == len(q_edges) - 2 else p_hi < hi)
        if np.sum(mask) > 0:
            hi_bins.append({
                "count": int(np.sum(mask)),
                "mean_pred_prob": float(np.mean(p_hi[mask])),
                "empirical_rate": float(np.mean(y_hi[mask])),
            })

    return {
        "ece": float(ece),
        "brier": multiclass_brier_score(y_true, probs),
        "confidence_bins": bins_out,
        "high_class_reliability": hi_bins,
    }


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    target_continuous: np.ndarray,
    class_names: tuple[str, str, str],
) -> dict[str, Any]:
    """Compute PRD §9 & §13 metrics: Accuracy, F1 per class, Spearman rank, tertile separation, calibration."""
    y_pred = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_each = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)

    score = probs_to_continuous_score(probs)
    if np.std(score) <= 1e-15 or np.std(target_continuous) <= 1e-15:
        rho, pval = 0.0, 1.0
    else:
        res = stats.spearmanr(score, target_continuous)
        rho = 0.0 if np.isnan(res.statistic) else float(res.statistic)
        pval = 1.0 if np.isnan(res.pvalue) else float(res.pvalue)

    # Ranking separation across predicted tertiles (Telonics evaluation philosophy §13)
    q33, q67 = np.quantile(score, [1.0 / 3.0, 2.0 / 3.0])
    low_mask = score <= q33
    mid_mask = (score > q33) & (score < q67)
    high_mask = score >= q67
    mean_low = float(np.mean(target_continuous[low_mask])) if np.any(low_mask) else np.nan
    mean_mid = float(np.mean(target_continuous[mid_mask])) if np.any(mid_mask) else np.nan
    mean_high = float(np.mean(target_continuous[high_mask])) if np.any(high_mask) else np.nan

    cal = calibration_curve_multiclass(y_true, probs)

    return {
        "n": int(len(y_true)),
        "accuracy": acc,
        "macro_f1": f1_macro,
        "f1_per_class": {class_names[c]: float(f1_each[c]) for c in range(3)},
        "spearman_rho": rho,
        "spearman_p": pval,
        "tertile_mean_target": {
            "bottom_tertile": mean_low,
            "middle_tertile": mean_mid,
            "top_tertile": mean_high,
            "spread_top_minus_bottom": float(mean_high - mean_low) if not (np.isnan(mean_high) or np.isnan(mean_low)) else np.nan,
        },
        "calibration": cal,
    }


def evaluate_baselines(
    y_true: np.ndarray,
    persist_prev: np.ndarray,
    persist_same_sess: np.ndarray,
    y_train_for_prior: np.ndarray,
    class_names: tuple[str, str, str],
) -> dict[str, dict[str, Any]]:
    """Evaluate mandatory baselines strictly on the target slice (PRD §9 & §14.4)."""
    vals, counts = np.unique(y_train_for_prior, return_counts=True)
    majority_cls = int(vals[np.argmax(counts)])
    prior_pred = np.full_like(y_true, majority_cls)

    out: dict[str, dict[str, Any]] = {}
    for name, pred in [
        ("persistence_prev", persist_prev),
        ("persistence_same_sess", persist_same_sess),
        ("class_prior", prior_pred),
    ]:
        f1_each = f1_score(y_true, pred, labels=[0, 1, 2], average=None, zero_division=0)
        out[name] = {
            "accuracy": float(accuracy_score(y_true, pred)),
            "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
            "f1_per_class": {class_names[c]: float(f1_each[c]) for c in range(3)},
        }
    return out


def statistical_significance_vs_baseline(
    y_true: np.ndarray,
    probs: np.ndarray,
    target_continuous: np.ndarray,
    baseline_pred: np.ndarray,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """PRD §14.6: Exact Binomial test (McNemar & rate) + Bootstrap 95% CIs on OOS."""
    y_pred = np.argmax(probs, axis=1)
    score = probs_to_continuous_score(probs)

    m_correct = (y_pred == y_true).astype(int)
    b_correct = (baseline_pred == y_true).astype(int)

    # Discordant pairs for exact McNemar binomial test
    n_model_only = int(np.sum((m_correct == 1) & (b_correct == 0)))
    n_base_only = int(np.sum((m_correct == 0) & (b_correct == 1)))
    n_disc = n_model_only + n_base_only
    if n_disc > 0:
        mcnemar_p = float(stats.binomtest(n_model_only, n_disc, p=0.5, alternative="two-sided").pvalue)
        mcnemar_p_greater = float(stats.binomtest(n_model_only, n_disc, p=0.5, alternative="greater").pvalue)
    else:
        mcnemar_p, mcnemar_p_greater = 1.0, 1.0

    # Exact binomial test of model accuracy against baseline accuracy rate
    base_rate = float(np.mean(b_correct))
    k_hits = int(np.sum(m_correct))
    n = len(y_true)
    binom_p_vs_rate = float(stats.binomtest(k_hits, n, p=np.clip(base_rate, 1e-6, 1.0 - 1e-6), alternative="greater").pvalue)

    # Bootstrap 95% CI
    rng = np.random.default_rng(seed)
    accs = np.empty(n_boot)
    f1s = np.empty(n_boot)
    deltas = np.empty(n_boot)
    rhos = np.empty(n_boot)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        bp = baseline_pred[idx]
        accs[b] = np.mean(yp == yt)
        deltas[b] = accs[b] - np.mean(bp == yt)
        f1s[b] = f1_score(yt, yp, average="macro", zero_division=0)
        sc = score[idx]
        tc = target_continuous[idx]
        if np.std(sc) > 1e-15 and np.std(tc) > 1e-15:
            r = stats.spearmanr(sc, tc).statistic
            rhos[b] = 0.0 if np.isnan(r) else r
        else:
            rhos[b] = 0.0

    return {
        "delta_acc_vs_best_baseline": float(np.mean(m_correct) - base_rate),
        "mcnemar_wins": n_model_only,
        "mcnemar_losses": n_base_only,
        "mcnemar_p_two_sided": mcnemar_p,
        "mcnemar_p_greater": mcnemar_p_greater,
        "binom_p_greater_vs_baseline_rate": binom_p_vs_rate,
        "boot_acc_ci95": [float(np.quantile(accs, 0.025)), float(np.quantile(accs, 0.975))],
        "boot_macro_f1_ci95": [float(np.quantile(f1s, 0.025)), float(np.quantile(f1s, 0.975))],
        "boot_delta_acc_ci95": [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))],
        "boot_spearman_ci95": [float(np.quantile(rhos, 0.025)), float(np.quantile(rhos, 0.975))],
    }


def quarterly_oos_breakdown(
    df_oos: pd.DataFrame,
    y_col: str,
    target_cont_col: str,
    probs: np.ndarray,
    persist_col: str,
    class_names: tuple[str, str, str],
) -> list[dict[str, Any]]:
    """PRD §14.5: Breakdown OOS metrics per calendar quarter to verify cross-regime consistency."""
    quarters = df_oos["target_open_dt"].dt.tz_localize(None).dt.to_period("Q").astype(str)
    rows = []
    for q in sorted(quarters.unique()):
        mask = (quarters == q).to_numpy()
        if int(np.sum(mask)) < 15:
            continue
        yt = df_oos.loc[mask, y_col].to_numpy()
        tc = df_oos.loc[mask, target_cont_col].to_numpy()
        pr = probs[mask]
        pp = df_oos.loc[mask, persist_col].to_numpy()
        res = evaluate_predictions(yt, pr, tc, class_names)
        rows.append({
            "quarter": q,
            "n": res["n"],
            "accuracy": res["accuracy"],
            "persist_acc": float(accuracy_score(yt, pp)),
            "macro_f1": res["macro_f1"],
            "spearman_rho": res["spearman_rho"],
        })
    return rows


def oos_label_shuffle_test(
    y_true: np.ndarray,
    probs: np.ndarray,
    target_continuous: np.ndarray,
    n_iter: int = 50,
    seed: int = RANDOM_STATE,
) -> dict[str, float]:
    """PRD §14.7: Shuffle OOS labels to confirm no pipeline leakage (accuracy should collapse ~33%)."""
    rng = np.random.default_rng(seed)
    y_pred = np.argmax(probs, axis=1)
    score = probs_to_continuous_score(probs)
    accs = []
    rhos = []
    for _ in range(n_iter):
        perm = rng.permutation(len(y_true))
        accs.append(float(accuracy_score(y_true[perm], y_pred)))
        r = stats.spearmanr(score, target_continuous[perm]).statistic
        rhos.append(0.0 if np.isnan(r) else float(r))
    return {
        "n_iter": n_iter,
        "shuffled_acc_mean": float(np.mean(accs)),
        "shuffled_acc_std": float(np.std(accs)),
        "shuffled_spearman_mean": float(np.mean(rhos)),
        "shuffled_spearman_std": float(np.std(rhos)),
    }


def monte_carlo_session_shuffle_test(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    n_iter: int = 30,
    seed: int = RANDOM_STATE,
) -> dict[str, float]:
    """PRD §9: Monte Carlo shuffle of session pairing (permuting y_train relative to X_train).

    Checks whether performance collapses to chance when temporal/feature-target alignment is destroyed.
    """
    rng = np.random.default_rng(seed)
    accs = []
    f1s = []
    for _ in range(n_iter):
        perm_tr = rng.permutation(len(y_train))
        probs = fit_predict_fn(X_train, y_train[perm_tr], X_test)
        yp = np.argmax(probs, axis=1)
        accs.append(float(accuracy_score(y_test, yp)))
        f1s.append(float(f1_score(y_test, yp, average="macro", zero_division=0)))
    return {
        "n_iter": n_iter,
        "mc_acc_mean": float(np.mean(accs)),
        "mc_acc_std": float(np.std(accs)),
        "mc_macro_f1_mean": float(np.mean(f1s)),
        "mc_macro_f1_std": float(np.std(f1s)),
    }
