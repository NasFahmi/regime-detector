"""Dedicated BTCUSDT Regime Model Training: OHLCV (21f) vs Futures Extended (30f: Funding + OI + Taker)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.btc_futures import BTC_ALL_FEATURE_COLUMNS, BTC_FUTURES_EXTRA_COLUMNS, build_futures_dataset
from src.config import (
    ARTIFACTS_DIR,
    CHARTS_DIR,
    DEFAULT_BAR_TF,
    EFFICIENCY_CLASSES,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    REPORTS_DIR,
    VOLATILITY_CLASSES,
)
from src.models import (
    _composite_val_score,
    _walk_forward_oof_probs,
    benchmark_tree_models,
    cross_session_generalization_check,
    make_gbt,
    make_logreg_l1,
    make_logreg_l2,
    make_random_forest,
    tune_and_select_logreg,
)
from src.validation import (
    evaluate_baselines,
    evaluate_predictions,
    make_temporal_split,
    monte_carlo_session_shuffle_test,
    oos_label_shuffle_test,
    purged_walk_forward_folds,
    quarterly_oos_breakdown,
    statistical_significance_vs_baseline,
)


def _analyze_feature_set(
    df_tv: pd.DataFrame,
    feature_cols: list[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y_col: str,
    target_cont_col: str,
    class_names: tuple[str, str, str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    best_C: float,
) -> dict[str, Any]:
    X_all = df_tv[feature_cols].to_numpy(dtype=np.float64)
    y_all = df_tv[y_col].to_numpy(dtype=int)

    l2 = make_logreg_l2(C=best_C)
    l2.fit(X_all[train_idx], y_all[train_idx])
    l2_imp = np.mean(np.abs(l2.named_steps["clf"].coef_), axis=0)

    l1 = make_logreg_l1(C=min(0.15, max(0.03, best_C)))
    l1.fit(X_all[train_idx], y_all[train_idx])
    l1_imp = np.mean(np.abs(l1.named_steps["clf"].coef_), axis=0)
    l1_kept = [feature_cols[i] for i, v in enumerate(l1_imp) if v >= 1e-4]
    l1_zeroed = [feature_cols[i] for i, v in enumerate(l1_imp) if v < 1e-4]

    perm = permutation_importance(
        l2,
        X_all[val_idx],
        y_all[val_idx],
        n_repeats=10,
        scoring="f1_macro",
        random_state=RANDOM_STATE,
    )
    perm_imp = perm.importances_mean

    l2_norm = l2_imp / (np.max(l2_imp) + 1e-12)
    perm_pos = np.maximum(0.0, perm_imp)
    perm_norm = perm_pos / (np.max(perm_pos) + 1e-12) if np.max(perm_pos) > 0 else np.zeros_like(perm_pos)
    combined = 0.6 * l2_norm + 0.4 * perm_norm

    ranking = []
    for i, col in enumerate(feature_cols):
        ranking.append(
            {
                "feature": col,
                "is_futures_extra": col in BTC_FUTURES_EXTRA_COLUMNS,
                "l2_coef_abs_mean": float(l2_imp[i]),
                "l1_coef_abs_mean": float(l1_imp[i]),
                "l1_zeroed": bool(l1_imp[i] < 1e-4),
                "perm_f1_mean": float(perm_imp[i]),
                "combined_score": float(combined[i]),
            }
        )
    ranking.sort(key=lambda r: r["combined_score"], reverse=True)
    ordered = [r["feature"] for r in ranking]

    # Evaluate trimmed subsets strictly on WF Train+Val
    cand_ks = [k for k in (8, 12, 16, 20, len(feature_cols)) if k <= len(feature_cols)]
    best_sub = list(feature_cols)
    best_sub_C = best_C
    best_sub_sc = -1e9
    best_sub_m = None
    for k in cand_ks:
        sub_cols = ordered[:k]
        res = tune_and_select_logreg(df_tv, sub_cols, y_col, target_cont_col, class_names, folds)
        sc = _composite_val_score(res["wf_metrics"])
        if sc > best_sub_sc:
            best_sub_sc = sc
            best_sub = sub_cols
            best_sub_C = res["best_C"]
            best_sub_m = res["wf_metrics"]

    # Also test exact L1-kept subset (PRD §15)
    l1_res = None
    if len(l1_kept) >= 4:
        l1_res = tune_and_select_logreg(df_tv, l1_kept, y_col, target_cont_col, class_names, folds)

    return {
        "feature_ranking": ranking,
        "l1_kept_features": l1_kept,
        "l1_zeroed_features": l1_zeroed,
        "l1_kept_res": l1_res,
        "selected_features": best_sub,
        "selected_C": best_sub_C,
        "selected_wf_metrics": best_sub_m,
    }


def run_btc_target_experiment(df_clean: pd.DataFrame, target_kind: str, symbol: str = "BTCUSDT") -> dict[str, Any]:
    if target_kind == "efficiency":
        y_col, tc_col = "y_eff", "target_er"
        p_prev, p_same = "persist_prev_eff", "persist_same_sess_eff"
        class_names = EFFICIENCY_CLASSES
    else:
        y_col, tc_col = "y_vol", "target_rv"
        p_prev, p_same = "persist_prev_vol", "persist_same_sess_vol"
        class_names = VOLATILITY_CLASSES

    split = make_temporal_split(len(df_clean))
    df_tv = df_clean.iloc[: split.test_idx[0]].reset_index(drop=True)
    df_oos = df_clean.iloc[split.test_idx].reset_index(drop=True)
    folds = purged_walk_forward_folds(len(df_tv), initial_train_frac=0.50, n_folds=5)

    # --- Track A: OHLCV only (21 cols) ---
    base_a = tune_and_select_logreg(df_tv, FEATURE_COLUMNS, y_col, tc_col, class_names, folds)
    feat_a = _analyze_feature_set(df_tv, FEATURE_COLUMNS, split.train_idx, split.val_idx, y_col, tc_col, class_names, folds, base_a["best_C"])
    tree_a = benchmark_tree_models(df_tv, feat_a["selected_features"], y_col, tc_col, class_names, folds)

    # --- Track B: OHLCV + BTC Futures (30 cols: Funding + OI + Taker) ---
    base_b = tune_and_select_logreg(df_tv, BTC_ALL_FEATURE_COLUMNS, y_col, tc_col, class_names, folds)
    feat_b = _analyze_feature_set(df_tv, BTC_ALL_FEATURE_COLUMNS, split.train_idx, split.val_idx, y_col, tc_col, class_names, folds, base_b["best_C"])
    tree_b = benchmark_tree_models(df_tv, feat_b["selected_features"], y_col, tc_col, class_names, folds)

    cross_sess = cross_session_generalization_check(df_tv, split.train_idx, split.val_idx, y_col, tc_col, class_names, base_a["best_C"])

    # Register all candidate models (selected strictly via Walk-Forward Train+Val!)
    candidates: dict[str, dict[str, Any]] = {
        "ohlcv_logreg_full": {
            "track": "OHLCV",
            "features": list(FEATURE_COLUMNS),
            "wf_metrics": base_a["wf_metrics"],
            "score": _composite_val_score(base_a["wf_metrics"]),
            "builder": lambda c=base_a["best_C"]: make_logreg_l2(C=c),
        },
        "ohlcv_logreg_trimmed": {
            "track": "OHLCV",
            "features": list(feat_a["selected_features"]),
            "wf_metrics": feat_a["selected_wf_metrics"],
            "score": _composite_val_score(feat_a["selected_wf_metrics"]),
            "builder": lambda c=feat_a["selected_C"]: make_logreg_l2(C=c),
        },
        "ohlcv_rf": {
            "track": "OHLCV",
            "features": list(feat_a["selected_features"]),
            "wf_metrics": tree_a["random_forest"]["wf_metrics"],
            "score": tree_a["random_forest"]["score"],
            "builder": lambda p=tree_a["random_forest"]["params"]: make_random_forest(**p),
        },
        "ohlcv_gbt": {
            "track": "OHLCV",
            "features": list(feat_a["selected_features"]),
            "wf_metrics": tree_a["gbt"]["wf_metrics"],
            "score": tree_a["gbt"]["score"],
            "builder": lambda p=tree_a["gbt"]["params"]: make_gbt(**p),
        },
        "futures_logreg_full": {
            "track": "OHLCV+Futures",
            "features": list(BTC_ALL_FEATURE_COLUMNS),
            "wf_metrics": base_b["wf_metrics"],
            "score": _composite_val_score(base_b["wf_metrics"]),
            "builder": lambda c=base_b["best_C"]: make_logreg_l2(C=c),
        },
        "futures_logreg_trimmed": {
            "track": "OHLCV+Futures",
            "features": list(feat_b["selected_features"]),
            "wf_metrics": feat_b["selected_wf_metrics"],
            "score": _composite_val_score(feat_b["selected_wf_metrics"]),
            "builder": lambda c=feat_b["selected_C"]: make_logreg_l2(C=c),
        },
        "futures_rf": {
            "track": "OHLCV+Futures",
            "features": list(feat_b["selected_features"]),
            "wf_metrics": tree_b["random_forest"]["wf_metrics"],
            "score": tree_b["random_forest"]["score"],
            "builder": lambda p=tree_b["random_forest"]["params"]: make_random_forest(**p),
        },
        "futures_gbt": {
            "track": "OHLCV+Futures",
            "features": list(feat_b["selected_features"]),
            "wf_metrics": tree_b["gbt"]["wf_metrics"],
            "score": tree_b["gbt"]["score"],
            "builder": lambda p=tree_b["gbt"]["params"]: make_gbt(**p),
        },
    }

    if feat_b["l1_kept_res"] is not None:
        candidates["futures_logreg_l1_pruned"] = {
            "track": "OHLCV+Futures",
            "features": list(feat_b["l1_kept_features"]),
            "wf_metrics": feat_b["l1_kept_res"]["wf_metrics"],
            "score": _composite_val_score(feat_b["l1_kept_res"]["wf_metrics"]),
            "builder": lambda c=feat_b["l1_kept_res"]["best_C"]: make_logreg_l2(C=c),
        }

    winner_name = max(candidates.keys(), key=lambda k: candidates[k]["score"])
    best_ohlcv_name = max([k for k, v in candidates.items() if v["track"] == "OHLCV"], key=lambda k: candidates[k]["score"])
    best_fut_name = max([k for k, v in candidates.items() if v["track"] == "OHLCV+Futures"], key=lambda k: candidates[k]["score"])

    # =========================================================================
    # LOCKED TRUE OOS EVALUATION (§14.1) — OPENED ONCE
    # =========================================================================
    df_fit = df_clean.iloc[split.trainval_idx]
    y_fit = df_fit[y_col].to_numpy(dtype=int)
    y_oos = df_oos[y_col].to_numpy(dtype=int)
    tc_oos = df_oos[tc_col].to_numpy(dtype=np.float64)

    oos_baselines = evaluate_baselines(
        y_true=y_oos,
        persist_prev=df_oos[p_prev].to_numpy(dtype=int),
        persist_same_sess=df_oos[p_same].to_numpy(dtype=int),
        y_train_for_prior=y_fit,
        class_names=class_names,
    )
    best_base_name = max(oos_baselines.keys(), key=lambda k: oos_baselines[k]["accuracy"])
    if best_base_name == "persistence_prev":
        best_base_pred = df_oos[p_prev].to_numpy(dtype=int)
    elif best_base_name == "persistence_same_sess":
        best_base_pred = df_oos[p_same].to_numpy(dtype=int)
    else:
        vals, counts = np.unique(y_fit, return_counts=True)
        best_base_pred = np.full_like(y_oos, int(vals[np.argmax(counts)]))

    oos_models: dict[str, Any] = {}
    fitted: dict[str, tuple[Any, list[str], np.ndarray]] = {}
    for m_name, spec in candidates.items():
        cols = spec["features"]
        model = spec["builder"]()
        model.fit(df_fit[cols].to_numpy(dtype=np.float64), y_fit)
        probs = model.predict_proba(df_oos[cols].to_numpy(dtype=np.float64))
        oos_models[m_name] = {
            "track": spec["track"],
            "n_features": len(cols),
            "wf_val_acc": spec["wf_metrics"]["accuracy"],
            "wf_val_spearman": spec["wf_metrics"]["spearman_rho"],
            "metrics": evaluate_predictions(y_oos, probs, tc_oos, class_names),
            "significance_vs_best_baseline": statistical_significance_vs_baseline(y_oos, probs, tc_oos, best_base_pred),
        }
        fitted[m_name] = (model, cols, probs)

    win_model, win_cols, win_probs = fitted[winner_name]
    quarterly = quarterly_oos_breakdown(df_oos, y_col, tc_col, win_probs, p_same, class_names)
    shuffle_oos = oos_label_shuffle_test(y_oos, win_probs, tc_oos, n_iter=50)

    def _mc_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
        m = candidates[winner_name]["builder"]()
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)

    mc_shuffle = monte_carlo_session_shuffle_test(
        df_fit[win_cols].to_numpy(dtype=np.float64),
        y_fit,
        df_oos[win_cols].to_numpy(dtype=np.float64),
        y_oos,
        _mc_fit_predict,
        n_iter=20,
    )

    # Save locked symbol artifact
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    art_path = ARTIFACTS_DIR / f"{symbol.lower()}_{target_kind}_model.joblib"
    joblib.dump(
        {
            "symbol": symbol,
            "target_kind": target_kind,
            "class_names": class_names,
            "winner_name": winner_name,
            "winner_track": candidates[winner_name]["track"],
            "winner_model": win_model,
            "winner_features": win_cols,
            "requires_futures_features": any(c in BTC_FUTURES_EXTRA_COLUMNS for c in win_cols),
            "baseline_logreg_model": fitted["ohlcv_logreg_full"][0],
            "baseline_logreg_features": list(FEATURE_COLUMNS),
            "oos_start_dt": str(df_oos["target_open_dt"].iloc[0]),
            "oos_end_dt": str(df_oos["target_open_dt"].iloc[-1]),
        },
        art_path,
    )

    return {
        "symbol": symbol,
        "target_kind": target_kind,
        "split_info": {
            "n_total": int(len(df_clean)),
            "n_train_purged": int(len(split.train_idx)),
            "n_val": int(len(split.val_idx)),
            "n_trainval_purged": int(len(split.trainval_idx)),
            "n_oos": int(len(split.test_idx)),
            "train_start": str(df_clean["target_open_dt"].iloc[0]),
            "oos_start": str(df_oos["target_open_dt"].iloc[0]),
            "oos_end": str(df_oos["target_open_dt"].iloc[-1]),
        },
        "selected_winner_from_val": winner_name,
        "best_ohlcv_from_val": best_ohlcv_name,
        "best_futures_from_val": best_fut_name,
        "winner_features": win_cols,
        "futures_feature_ranking": feat_b["feature_ranking"],
        "futures_l1_zeroed": feat_b["l1_zeroed_features"],
        "cross_session_transfer_val": cross_sess,
        "oos_locked": {
            "best_baseline_name": best_base_name,
            "baselines": oos_baselines,
            "models": oos_models,
            "winner_quarterly_breakdown": quarterly,
            "winner_label_shuffle_test": shuffle_oos,
            "winner_monte_carlo_shuffle": mc_shuffle,
        },
        "artifact_path": str(art_path),
    }


def plot_btc_diagnostics(eff_res: dict[str, Any], vol_res: dict[str, Any], out_path: Path, symbol: str = "BTCUSDT") -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))

    for row_i, (title, res, y_label) in enumerate(
        [
            (f"{symbol} Model A — Efficiency (Locked OOS)", eff_res, "Realized ER"),
            (f"{symbol} Model B — Volatility (Locked OOS)", vol_res, "Realized Vol"),
        ]
    ):
        win = res["selected_winner_from_val"]
        oos_m = res["oos_locked"]["models"][win]["metrics"]

        # 1. Reliability curve
        ax0 = axes[row_i, 0]
        hi_bins = oos_m["calibration"]["high_class_reliability"]
        ax0.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
        ax0.plot(
            [b["mean_pred_prob"] for b in hi_bins],
            [b["empirical_rate"] for b in hi_bins],
            "o-",
            color="#2563eb",
            linewidth=2,
            label=f"{win} (ECE={oos_m['calibration']['ece']:.3f})",
        )
        ax0.set_title(f"{title}\nReliability Curve (Top Class)")
        ax0.set_xlabel("Predicted Probability")
        ax0.set_ylabel("Empirical Rate")
        ax0.set_xlim(0, 1)
        ax0.set_ylim(0, 1)
        ax0.legend(fontsize=8)
        ax0.grid(alpha=0.3)

        # 2. Tertile separation
        ax1 = axes[row_i, 1]
        ts = oos_m["tertile_mean_target"]
        vals = [ts["bottom_tertile"], ts["middle_tertile"], ts["top_tertile"]]
        bars = ax1.bar(["Bottom 33%", "Middle 33%", "Top 33%"], vals, color=["#ef4444", "#94a3b8", "#10b981"])
        ax1.set_title(f"Ranking Separation (Spearman ρ={oos_m['spearman_rho']:+.3f}, p={oos_m['spearman_p']:.2g})")
        ax1.set_ylabel(y_label)
        ax1.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

        # 3. Top-12 Features (highlighting Futures extras in amber!)
        ax2 = axes[row_i, 2]
        rk = res["futures_feature_ranking"][:12][::-1]
        cols_bar = ["#f59e0b" if r["is_futures_extra"] else "#4f46e5" for r in rk]
        ax2.barh([r["feature"] for r in rk], [r["l2_coef_abs_mean"] for r in rk], color=cols_bar)
        ax2.set_title("Top-12 Features (Amber = Futures Positioning)")
        ax2.set_xlabel("Mean |Standardized L2 Coef|")
        ax2.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_btc_report(eff_res: dict[str, Any], vol_res: dict[str, Any], out_path: Path, symbol: str = "BTCUSDT") -> None:
    lines: list[str] = []
    lines.append(f"# Laporan Training Khusus `{symbol}` (OHLCV vs Futures Positioning — PRD §14 & §15)")
    lines.append("")
    sp = eff_res["split_info"]
    lines.append(f"- **Sampel aligned (OHLCV + Funding Rate + 5m Open Interest + Taker Flow):** `{sp['n_total']:,}` sesi berlabel (`{sp['train_start'][:10]}` → `{sp['oos_end'][:10]}`)")
    lines.append(f"- **Split 3 bagian (§14):** `Train={sp['n_train_purged']:,}` | `Val={sp['n_val']:,}` | `Locked OOS={sp['n_oos']:,}` (`{sp['oos_start'][:10]}` → `{sp['oos_end'][:10]}`)")
    lines.append("- **Fitur tambahan Futures (9 fitur, zero-lookahead `< target_open`):** `funding_last`, `funding_abs`, `funding_zscore_30d`, `oi_change_pct`, `oi_change_abs_pct`, `oi_24h_change_pct`, `oi_zscore_30d`, `ls_ratio_imbalance`, `taker_imbalance_abs`.")
    lines.append("")

    for label, res in [(f"Model A — Efficiency (`{symbol}`)", eff_res), (f"Model B — Volatility (`{symbol}`)", vol_res)]:
        win = res["selected_winner_from_val"]
        oos = res["oos_locked"]
        bb = oos["best_baseline_name"]
        lines.append(f"## {label}")
        lines.append("")
        lines.append(f"- **Pemenang Walk-Forward Validation:** `{win}` (`{oos['models'][win]['track']}`, `{oos['models'][win]['n_features']}` fitur)")
        lines.append(f"- **Best OHLCV-only (Val):** `{res['best_ohlcv_from_val']}` | **Best OHLCV+Futures (Val):** `{res['best_futures_from_val']}`")
        lines.append("")
        lines.append("| Model / Baseline | Track | Fitur | OOS Acc | Macro F1 | Spearman ρ (p-val) | Tertile Spread | ECE | ΔAcc vs Base (p McNemar) |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for bname, bm in oos["baselines"].items():
            tag = " *(best base)*" if bname == bb else ""
            lines.append(f"| Baseline: `{bname}`{tag} | — | — | {bm['accuracy']:.4f} | {bm['macro_f1']:.4f} | — | — | — | — |")

        for mname, mm in oos["models"].items():
            mt = mm["metrics"]
            sg = mm["significance_vs_best_baseline"]
            star = " **★**" if mname == win else ""
            lines.append(
                f"| `{mname}`{star} | {mm['track']} | {mm['n_features']} | **{mt['accuracy']:.4f}** | {mt['macro_f1']:.4f} "
                f"| **{mt['spearman_rho']:+.4f}** ({mt['spearman_p']:.3g}) "
                f"| {mt['tertile_mean_target']['spread_top_minus_bottom']:+.5f} "
                f"| {mt['calibration']['ece']:.4f} "
                f"| {sg['delta_acc_vs_best_baseline']:+.4f} (p={sg['mcnemar_p_greater']:.3g}) |"
            )
        lines.append("")

        wsig = oos["models"][win]["significance_vs_best_baseline"]
        shuf = oos["winner_label_shuffle_test"]
        mc = oos["winner_monte_carlo_shuffle"]
        lines.append("### Uji Signifikansi, Leakage & Robustness Winner OOS")
        lines.append("")
        lines.append(f"- **Bootstrap 95% CI Accuracy:** `[{wsig['boot_acc_ci95'][0]:.4f}, {wsig['boot_acc_ci95'][1]:.4f}]` | **Spearman ρ CI:** `[{wsig['boot_spearman_ci95'][0]:+.4f}, {wsig['boot_spearman_ci95'][1]:+.4f}]`")
        lines.append(f"- **OOS Label Shuffle (50 iter):** Acc = `{shuf['shuffled_acc_mean']:.4f} ± {shuf['shuffled_acc_std']:.4f}`, Spearman = `{shuf['shuffled_spearman_mean']:+.4f}`")
        lines.append(f"- **Monte Carlo Session Shuffle (20 iter):** Acc = `{mc['mc_acc_mean']:.4f} ± {mc['mc_acc_std']:.4f}`")
        lines.append("")

        lines.append("### Breakdown OOS per Kuartal (§14.5)")
        lines.append("")
        lines.append("| Kuartal | N | Model Acc | Persist Acc | Macro F1 | Spearman ρ |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for q in oos["winner_quarterly_breakdown"]:
            lines.append(f"| {q['quarter']} | {q['n']} | {q['accuracy']:.4f} | {q['persist_acc']:.4f} | {q['macro_f1']:.4f} | {q['spearman_rho']:+.4f} |")
        lines.append("")

        lines.append("### Top-10 Fitur (OHLCV + Futures Positioning)")
        lines.append("")
        lines.append("| Fitur | Tipe | Mean |L2 Coef| | L1 Zeroed? | Perm F1 |")
        lines.append("| :--- | :--- | ---: | :---: | ---: |")
        for r in res["futures_feature_ranking"][:10]:
            tp = "Futures" if r["is_futures_extra"] else "OHLCV"
            z = "Ya" if r["l1_zeroed"] else "Tidak"
            lines.append(f"| `{r['feature']}` | {tp} | {r['l2_coef_abs_mean']:.4f} | {z} | {r['perm_f1_mean']:+.4f} |")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Train perpetual futures Regime Model (OHLCV vs OHLCV+Futures).")
    parser.add_argument("--symbol", default="BTCUSDT", help="Symbol (default: BTCUSDT)")
    args = parser.parse_args()
    sym = args.symbol.upper()
    slug = sym.lower()

    print(f"[1/3] Building aligned {sym} OHLCV + Funding + OI + Taker dataset...")
    df_pair = build_futures_dataset(sym, timeframe=DEFAULT_BAR_TF)
    feat_out = ARTIFACTS_DIR / f"{slug}_futures_labeled_5min.parquet"
    df_pair.to_parquet(feat_out, index=False)
    print(f"      -> {len(df_pair):,} labeled sessions ({df_pair['target_open_dt'].iloc[0]} -> {df_pair['target_open_dt'].iloc[-1]})")

    print(f"\n[2/3] Running {sym} OHLCV vs OHLCV+Futures Walk-Forward + Locked OOS experiments...")
    eff_res = run_btc_target_experiment(df_pair, "efficiency", symbol=sym)
    vol_res = run_btc_target_experiment(df_pair, "volatility", symbol=sym)

    for kind, r in [("efficiency", eff_res), ("volatility", vol_res)]:
        w = r["selected_winner_from_val"]
        m = r["oos_locked"]["models"][w]["metrics"]
        bb = r["oos_locked"]["best_baseline_name"]
        bb_acc = r["oos_locked"]["baselines"][bb]["accuracy"]
        sg = r["oos_locked"]["models"][w]["significance_vs_best_baseline"]
        print(
            f"      -> {sym} {kind.upper()} Winner={w} ({r['oos_locked']['models'][w]['track']}, {r['oos_locked']['models'][w]['n_features']}f) | "
            f"OOS Acc={m['accuracy']:.4f} (Base[{bb}]={bb_acc:.4f}, p={sg['mcnemar_p_greater']:.3g}) | "
            f"Spearman={m['spearman_rho']:+.4f} (p={m['spearman_p']:.3g})"
        )

    print(f"\n[3/3] Saving {sym} manifest, diagnostics chart, and report...")
    plot_btc_diagnostics(eff_res, vol_res, CHARTS_DIR / f"{slug}_oos_diagnostics.png", symbol=sym)
    write_btc_report(eff_res, vol_res, REPORTS_DIR / f"{slug}_report.md", symbol=sym)
    (REPORTS_DIR / f"{slug}_results.json").write_text(json.dumps({"efficiency": eff_res, "volatility": vol_res}, indent=2), encoding="utf-8")

    # Save locked production manifest
    eff_w = eff_res["selected_winner_from_val"]
    vol_w = vol_res["selected_winner_from_val"]
    manifest = {
        "locked_at": "2026-12-09",
        "symbol": sym,
        "timeframe": DEFAULT_BAR_TF,
        "n_labeled_sessions": eff_res["split_info"]["n_total"],
        "oos_period": [eff_res["split_info"]["oos_start"][:10], eff_res["split_info"]["oos_end"][:10]],
        "model_a_efficiency": {
            "winner": eff_w,
            "track": eff_res["oos_locked"]["models"][eff_w]["track"],
            "n_features": eff_res["oos_locked"]["models"][eff_w]["n_features"],
            "features": eff_res["winner_features"],
            "artifact": f"outputs/artifacts/{slug}_efficiency_model.joblib",
            "oos_metrics": {
                "accuracy": round(eff_res["oos_locked"]["models"][eff_w]["metrics"]["accuracy"], 4),
                "macro_f1": round(eff_res["oos_locked"]["models"][eff_w]["metrics"]["macro_f1"], 4),
                "spearman_rho": round(eff_res["oos_locked"]["models"][eff_w]["metrics"]["spearman_rho"], 4),
                "spearman_p": eff_res["oos_locked"]["models"][eff_w]["metrics"]["spearman_p"],
                "ece": round(eff_res["oos_locked"]["models"][eff_w]["metrics"]["calibration"]["ece"], 4),
            },
        },
        "model_b_volatility": {
            "winner": vol_w,
            "track": vol_res["oos_locked"]["models"][vol_w]["track"],
            "n_features": vol_res["oos_locked"]["models"][vol_w]["n_features"],
            "features": vol_res["winner_features"],
            "artifact": f"outputs/artifacts/{slug}_volatility_model.joblib",
            "oos_metrics": {
                "accuracy": round(vol_res["oos_locked"]["models"][vol_w]["metrics"]["accuracy"], 4),
                "macro_f1": round(vol_res["oos_locked"]["models"][vol_w]["metrics"]["macro_f1"], 4),
                "spearman_rho": round(vol_res["oos_locked"]["models"][vol_w]["metrics"]["spearman_rho"], 4),
                "spearman_p": vol_res["oos_locked"]["models"][vol_w]["metrics"]["spearman_p"],
                "ece": round(vol_res["oos_locked"]["models"][vol_w]["metrics"]["calibration"]["ece"], 4),
            },
        },
    }
    (ARTIFACTS_DIR / f"{slug}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Saved:\n  - {REPORTS_DIR / f'{slug}_report.md'}\n  - {ARTIFACTS_DIR / f'{slug}_manifest.json'}\n  - {CHARTS_DIR / f'{slug}_oos_diagnostics.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
