"""PRD §15: Cross-Pair Generalization Testing (Stage 1 Zero-Shot Transfer + Stage 2 Retrain + Feature Diff)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import EFFICIENCY_CLASSES, VOLATILITY_CLASSES
from src.validation import (
    evaluate_baselines,
    evaluate_predictions,
    make_temporal_split,
    statistical_significance_vs_baseline,
)


def run_zero_shot_transfer(
    source_artifact_path: Path,
    target_symbol: str,
    df_target_clean: pd.DataFrame,
) -> dict[str, Any]:
    """PRD §15 Stage 1: Apply frozen PAXGUSDT model (weights & scaler untouched) directly to target pair OOS."""
    art = joblib.load(source_artifact_path)
    target_kind = art["target_kind"]
    model = art["winner_model"]
    feat_cols = art["winner_features"]
    base_model = art["baseline_logreg_model"]
    base_cols = art["baseline_logreg_features"]

    if target_kind == "efficiency":
        y_col, tc_col = "y_eff", "target_er"
        p_prev, p_same = "persist_prev_eff", "persist_same_sess_eff"
        class_names = EFFICIENCY_CLASSES
    else:
        y_col, tc_col = "y_vol", "target_rv"
        p_prev, p_same = "persist_prev_vol", "persist_same_sess_vol"
        class_names = VOLATILITY_CLASSES

    split = make_temporal_split(len(df_target_clean))
    df_oos = df_target_clean.iloc[split.test_idx].reset_index(drop=True)
    y_fit_prior = df_target_clean.iloc[split.trainval_idx][y_col].to_numpy(dtype=int)
    y_oos = df_oos[y_col].to_numpy(dtype=int)
    tc_oos = df_oos[tc_col].to_numpy(dtype=np.float64)

    baselines = evaluate_baselines(
        y_true=y_oos,
        persist_prev=df_oos[p_prev].to_numpy(dtype=int),
        persist_same_sess=df_oos[p_same].to_numpy(dtype=int),
        y_train_for_prior=y_fit_prior,
        class_names=class_names,
    )
    best_base_name = max(baselines.keys(), key=lambda k: baselines[k]["accuracy"])
    if best_base_name == "persistence_prev":
        best_base_pred = df_oos[p_prev].to_numpy(dtype=int)
    elif best_base_name == "persistence_same_sess":
        best_base_pred = df_oos[p_same].to_numpy(dtype=int)
    else:
        vals, counts = np.unique(y_fit_prior, return_counts=True)
        best_base_pred = np.full_like(y_oos, int(vals[np.argmax(counts)]))

    probs_win = model.predict_proba(df_oos[feat_cols].to_numpy(dtype=np.float64))
    probs_base = base_model.predict_proba(df_oos[base_cols].to_numpy(dtype=np.float64))

    return {
        "source_symbol": art["symbol"],
        "target_symbol": target_symbol,
        "target_kind": target_kind,
        "source_winner_name": art["winner_name"],
        "n_oos": int(len(df_oos)),
        "oos_range": [str(df_oos["target_open_dt"].iloc[0]), str(df_oos["target_open_dt"].iloc[-1])],
        "target_baselines": baselines,
        "best_baseline_name": best_base_name,
        "zero_shot_winner": {
            "metrics": evaluate_predictions(y_oos, probs_win, tc_oos, class_names),
            "significance_vs_best_baseline": statistical_significance_vs_baseline(y_oos, probs_win, tc_oos, best_base_pred),
        },
        "zero_shot_logreg_full": {
            "metrics": evaluate_predictions(y_oos, probs_base, tc_oos, class_names),
            "significance_vs_best_baseline": statistical_significance_vs_baseline(y_oos, probs_base, tc_oos, best_base_pred),
        },
    }


def compare_feature_importance_across_pairs(
    retrain_results_by_symbol: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """PRD §15: Compare L2 importance & L1-zeroed features across PAXGUSDT, BTCUSDT, ETHUSDT."""
    symbols = list(retrain_results_by_symbol.keys())
    per_sym_map: dict[str, dict[str, dict[str, Any]]] = {}
    for sym, res in retrain_results_by_symbol.items():
        per_sym_map[sym] = {r["feature"]: r for r in res["fase3_feature_selection"]["feature_ranking"]}

    features = list(per_sym_map[symbols[0]].keys())
    rows = []
    for feat in features:
        row: dict[str, Any] = {"feature": feat}
        l1_zeros = []
        for sym in symbols:
            info = per_sym_map[sym][feat]
            row[f"{sym}_l2"] = round(info["l2_coef_abs_mean"], 4)
            row[f"{sym}_l1_zero"] = info["l1_zeroed"]
            if info["l1_zeroed"]:
                l1_zeros.append(sym)
        row["zeroed_in_pairs"] = l1_zeros
        rows.append(row)

    rows.sort(key=lambda r: r.get(f"{symbols[0]}_l2", 0.0), reverse=True)
    return rows
