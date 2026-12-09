"""Gold-Cluster Pooled Training (XAUUSD + PAXGUSDT + XAUTUSDT + XAUUSDT) with Per-Pair Causal Normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    EFFICIENCY_CLASSES,
    FEATURE_COLUMNS,
    PURGE_SESSIONS,
    RANDOM_STATE,
    VOLATILITY_CLASSES,
)
from src.validation import (
    evaluate_baselines,
    evaluate_predictions,
    make_temporal_split,
    oos_label_shuffle_test,
    purged_walk_forward_folds,
    quarterly_oos_breakdown,
    statistical_significance_vs_baseline,
)

# Continuous features normalized strictly per-pair; cyclical/session one-hots stay unchanged
BOUNDED_COLS = {"dow_sin", "dow_cos", "sess_asia", "sess_london", "sess_ny"}
CONTINUOUS_COLS = [c for c in FEATURE_COLUMNS if c not in BOUNDED_COLS]

# 3 days (72h) temporal purge matches 9 sessions across all gold venues
PURGE_MS = 72 * 3600 * 1000


class PerPairNormalizer:
    """Fit one StandardScaler per gold instrument strictly on its training rows (zero lookahead)."""

    def __init__(self, feature_cols: list[str] = FEATURE_COLUMNS, clip_z: float = 5.0):
        self.feature_cols = list(feature_cols)
        self.cont_idx = [i for i, c in enumerate(self.feature_cols) if c not in BOUNDED_COLS]
        self.clip_z = clip_z
        self.scalers: dict[str, StandardScaler] = {}
        self.fallback_scaler: StandardScaler | None = None

    def fit(self, df_by_symbol: dict[str, pd.DataFrame]) -> "PerPairNormalizer":
        all_cont = []
        for sym, df in df_by_symbol.items():
            if len(df) < 10:
                continue
            X = df[self.feature_cols].to_numpy(dtype=np.float64)
            Xc = X[:, self.cont_idx]
            sc = StandardScaler().fit(Xc)
            self.scalers[sym] = sc
            all_cont.append(Xc)
        if all_cont:
            self.fallback_scaler = StandardScaler().fit(np.vstack(all_cont))
        return self

    def transform_df(self, symbol: str, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].to_numpy(dtype=np.float64).copy()
        sc = self.scalers.get(symbol, self.fallback_scaler)
        if sc is None:
            raise RuntimeError("PerPairNormalizer must be fitted before transform_df.")
        Xc = sc.transform(X[:, self.cont_idx])
        X[:, self.cont_idx] = np.clip(Xc, -self.clip_z, self.clip_z)
        return X


def _build_clf(arch: str, params: dict[str, Any]):
    if arch == "logreg_l2":
        return LogisticRegression(
            C=params["C"],
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=1500,
            random_state=RANDOM_STATE,
        )
    if arch == "random_forest":
        return RandomForestClassifier(
            n_estimators=250,
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if arch == "gbt":
        return HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            min_samples_leaf=params["min_samples_leaf"],
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown arch: {arch}")


def _composite_score(metrics: dict[str, Any]) -> float:
    return 0.5 * metrics["macro_f1"] + 0.5 * max(0.0, metrics["spearman_rho"])


def _assemble_pooled_training(
    gold_frames: dict[str, pd.DataFrame],
    pool_symbols: list[str],
    target_symbol: str,
    cutoff_open_ms: int,
    y_col: str,
    time_weighted: bool,
    feature_cols: list[str] = FEATURE_COLUMNS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, PerPairNormalizer, dict[str, int]]:
    """Build strictly purged, per-pair normalized training arrays across `pool_symbols`.

    Guarantees EVERY training row across ALL instruments has `target_close <= cutoff_open_ms - PURGE_MS`.
    Also ensures `target_symbol` has its scaler fitted strictly on its pre-cutoff rows (even if
    `target_symbol` is excluded from `pool_symbols`, as in XAUUSD->PAXGUSDT transfer).
    """
    max_close_ms = cutoff_open_ms - PURGE_MS

    # Fit per-pair scalers strictly on pre-cutoff data for all pool symbols + target_symbol
    scaler_frames: dict[str, pd.DataFrame] = {}
    for sym in set(pool_symbols) | {target_symbol}:
        sub = gold_frames[sym]
        sub_pre = sub[sub["target_close"] <= max_close_ms]
        if len(sub_pre) >= 10:
            scaler_frames[sym] = sub_pre

    normalizer = PerPairNormalizer(feature_cols=feature_cols).fit(scaler_frames)

    X_parts = []
    y_parts = []
    slot_keys = []
    counts_by_sym: dict[str, int] = {}

    for sym in pool_symbols:
        sub = gold_frames[sym]
        sub_tr = sub[sub["target_close"] <= max_close_ms]
        counts_by_sym[sym] = int(len(sub_tr))
        if len(sub_tr) == 0:
            continue
        assert int(sub_tr["target_close"].max()) <= max_close_ms, f"Leakage in {sym} pool!"
        X_parts.append(normalizer.transform_df(sym, sub_tr))
        y_parts.append(sub_tr[y_col].to_numpy(dtype=int))
        # Calendar slot key (target_open_ms, session) for deduplicated time-weighting
        slot_keys.extend(zip(sub_tr["target_open"].to_numpy(dtype=np.int64), sub_tr["session"].tolist()))

    X_pool = np.vstack(X_parts)
    y_pool = np.concatenate(y_parts)

    if time_weighted:
        slot_counts: dict[tuple[int, str], int] = {}
        for k in slot_keys:
            slot_counts[k] = slot_counts.get(k, 0) + 1
        weights = np.array([1.0 / slot_counts[k] for k in slot_keys], dtype=np.float64)
        # Normalize mean weight to 1.0 for clean regularization scaling
        weights = weights * (len(weights) / np.sum(weights))
    else:
        weights = np.ones(len(y_pool), dtype=np.float64)

    return X_pool, y_pool, weights, normalizer, counts_by_sym


def run_gold_pooled_experiment(
    gold_frames: dict[str, pd.DataFrame],
    pool_symbols: list[str],
    target_symbol: str,
    target_kind: str,  # "efficiency" or "volatility"
    time_weighted: bool = False,
    experiment_name: str = "pooled_gold",
    save_artifact: bool = False,
) -> dict[str, Any]:
    """Train on `pool_symbols` (strictly purged & per-pair scaled), validate & test on `target_symbol` Locked OOS."""
    if target_kind == "efficiency":
        y_col, tc_col = "y_eff", "target_er"
        p_prev, p_same = "persist_prev_eff", "persist_same_sess_eff"
        class_names = EFFICIENCY_CLASSES
    else:
        y_col, tc_col = "y_vol", "target_rv"
        p_prev, p_same = "persist_prev_vol", "persist_same_sess_vol"
        class_names = VOLATILITY_CLASSES

    df_target = gold_frames[target_symbol]
    split = make_temporal_split(len(df_target), purge=PURGE_SESSIONS)
    df_tv = df_target.iloc[: split.test_idx[0]].reset_index(drop=True)
    df_oos = df_target.iloc[split.test_idx].reset_index(drop=True)
    folds = purged_walk_forward_folds(len(df_tv), initial_train_frac=0.50, n_folds=5)

    # Pre-build pooled fold arrays once so tuning all candidate architectures is fast
    fold_cache = []
    for _, va_idx in folds:
        df_va = df_tv.iloc[va_idx]
        cutoff_ms = int(df_va["target_open"].iloc[0])
        X_tr, y_tr, w_tr, norm, _ = _assemble_pooled_training(
            gold_frames=gold_frames,
            pool_symbols=pool_symbols,
            target_symbol=target_symbol,
            cutoff_open_ms=cutoff_ms,
            y_col=y_col,
            time_weighted=time_weighted,
        )
        X_va = norm.transform_df(target_symbol, df_va)
        fold_cache.append((X_tr, y_tr, w_tr, X_va, va_idx))

    y_tv = df_tv[y_col].to_numpy(dtype=int)
    tc_tv = df_tv[tc_col].to_numpy(dtype=np.float64)

    candidate_grids: list[tuple[str, dict[str, Any]]] = []
    for C in (0.005, 0.01, 0.03, 0.1, 0.3, 1.0):
        candidate_grids.append(("logreg_l2", {"C": C}))
    for depth in (3, 5, 7):
        for leaf in (15, 30):
            candidate_grids.append(("random_forest", {"max_depth": depth, "min_samples_leaf": leaf}))
    for depth in (2, 3, 4):
        for lr in (0.03, 0.06):
            for leaf in (25, 50):
                candidate_grids.append(("gbt", {"max_depth": depth, "learning_rate": lr, "min_samples_leaf": leaf}))

    best_by_arch: dict[str, dict[str, Any]] = {}
    for arch, params in candidate_grids:
        oof_idxs = []
        oof_probs = []
        for X_tr, y_tr, w_tr, X_va, va_idx in fold_cache:
            clf = _build_clf(arch, params)
            clf.fit(X_tr, y_tr, sample_weight=w_tr)
            oof_idxs.append(va_idx)
            oof_probs.append(clf.predict_proba(X_va))
        oi = np.concatenate(oof_idxs)
        op = np.vstack(oof_probs)
        m = evaluate_predictions(y_tv[oi], op, tc_tv[oi], class_names)
        sc = _composite_score(m)
        if arch not in best_by_arch or sc > best_by_arch[arch]["score"]:
            best_by_arch[arch] = {"arch": arch, "params": params, "wf_metrics": m, "score": sc}

    winner_arch = max(best_by_arch.keys(), key=lambda a: best_by_arch[a]["score"])

    # =========================================================================
    # LOCKED TRUE OOS EVALUATION ON TARGET SYMBOL (STRICTLY PURGED ACROSS ALL GOLD PAIRS)
    # =========================================================================
    oos_start_ms = int(df_oos["target_open"].iloc[0])
    X_fit, y_fit, w_fit, oos_norm, pool_counts = _assemble_pooled_training(
        gold_frames=gold_frames,
        pool_symbols=pool_symbols,
        target_symbol=target_symbol,
        cutoff_open_ms=oos_start_ms,
        y_col=y_col,
        time_weighted=time_weighted,
    )
    X_oos = oos_norm.transform_df(target_symbol, df_oos)
    y_oos = df_oos[y_col].to_numpy(dtype=int)
    tc_oos = df_oos[tc_col].to_numpy(dtype=np.float64)

    y_prior_ref = df_target.iloc[split.trainval_idx][y_col].to_numpy(dtype=int)
    baselines = evaluate_baselines(
        y_true=y_oos,
        persist_prev=df_oos[p_prev].to_numpy(dtype=int),
        persist_same_sess=df_oos[p_same].to_numpy(dtype=int),
        y_train_for_prior=y_prior_ref,
        class_names=class_names,
    )
    best_base_name = max(baselines.keys(), key=lambda k: baselines[k]["accuracy"])
    if best_base_name == "persistence_prev":
        best_base_pred = df_oos[p_prev].to_numpy(dtype=int)
    elif best_base_name == "persistence_same_sess":
        best_base_pred = df_oos[p_same].to_numpy(dtype=int)
    else:
        vals, counts = np.unique(y_prior_ref, return_counts=True)
        best_base_pred = np.full_like(y_oos, int(vals[np.argmax(counts)]))

    oos_models: dict[str, Any] = {}
    fitted_clfs: dict[str, tuple[Any, np.ndarray]] = {}
    for arch, spec in best_by_arch.items():
        clf = _build_clf(arch, spec["params"])
        clf.fit(X_fit, y_fit, sample_weight=w_fit)
        probs = clf.predict_proba(X_oos)
        oos_models[arch] = {
            "params": spec["params"],
            "wf_val_metrics": spec["wf_metrics"],
            "metrics": evaluate_predictions(y_oos, probs, tc_oos, class_names),
            "significance_vs_best_baseline": statistical_significance_vs_baseline(y_oos, probs, tc_oos, best_base_pred),
        }
        fitted_clfs[arch] = (clf, probs)

    win_clf, win_probs = fitted_clfs[winner_arch]
    quarterly = quarterly_oos_breakdown(df_oos, y_col, tc_col, win_probs, p_prev, class_names)
    shuffle_oos = oos_label_shuffle_test(y_oos, win_probs, tc_oos, n_iter=50)

    artifact_path = None
    if save_artifact:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        artifact_path = ARTIFACTS_DIR / f"{experiment_name}_{target_kind}_model.joblib"
        joblib.dump(
            {
                "experiment_name": experiment_name,
                "pool_symbols": pool_symbols,
                "target_symbol": target_symbol,
                "target_kind": target_kind,
                "class_names": class_names,
                "winner_arch": winner_arch,
                "winner_clf": win_clf,
                "normalizer": oos_norm,
                "feature_cols": list(FEATURE_COLUMNS),
                "oos_start_dt": str(df_oos["target_open_dt"].iloc[0]),
                "oos_end_dt": str(df_oos["target_open_dt"].iloc[-1]),
            },
            artifact_path,
        )

    return {
        "experiment_name": experiment_name,
        "pool_symbols": pool_symbols,
        "target_symbol": target_symbol,
        "target_kind": target_kind,
        "time_weighted": time_weighted,
        "pool_train_rows_by_symbol": pool_counts,
        "pool_train_rows_total": int(len(y_fit)),
        "oos_info": {
            "n_oos": int(len(df_oos)),
            "oos_start": str(df_oos["target_open_dt"].iloc[0]),
            "oos_end": str(df_oos["target_open_dt"].iloc[-1]),
        },
        "selected_winner_from_val": winner_arch,
        "oos_locked": {
            "best_baseline_name": best_base_name,
            "baselines": baselines,
            "models": oos_models,
            "winner_quarterly_breakdown": quarterly,
            "winner_label_shuffle_test": shuffle_oos,
        },
        "artifact_path": str(artifact_path) if artifact_path else None,
    }
