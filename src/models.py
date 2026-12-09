"""Fase 2-4 modeling: Multinomial LogReg (L2/L1), Feature Selection, RF & GBT benchmarks, and Locked OOS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    EFFICIENCY_CLASSES,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    SESSION_NAMES,
    VOLATILITY_CLASSES,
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

# Detect optional LightGBM (fallback cleanly to HistGradientBoostingClassifier on macOS without libomp)
try:
    import lightgbm as lgb  # type: ignore

    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


def make_logreg_l2(C: float = 0.1) -> Pipeline:
    """PRD §7 Baseline: z-score standardized Multinomial Logistic Regression with L2 regularization."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    l1_ratio=0.0,
                    solver="lbfgs",
                    max_iter=1500,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def make_logreg_l1(C: float = 0.1) -> Pipeline:
    """L1-regularized Multinomial Logistic Regression for sparsity / feature pruning (PRD §15)."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    l1_ratio=1.0,
                    solver="saga",
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def make_random_forest(max_depth: int = 5, min_samples_leaf: int = 20) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def make_gbt(max_depth: int = 3, learning_rate: float = 0.05, max_iter: int = 150, min_samples_leaf: int = 25) -> Pipeline:
    if HAS_LGBM:
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_child_samples=min_samples_leaf,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    else:
        clf = HistGradientBoostingClassifier(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def _walk_forward_oof_probs(
    X_tv: np.ndarray,
    y_tv: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    model_builder,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit model strictly inside each expanding fold and collect concatenated out-of-fold validation predictions."""
    oof_indices = []
    oof_probs = []
    for tr_idx, va_idx in folds:
        model = model_builder()
        model.fit(X_tv[tr_idx], y_tv[tr_idx])
        probs = model.predict_proba(X_tv[va_idx])
        oof_indices.append(va_idx)
        oof_probs.append(probs)
    return np.concatenate(oof_indices), np.vstack(oof_probs)


def _composite_val_score(metrics: dict[str, Any]) -> float:
    """Selection score balancing classification (macro_f1) and Telonics ranking strength (Spearman rho)."""
    return 0.5 * metrics["macro_f1"] + 0.5 * max(0.0, metrics["spearman_rho"])


def tune_and_select_logreg(
    df_tv: pd.DataFrame,
    feature_cols: list[str],
    y_col: str,
    target_cont_col: str,
    class_names: tuple[str, str, str],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Tune L2 C strictly on Walk-Forward Train+Validation folds."""
    X_tv = df_tv[feature_cols].to_numpy(dtype=np.float64)
    y_tv = df_tv[y_col].to_numpy(dtype=int)
    tc_tv = df_tv[target_cont_col].to_numpy(dtype=np.float64)

    best_C = 0.1
    best_score = -1e9
    best_metrics = None
    best_oof_idx = None
    best_oof_probs = None
    grid_results = []

    for C in (0.005, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        oof_idx, oof_probs = _walk_forward_oof_probs(X_tv, y_tv, folds, lambda c=C: make_logreg_l2(C=c))
        m = evaluate_predictions(y_tv[oof_idx], oof_probs, tc_tv[oof_idx], class_names)
        sc = _composite_val_score(m)
        grid_results.append({"C": C, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "spearman_rho": m["spearman_rho"], "score": sc})
        if sc > best_score:
            best_score = sc
            best_C = C
            best_metrics = m
            best_oof_idx = oof_idx
            best_oof_probs = oof_probs

    return {
        "best_C": best_C,
        "wf_metrics": best_metrics,
        "oof_idx": best_oof_idx,
        "oof_probs": best_oof_probs,
        "grid": grid_results,
    }


def analyze_and_trim_features(
    df_tv: pd.DataFrame,
    split_train_idx: np.ndarray,
    split_val_idx: np.ndarray,
    y_col: str,
    target_cont_col: str,
    class_names: tuple[str, str, str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    best_C: float,
) -> dict[str, Any]:
    """Fase 3: Feature importance (L2 coef, L1 sparsity, permutation) + subset trimming strictly on Train+Val."""
    X_all = df_tv[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_all = df_tv[y_col].to_numpy(dtype=int)

    # Fit L2 & L1 on purged Train split only, evaluate permutation importance on Validation split
    l2 = make_logreg_l2(C=best_C)
    l2.fit(X_all[split_train_idx], y_all[split_train_idx])
    l2_imp = np.mean(np.abs(l2.named_steps["clf"].coef_), axis=0)

    l1 = make_logreg_l1(C=min(0.2, max(0.05, best_C)))
    l1.fit(X_all[split_train_idx], y_all[split_train_idx])
    l1_imp = np.mean(np.abs(l1.named_steps["clf"].coef_), axis=0)
    l1_zeroed = [FEATURE_COLUMNS[i] for i, v in enumerate(l1_imp) if v < 1e-4]

    perm = permutation_importance(
        l2,
        X_all[split_val_idx],
        y_all[split_val_idx],
        n_repeats=15,
        scoring="f1_macro",
        random_state=RANDOM_STATE,
    )
    perm_imp = perm.importances_mean

    # Combine normalized L2 magnitude + positive permutation importance for ranking
    l2_norm = l2_imp / (np.max(l2_imp) + 1e-12)
    perm_pos = np.maximum(0.0, perm_imp)
    perm_norm = perm_pos / (np.max(perm_pos) + 1e-12) if np.max(perm_pos) > 0 else np.zeros_like(perm_pos)
    combined_rank = 0.6 * l2_norm + 0.4 * perm_norm

    ranking_rows = []
    for i, col in enumerate(FEATURE_COLUMNS):
        ranking_rows.append(
            {
                "feature": col,
                "l2_coef_abs_mean": float(l2_imp[i]),
                "l1_coef_abs_mean": float(l1_imp[i]),
                "l1_zeroed": bool(l1_imp[i] < 1e-4),
                "perm_f1_mean": float(perm_imp[i]),
                "combined_score": float(combined_rank[i]),
            }
        )
    ranking_rows.sort(key=lambda r: r["combined_score"], reverse=True)
    ordered_features = [r["feature"] for r in ranking_rows]

    # Evaluate candidate subset sizes on Walk-Forward Train+Val (minimum 6, up to all 21 columns)
    candidate_ks = [6, 9, 12, 15, len(FEATURE_COLUMNS)]
    best_subset = list(FEATURE_COLUMNS)
    best_sub_C = best_C
    best_sub_score = -1e9
    best_sub_metrics = None
    subset_results = []

    for k in candidate_ks:
        sub_cols = ordered_features[:k]
        res = tune_and_select_logreg(df_tv, sub_cols, y_col, target_cont_col, class_names, folds)
        sc = _composite_val_score(res["wf_metrics"])
        subset_results.append(
            {
                "k": k,
                "best_C": res["best_C"],
                "accuracy": res["wf_metrics"]["accuracy"],
                "macro_f1": res["wf_metrics"]["macro_f1"],
                "spearman_rho": res["wf_metrics"]["spearman_rho"],
                "score": sc,
            }
        )
        if sc > best_sub_score:
            best_sub_score = sc
            best_subset = sub_cols
            best_sub_C = res["best_C"]
            best_sub_metrics = res["wf_metrics"]

    return {
        "feature_ranking": ranking_rows,
        "l1_zeroed_features": l1_zeroed,
        "subset_experiments": subset_results,
        "selected_features": best_subset,
        "selected_C": best_sub_C,
        "selected_wf_metrics": best_sub_metrics,
    }


def benchmark_tree_models(
    df_tv: pd.DataFrame,
    feature_cols: list[str],
    y_col: str,
    target_cont_col: str,
    class_names: tuple[str, str, str],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Fase 4: Benchmark Random Forest & GBT on Walk-Forward Train+Validation folds."""
    X_tv = df_tv[feature_cols].to_numpy(dtype=np.float64)
    y_tv = df_tv[y_col].to_numpy(dtype=int)
    tc_tv = df_tv[target_cont_col].to_numpy(dtype=np.float64)

    # Tune RF
    best_rf = None
    for depth in (3, 5, 7):
        for leaf in (15, 30):
            oof_idx, oof_probs = _walk_forward_oof_probs(
                X_tv, y_tv, folds, lambda d=depth, lf=leaf: make_random_forest(max_depth=d, min_samples_leaf=lf)
            )
            m = evaluate_predictions(y_tv[oof_idx], oof_probs, tc_tv[oof_idx], class_names)
            sc = _composite_val_score(m)
            if best_rf is None or sc > best_rf["score"]:
                best_rf = {"params": {"max_depth": depth, "min_samples_leaf": leaf}, "wf_metrics": m, "score": sc}

    # Tune GBT
    best_gbt = None
    for depth in (2, 3, 4):
        for lr in (0.03, 0.06):
            for leaf in (20, 40):
                oof_idx, oof_probs = _walk_forward_oof_probs(
                    X_tv,
                    y_tv,
                    folds,
                    lambda d=depth, l=lr, lf=leaf: make_gbt(max_depth=d, learning_rate=l, max_iter=150, min_samples_leaf=lf),
                )
                m = evaluate_predictions(y_tv[oof_idx], oof_probs, tc_tv[oof_idx], class_names)
                sc = _composite_val_score(m)
                if best_gbt is None or sc > best_gbt["score"]:
                    best_gbt = {
                        "backend": "lightgbm" if HAS_LGBM else "sklearn_HistGradientBoosting",
                        "params": {"max_depth": depth, "learning_rate": lr, "min_samples_leaf": leaf},
                        "wf_metrics": m,
                        "score": sc,
                    }

    return {"random_forest": best_rf, "gbt": best_gbt}


def cross_session_generalization_check(
    df_tv: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y_col: str,
    target_cont_col: str,
    class_names: tuple[str, str, str],
    C: float,
) -> dict[str, dict[str, dict[str, float]]]:
    """PRD §9: Train on each individual session (Asia/London/NY), test on all sessions (3x3 matrix)."""
    # Exclude session one-hot columns when training on a single session
    non_sess_cols = [c for c in FEATURE_COLUMNS if not c.startswith("sess_")]
    df_tr = df_tv.iloc[train_idx]
    df_va = df_tv.iloc[val_idx]

    matrix: dict[str, dict[str, dict[str, float]]] = {}
    for tr_sess in SESSION_NAMES:
        sub_tr = df_tr[df_tr["session"] == tr_sess]
        if len(sub_tr) < 40 or sub_tr[y_col].nunique() < 3:
            continue
        model = make_logreg_l2(C=C)
        model.fit(sub_tr[non_sess_cols].to_numpy(dtype=np.float64), sub_tr[y_col].to_numpy(dtype=int))
        matrix[tr_sess] = {}
        for va_sess in SESSION_NAMES:
            sub_va = df_va[df_va["session"] == va_sess]
            if len(sub_va) < 10:
                continue
            probs = model.predict_proba(sub_va[non_sess_cols].to_numpy(dtype=np.float64))
            m = evaluate_predictions(
                sub_va[y_col].to_numpy(dtype=int),
                probs,
                sub_va[target_cont_col].to_numpy(dtype=np.float64),
                class_names,
            )
            matrix[tr_sess][va_sess] = {
                "n": m["n"],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "spearman_rho": m["spearman_rho"],
            }
    return matrix


def run_full_model_experiment(
    symbol: str,
    df_clean: pd.DataFrame,
    target_kind: str,  # "efficiency" or "volatility"
    save_artifact: bool = True,
) -> dict[str, Any]:
    """Execute Phases 2-4 + Locked OOS (§14) for one symbol & one target ('efficiency' or 'volatility')."""
    if target_kind == "efficiency":
        y_col = "y_eff"
        target_cont_col = "target_er"
        persist_prev_col = "persist_prev_eff"
        persist_same_col = "persist_same_sess_eff"
        class_names = EFFICIENCY_CLASSES
    else:
        y_col = "y_vol"
        target_cont_col = "target_rv"
        persist_prev_col = "persist_prev_vol"
        persist_same_col = "persist_same_sess_vol"
        class_names = VOLATILITY_CLASSES

    split = make_temporal_split(len(df_clean))
    df_tv = df_clean.iloc[: split.test_idx[0]].reset_index(drop=True)
    df_oos = df_clean.iloc[split.test_idx].reset_index(drop=True)
    folds = purged_walk_forward_folds(len(df_tv), initial_train_frac=0.50, n_folds=5)

    # --- Fase 2: Walk-Forward Baseline Logistic Regression (all 18 features) ---
    base_res = tune_and_select_logreg(df_tv, FEATURE_COLUMNS, y_col, target_cont_col, class_names, folds)
    oof_idx = base_res["oof_idx"]
    wf_baselines = evaluate_baselines(
        y_true=df_tv[y_col].to_numpy(dtype=int)[oof_idx],
        persist_prev=df_tv[persist_prev_col].to_numpy(dtype=int)[oof_idx],
        persist_same_sess=df_tv[persist_same_col].to_numpy(dtype=int)[oof_idx],
        y_train_for_prior=df_tv[y_col].to_numpy(dtype=int)[: oof_idx[0]],
        class_names=class_names,
    )

    # --- Fase 3: Feature Importance & Trimming (Train+Val only) ---
    feat_res = analyze_and_trim_features(
        df_tv=df_tv,
        split_train_idx=split.train_idx,
        split_val_idx=split.val_idx,
        y_col=y_col,
        target_cont_col=target_cont_col,
        class_names=class_names,
        folds=folds,
        best_C=base_res["best_C"],
    )
    selected_cols = feat_res["selected_features"]

    # --- Fase 4: Benchmark RF & GBT (Train+Val only, using selected features) ---
    tree_res = benchmark_tree_models(df_tv, selected_cols, y_col, target_cont_col, class_names, folds)

    # --- Cross-session generalization check (§9, Train+Val only) ---
    cross_sess = cross_session_generalization_check(
        df_tv=df_tv,
        train_idx=split.train_idx,
        val_idx=split.val_idx,
        y_col=y_col,
        target_cont_col=target_cont_col,
        class_names=class_names,
        C=base_res["best_C"],
    )

    # --- Select best architecture strictly from Walk-Forward Train+Validation ---
    candidates_wf = {
        "logreg_l2_full": {
            "score": _composite_val_score(base_res["wf_metrics"]),
            "features": list(FEATURE_COLUMNS),
            "builder": lambda: make_logreg_l2(C=base_res["best_C"]),
            "wf_metrics": base_res["wf_metrics"],
        },
        "logreg_l2_trimmed": {
            "score": _composite_val_score(feat_res["selected_wf_metrics"]),
            "features": list(selected_cols),
            "builder": lambda: make_logreg_l2(C=feat_res["selected_C"]),
            "wf_metrics": feat_res["selected_wf_metrics"],
        },
        "random_forest": {
            "score": tree_res["random_forest"]["score"],
            "features": list(selected_cols),
            "builder": lambda: make_random_forest(**tree_res["random_forest"]["params"]),
            "wf_metrics": tree_res["random_forest"]["wf_metrics"],
        },
        "gbt": {
            "score": tree_res["gbt"]["score"],
            "features": list(selected_cols),
            "builder": lambda: make_gbt(**tree_res["gbt"]["params"]),
            "wf_metrics": tree_res["gbt"]["wf_metrics"],
        },
    }
    winner_name = max(candidates_wf.keys(), key=lambda k: candidates_wf[k]["score"])

    # =========================================================================
    # LOCKED TRUE OOS EVALUATION (§14.1) — OPENED ONCE WITH FROZEN MODELS
    # =========================================================================
    df_fit = df_clean.iloc[split.trainval_idx]
    y_fit = df_fit[y_col].to_numpy(dtype=int)
    y_oos = df_oos[y_col].to_numpy(dtype=int)
    tc_oos = df_oos[target_cont_col].to_numpy(dtype=np.float64)

    oos_baselines = evaluate_baselines(
        y_true=y_oos,
        persist_prev=df_oos[persist_prev_col].to_numpy(dtype=int),
        persist_same_sess=df_oos[persist_same_col].to_numpy(dtype=int),
        y_train_for_prior=y_fit,
        class_names=class_names,
    )

    # Identify strongest baseline on OOS (by accuracy) for significance testing
    best_base_name = max(oos_baselines.keys(), key=lambda k: oos_baselines[k]["accuracy"])
    if best_base_name == "persistence_prev":
        best_base_pred = df_oos[persist_prev_col].to_numpy(dtype=int)
    elif best_base_name == "persistence_same_sess":
        best_base_pred = df_oos[persist_same_col].to_numpy(dtype=int)
    else:
        vals, counts = np.unique(y_fit, return_counts=True)
        best_base_pred = np.full_like(y_oos, int(vals[np.argmax(counts)]))

    oos_models: dict[str, Any] = {}
    fitted_objects: dict[str, Any] = {}
    for m_name, spec in candidates_wf.items():
        cols = spec["features"]
        model = spec["builder"]()
        X_fit = df_fit[cols].to_numpy(dtype=np.float64)
        X_oos = df_oos[cols].to_numpy(dtype=np.float64)
        model.fit(X_fit, y_fit)
        probs_oos = model.predict_proba(X_oos)
        oos_m = evaluate_predictions(y_oos, probs_oos, tc_oos, class_names)
        sig = statistical_significance_vs_baseline(y_oos, probs_oos, tc_oos, best_base_pred)
        oos_models[m_name] = {
            "n_features": len(cols),
            "metrics": oos_m,
            "significance_vs_best_baseline": sig,
        }
        fitted_objects[m_name] = (model, cols, probs_oos)

    # Detailed OOS diagnostics (§14.5, §14.7, §9 MC shuffle) on the Walk-Forward-selected winner
    win_model, win_cols, win_probs = fitted_objects[winner_name]
    quarterly = quarterly_oos_breakdown(df_oos, y_col, target_cont_col, win_probs, persist_prev_col, class_names)
    shuffle_oos = oos_label_shuffle_test(y_oos, win_probs, tc_oos, n_iter=50)

    X_fit_win = df_fit[win_cols].to_numpy(dtype=np.float64)
    X_oos_win = df_oos[win_cols].to_numpy(dtype=np.float64)

    def _mc_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
        m = candidates_wf[winner_name]["builder"]()
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)

    mc_shuffle = monte_carlo_session_shuffle_test(X_fit_win, y_fit, X_oos_win, y_oos, _mc_fit_predict, n_iter=25)

    # Save locked model artifact (winner + full baseline LogReg for zero-shot / inference)
    artifact_path = None
    if save_artifact:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        artifact_path = ARTIFACTS_DIR / f"{symbol.lower()}_{target_kind}_model.joblib"
        joblib.dump(
            {
                "symbol": symbol,
                "target_kind": target_kind,
                "class_names": class_names,
                "winner_name": winner_name,
                "winner_model": win_model,
                "winner_features": win_cols,
                "baseline_logreg_model": fitted_objects["logreg_l2_full"][0],
                "baseline_logreg_features": list(FEATURE_COLUMNS),
                "oos_start_dt": str(df_oos["target_open_dt"].iloc[0]),
                "oos_end_dt": str(df_oos["target_open_dt"].iloc[-1]),
            },
            artifact_path,
        )

    return {
        "symbol": symbol,
        "target_kind": target_kind,
        "class_names": list(class_names),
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
        "fase2_walkforward": {
            "best_C": base_res["best_C"],
            "logreg_l2_full": base_res["wf_metrics"],
            "baselines": wf_baselines,
            "c_grid": base_res["grid"],
        },
        "fase3_feature_selection": feat_res,
        "fase4_tree_benchmarks_wf": tree_res,
        "cross_session_transfer_val": cross_sess,
        "selected_winner_from_val": winner_name,
        "oos_locked": {
            "best_baseline_name": best_base_name,
            "baselines": oos_baselines,
            "models": oos_models,
            "winner_quarterly_breakdown": quarterly,
            "winner_label_shuffle_test": shuffle_oos,
            "winner_monte_carlo_shuffle": mc_shuffle,
        },
        "artifact_path": str(artifact_path) if artifact_path else None,
        "_winner_oos_probs": win_probs,
        "_df_oos": df_oos,
    }
