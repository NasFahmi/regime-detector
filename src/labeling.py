"""Walk-forward 252-session rolling threshold labeling (PRD §5, zero lookahead)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    FEATURE_COLUMNS,
    THRESHOLD_HIGH_Q,
    THRESHOLD_LOW_Q,
    THRESHOLD_WINDOW,
)


def _classify(val: float, low_th: float, high_th: float) -> float:
    if np.isnan(val) or np.isnan(low_th) or np.isnan(high_th):
        return np.nan
    if val <= low_th:
        return 0.0
    if val >= high_th:
        return 2.0
    return 1.0


def add_walkforward_labels(
    df_sessions: pd.DataFrame,
    window: int = THRESHOLD_WINDOW,
    low_q: float = THRESHOLD_LOW_Q,
    high_q: float = THRESHOLD_HIGH_Q,
) -> pd.DataFrame:
    """Attach strictly causal 3-class Efficiency & Volatility labels and persistence baselines.

    For each row i with target_open = t_open:
      - Thresholds (33rd & 67th percentiles) are computed strictly on the `window` (252)
        most recent COMPLETED sessions satisfying `target_close <= t_open`.
      - Persistence baselines:
          * `persist_prev_*`: label of the most recent completed session with `target_close <= t_open`
          * `persist_same_sess_*`: label of the same session name on the previous completed day
    """
    df = df_sessions.sort_values(["target_open", "target_close"]).reset_index(drop=True).copy()

    # Completed-session lookup sorted by target_close
    comp_order = np.argsort(df["target_close"].to_numpy(dtype=np.int64))
    comp_close = df["target_close"].to_numpy(dtype=np.int64)[comp_order]
    comp_er = df["target_er"].to_numpy(dtype=np.float64)[comp_order]
    comp_rv = df["target_rv"].to_numpy(dtype=np.float64)[comp_order]

    n = len(df)
    t_opens = df["target_open"].to_numpy(dtype=np.int64)
    t_er = df["target_er"].to_numpy(dtype=np.float64)
    t_rv = df["target_rv"].to_numpy(dtype=np.float64)

    er_low = np.full(n, np.nan)
    er_high = np.full(n, np.nan)
    rv_low = np.full(n, np.nan)
    rv_high = np.full(n, np.nan)
    y_eff = np.full(n, np.nan)
    y_vol = np.full(n, np.nan)

    for i in range(n):
        # Number of sessions strictly completed at or before t_opens[i]
        k = int(np.searchsorted(comp_close, t_opens[i], side="right"))
        if k < window:
            continue
        er_hist = comp_er[k - window : k]
        rv_hist = comp_rv[k - window : k]
        er_l, er_h = np.nanquantile(er_hist, [low_q, high_q])
        rv_l, rv_h = np.nanquantile(rv_hist, [low_q, high_q])

        er_low[i] = er_l
        er_high[i] = er_h
        rv_low[i] = rv_l
        rv_high[i] = rv_h
        y_eff[i] = _classify(t_er[i], er_l, er_h)
        y_vol[i] = _classify(t_rv[i], rv_l, rv_h)

    df["er_th_low"] = er_low
    df["er_th_high"] = er_high
    df["rv_th_low"] = rv_low
    df["rv_th_high"] = rv_high
    df["y_eff"] = y_eff
    df["y_vol"] = y_vol

    # Strictly causal persistence baselines (computed AFTER labels exist, looking only at completed sessions)
    comp_y_eff = df["y_eff"].to_numpy(dtype=np.float64)[comp_order]
    comp_y_vol = df["y_vol"].to_numpy(dtype=np.float64)[comp_order]

    persist_prev_eff = np.full(n, np.nan)
    persist_prev_vol = np.full(n, np.nan)
    for i in range(n):
        k = int(np.searchsorted(comp_close, t_opens[i], side="right"))
        if k >= 1:
            persist_prev_eff[i] = comp_y_eff[k - 1]
            persist_prev_vol[i] = comp_y_vol[k - 1]

    df["persist_prev_eff"] = persist_prev_eff
    df["persist_prev_vol"] = persist_prev_vol

    # Same-session persistence (previous day's identical session, always closed >= 15h before target_open)
    df["persist_same_sess_eff"] = np.nan
    df["persist_same_sess_vol"] = np.nan
    for sess_name in df["session"].unique():
        mask = df["session"] == sess_name
        df.loc[mask, "persist_same_sess_eff"] = df.loc[mask, "y_eff"].shift(1)
        df.loc[mask, "persist_same_sess_vol"] = df.loc[mask, "y_vol"].shift(1)

    return df


def prepare_modeling_frame(df_labeled: pd.DataFrame) -> pd.DataFrame:
    """Drop warmup rows with NaN features, labels, or persistence baselines; cast labels to int."""
    req = FEATURE_COLUMNS + [
        "y_eff",
        "y_vol",
        "persist_prev_eff",
        "persist_prev_vol",
        "persist_same_sess_eff",
        "persist_same_sess_vol",
    ]
    clean = df_labeled.dropna(subset=req).reset_index(drop=True).copy()
    for col in ("y_eff", "y_vol", "persist_prev_eff", "persist_prev_vol", "persist_same_sess_eff", "persist_same_sess_vol"):
        clean[col] = clean[col].astype(int)
    return clean
