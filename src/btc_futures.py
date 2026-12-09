"""Zero-lookahead BTCUSDT perpetual futures features (Funding Rate, Open Interest, Taker Flow — PRD §15)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PARQUET_DIR, DEFAULT_BAR_TF, FEATURE_COLUMNS
from src.features import build_session_dataset
from src.labeling import add_walkforward_labels, prepare_modeling_frame
from src.sessions import load_symbol_m1, resample_ohlcv

BTC_FUTURES_EXTRA_COLUMNS: list[str] = [
    "funding_last",           # Most recent settled funding rate (< target_open)
    "funding_abs",            # |funding_last| — crowding magnitude
    "funding_zscore_30d",     # Rolling 90-settlement (~30d) z-score of funding_last
    "oi_change_pct",          # Open interest % change across pre-open obs window
    "oi_change_abs_pct",      # |oi_change_pct| — positioning shift magnitude
    "oi_24h_change_pct",      # 24h OI % change strictly ending < target_open
    "oi_zscore_30d",          # Rolling 30d z-score of OI (strictly causal)
    "ls_ratio_imbalance",     # |log(toptrader_ls_ratio)| strictly < target_open
    "taker_imbalance_abs",    # |taker_buy_ratio - 0.5| in pre-open obs window
]

BTC_ALL_FEATURE_COLUMNS: list[str] = FEATURE_COLUMNS + BTC_FUTURES_EXTRA_COLUMNS


def attach_futures_features(
    df_sessions: pd.DataFrame,
    df_m1: pd.DataFrame,
    df_funding: pd.DataFrame,
    df_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Attach strictly causal (timestamp < target_open) funding, OI, and taker features."""
    df = df_sessions.copy()
    n = len(df)
    t_opens = df["target_open"].to_numpy(dtype=np.int64)
    obs_starts = df["obs_start"].to_numpy(dtype=np.int64)
    obs_ends = df["obs_end"].to_numpy(dtype=np.int64)

    # --- 1. Funding Rate features (strictly calc_time < target_open) ---
    f_ts = df_funding["calc_time"].to_numpy(dtype=np.int64)
    f_rate = df_funding["last_funding_rate"].to_numpy(dtype=np.float64)

    # Precompute causal rolling 90-settlement (~30d) mean & std on funding series itself
    f_s = pd.Series(f_rate)
    f_rmean = f_s.shift(1).rolling(90, min_periods=30).mean().to_numpy()
    f_rstd = f_s.shift(1).rolling(90, min_periods=30).std(ddof=1).to_numpy()

    funding_last = np.full(n, np.nan, dtype=np.float64)
    funding_abs = np.full(n, np.nan, dtype=np.float64)
    funding_z = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        idx = int(np.searchsorted(f_ts, t_opens[i], side="left")) - 1
        if idx >= 0:
            val = f_rate[idx]
            funding_last[i] = val
            funding_abs[i] = abs(val)
            if not np.isnan(f_rmean[idx]) and not np.isnan(f_rstd[idx]) and f_rstd[idx] > 1e-12:
                funding_z[i] = (val - f_rmean[idx]) / f_rstd[idx]

    # --- 2. Open Interest & Long/Short Ratio features (strictly ts_ms < target_open) ---
    m_ts = df_metrics["ts_ms"].to_numpy(dtype=np.int64)
    m_oi = df_metrics["sum_open_interest"].to_numpy(dtype=np.float64)
    m_ls = df_metrics["sum_toptrader_long_short_ratio"].to_numpy(dtype=np.float64)

    oi_end_series = np.full(n, np.nan, dtype=np.float64)
    oi_chg = np.full(n, np.nan, dtype=np.float64)
    oi_chg_abs = np.full(n, np.nan, dtype=np.float64)
    oi_24h = np.full(n, np.nan, dtype=np.float64)
    ls_imb = np.full(n, np.nan, dtype=np.float64)

    day_ms = 24 * 3600 * 1000
    max_stale_ms = 2 * 3600 * 1000  # metric reading must be within 2h of boundary to be valid

    for i in range(n):
        # Last metric strictly before target_open (and <= obs_end)
        end_bound = min(t_opens[i], obs_ends[i])
        i_end = int(np.searchsorted(m_ts, end_bound, side="left")) - 1
        if i_end < 0 or (end_bound - m_ts[i_end]) > max_stale_ms:
            continue
        oi_e = m_oi[i_end]
        oi_end_series[i] = oi_e

        ls_val = m_ls[i_end]
        if not np.isnan(ls_val) and ls_val > 0:
            ls_imb[i] = abs(float(np.log(ls_val)))

        # Metric near obs_start
        i_start = int(np.searchsorted(m_ts, obs_starts[i], side="left"))
        if i_start < len(m_ts) and i_start < i_end and abs(m_ts[i_start] - obs_starts[i]) <= max_stale_ms:
            oi_s = m_oi[i_start]
            if oi_s > 0:
                chg = (oi_e - oi_s) / oi_s
                oi_chg[i] = chg
                oi_chg_abs[i] = abs(chg)

        # Metric ~24h before end_bound
        target_24h = end_bound - day_ms
        i_24 = int(np.searchsorted(m_ts, target_24h, side="left"))
        if i_24 < len(m_ts) and i_24 < i_end and abs(m_ts[i_24] - target_24h) <= max_stale_ms:
            oi_prev = m_oi[i_24]
            if oi_prev > 0:
                oi_24h[i] = (oi_e - oi_prev) / oi_prev

    # Causal rolling 90-session (~30d) z-score of OI strictly per session type (shifted by 1)
    df["_oi_end"] = oi_end_series
    df["oi_zscore_30d"] = np.nan
    for sess in df["session"].unique():
        mask = df["session"] == sess
        s_oi = df.loc[mask, "_oi_end"]
        rm = s_oi.shift(1).rolling(30, min_periods=15).mean()
        rs = s_oi.shift(1).rolling(30, min_periods=15).std(ddof=1)
        df.loc[mask, "oi_zscore_30d"] = (s_oi - rm) / rs.replace(0.0, np.nan)
    df = df.drop(columns=["_oi_end"])

    # --- 3. Taker Buy Ratio Imbalance in pre-open observation window (from M1 parquet) ---
    m1_ot = df_m1["open_time"].to_numpy(dtype=np.int64)
    m1_ct = df_m1["close_time"].to_numpy(dtype=np.int64)
    m1_vol = df_m1["volume"].to_numpy(dtype=np.float64)
    m1_tb = df_m1["taker_buy_base"].to_numpy(dtype=np.float64)

    taker_imb = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        j0 = int(np.searchsorted(m1_ot, obs_starts[i], side="left"))
        j1 = int(np.searchsorted(m1_ot, min(obs_ends[i], t_opens[i]), side="left"))
        while j1 > j0 and m1_ct[j1 - 1] >= t_opens[i]:
            j1 -= 1
        if j1 > j0:
            v_sum = float(np.sum(m1_vol[j0:j1]))
            if v_sum > 0:
                tb_ratio = float(np.sum(m1_tb[j0:j1])) / v_sum
                taker_imb[i] = abs(tb_ratio - 0.5)

    df["funding_last"] = funding_last
    df["funding_abs"] = funding_abs
    df["funding_zscore_30d"] = funding_z
    df["oi_change_pct"] = oi_chg
    df["oi_change_abs_pct"] = oi_chg_abs
    df["oi_24h_change_pct"] = oi_24h
    df["ls_ratio_imbalance"] = ls_imb
    df["taker_imbalance_abs"] = taker_imb

    return df


def build_futures_dataset(
    symbol: str,
    timeframe: str = DEFAULT_BAR_TF,
    parquet_dir: Path = DATA_PARQUET_DIR,
) -> pd.DataFrame:
    """Build complete labeled perpetual futures dataset with OHLCV (21 cols) + Futures Positioning (9 cols)."""
    sym = symbol.upper()
    merged_path = parquet_dir / sym / f"{sym}_merged.parquet"
    funding_path = parquet_dir / sym / f"{sym}_funding.parquet"
    metrics_path = parquet_dir / sym / f"{sym}_metrics.parquet"

    df_m1 = pd.read_parquet(
        merged_path,
        columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "taker_buy_base"],
    ).sort_values("open_time").drop_duplicates(subset=["open_time"]).reset_index(drop=True)

    df_funding = pd.read_parquet(funding_path)
    df_metrics = pd.read_parquet(metrics_path)

    df_bars = resample_ohlcv(df_m1, timeframe=timeframe)
    df_sessions = build_session_dataset(df_bars, timeframe=timeframe)
    df_sessions = attach_futures_features(df_sessions, df_m1, df_funding, df_metrics)
    df_labeled = add_walkforward_labels(df_sessions)

    req = BTC_ALL_FEATURE_COLUMNS + [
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


def build_btcusdt_futures_dataset(
    timeframe: str = DEFAULT_BAR_TF,
    parquet_dir: Path = DATA_PARQUET_DIR,
) -> pd.DataFrame:
    """Backwards-compatible alias for BTCUSDT."""
    return build_futures_dataset("BTCUSDT", timeframe=timeframe, parquet_dir=parquet_dir)
