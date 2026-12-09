"""Fase 1: Zero-lookahead 18-feature engine for Market Regime Models (PRD §6)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_BAR_TF,
    FEATURE_COLUMNS,
    ROLLING_ER_WINDOW,
    SESSIONS,
    VOLUME_ZSCORE_MIN_PERIODS,
    VOLUME_ZSCORE_WINDOW,
)
from src.sessions import load_symbol_m1, resample_ohlcv


# ---------------------------------------------------------------------------
# Pure numeric primitives for a single price/OHLCV window
# ---------------------------------------------------------------------------
def compute_efficiency_ratio(close: np.ndarray) -> float:
    """#1 Kaufman Efficiency Ratio: |close_end - close_start| / sum(|delta_close|)."""
    if len(close) < 2:
        return np.nan
    denom = float(np.sum(np.abs(np.diff(close))))
    if denom <= 0.0:
        return 0.0
    return float(abs(close[-1] - close[0]) / denom)


def compute_monotonicity_count(close: np.ndarray) -> float:
    """#2 Fraction of bars moving in the same direction as the session's net move."""
    if len(close) < 2:
        return np.nan
    net = close[-1] - close[0]
    diffs = np.diff(close)
    if net == 0.0:
        return 0.5
    if net > 0.0:
        return float(np.mean(diffs > 0.0))
    return float(np.mean(diffs < 0.0))


def compute_r2_linear_trend(close: np.ndarray) -> float:
    """#3 R-squared of linear regression of close vs bar index."""
    n = len(close)
    if n < 3:
        return np.nan
    y = close.astype(np.float64)
    y_std = float(np.std(y))
    if y_std <= 1e-15:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    corr = np.corrcoef(x, y)[0, 1]
    if np.isnan(corr):
        return 0.0
    return float(corr * corr)


def compute_autocorr(log_ret: np.ndarray, lag: int) -> float:
    """#4/#5 Return autocorrelation at specified lag."""
    if len(log_ret) <= lag + 2:
        return np.nan
    x = log_ret[:-lag]
    y = log_ret[lag:]
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx <= 1e-15 or sy <= 1e-15:
        return 0.0
    c = np.corrcoef(x, y)[0, 1]
    return 0.0 if np.isnan(c) else float(c)


def compute_hurst_exponent(close: np.ndarray) -> float:
    """#6 Hurst exponent via Rescaled Range (R/S) on log-returns (>0.5 persistent, <0.5 mean-reverting)."""
    n = len(close)
    if n < 20:
        return np.nan
    lr = np.diff(np.log(np.maximum(close, 1e-12)))
    m = len(lr)
    if np.std(lr) <= 1e-15:
        return 0.5

    max_k = min(m // 2, 64)
    lags = [k for k in (4, 6, 8, 12, 16, 24, 32, 48, 64) if 4 <= k <= max_k]
    if len(lags) < 3:
        lags = sorted(set(np.linspace(4, max(6, m // 2), num=5, dtype=int).tolist()))

    rs_vals = []
    used_lags = []
    for k in lags:
        n_chunks = m // k
        if n_chunks < 1:
            continue
        chunks = lr[: n_chunks * k].reshape(n_chunks, k)
        means = chunks.mean(axis=1, keepdims=True)
        dev = np.cumsum(chunks - means, axis=1)
        r = dev.max(axis=1) - dev.min(axis=1)
        s = chunks.std(axis=1, ddof=1)
        valid = s > 1e-15
        if np.any(valid):
            mean_rs = float(np.mean(r[valid] / s[valid]))
            if mean_rs > 0:
                rs_vals.append(math.log(mean_rs))
                used_lags.append(math.log(k))

    if len(used_lags) < 2:
        return 0.5
    slope = float(np.polyfit(used_lags, rs_vals, 1)[0])
    return float(np.clip(slope, 0.0, 1.0))


def compute_fractal_dimension(close: np.ndarray, k_max: int = 8) -> float:
    """#7 Higuchi Fractal Dimension (complement of Hurst, measures path roughness in [1.0, 2.0])."""
    n = len(close)
    if n < 16:
        return np.nan
    x = np.log(np.maximum(close.astype(np.float64), 1e-12))
    if np.std(x) <= 1e-15:
        return 1.0

    k_lim = min(k_max, n // 4)
    if k_lim < 3:
        return 1.5

    log_k = []
    log_l = []
    for k in range(1, k_lim + 1):
        lk = []
        for m in range(k):
            idxs = np.arange(m, n, k)
            if len(idxs) < 2:
                continue
            diffs = np.abs(np.diff(x[idxs]))
            norm = (n - 1) / ((len(idxs) - 1) * k)
            lm = float(np.sum(diffs) * norm / k)
            if lm > 0:
                lk.append(lm)
        if lk:
            mean_l = float(np.mean(lk))
            if mean_l > 0:
                log_k.append(math.log(1.0 / k))
                log_l.append(math.log(mean_l))

    if len(log_k) < 2:
        return 1.5
    slope = float(np.polyfit(log_k, log_l, 1)[0])
    return float(np.clip(slope, 1.0, 2.0))


def compute_shannon_entropy(log_ret: np.ndarray, n_bins: int = 10) -> float:
    """#8 Shannon entropy (bits) of binned log-return distribution."""
    if len(log_ret) < 5:
        return np.nan
    s = float(np.std(log_ret))
    if s <= 1e-15:
        return 0.0
    # Standardize returns and bin across [-3, 3] sigma so entropy is comparable across volatility regimes
    z = np.clip((log_ret - np.mean(log_ret)) / s, -3.5, 3.5)
    counts, _ = np.histogram(z, bins=n_bins, range=(-3.5, 3.5))
    probs = counts[counts > 0] / float(np.sum(counts))
    return float(-np.sum(probs * np.log2(probs)))


def compute_realized_volatility(log_ret: np.ndarray) -> float:
    """#9 Sample standard deviation of log-returns in the window."""
    if len(log_ret) < 3:
        return np.nan
    return float(np.std(log_ret, ddof=1))


def compute_atr_normalized(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> float:
    """#10 Mean True Range normalized by mean close price."""
    if len(close) < 2:
        return np.nan
    prev_close = close[:-1]
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - prev_close), np.abs(low[1:] - prev_close)),
    )
    mean_close = float(np.mean(close))
    if mean_close <= 0.0:
        return np.nan
    return float(np.mean(tr) / mean_close)


def compute_session_range_pct(open_: np.ndarray, high: np.ndarray, low: np.ndarray) -> float:
    """#11 (high - low) / open."""
    if len(open_) < 1 or open_[0] <= 0.0:
        return np.nan
    return float((np.max(high) - np.min(low)) / open_[0])


def extract_window_features(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
) -> dict[str, float]:
    """Compute window-level raw features (#1-#12) from OHLCV numpy arrays."""
    log_ret = np.diff(np.log(np.maximum(close, 1e-12)))
    return {
        "efficiency_ratio": compute_efficiency_ratio(close),
        "monotonicity_count": compute_monotonicity_count(close),
        "r2_linear_trend": compute_r2_linear_trend(close),
        "autocorr_lag1": compute_autocorr(log_ret, 1),
        "autocorr_lag2": compute_autocorr(log_ret, 2),
        "hurst_exponent": compute_hurst_exponent(close),
        "fractal_dimension": compute_fractal_dimension(close),
        "shannon_entropy": compute_shannon_entropy(log_ret),
        "realized_volatility": compute_realized_volatility(log_ret),
        "atr_normalized": compute_atr_normalized(high, low, close),
        "session_range_pct": compute_session_range_pct(open_, high, low),
        "volume_sum": float(np.sum(volume)),
    }


# ---------------------------------------------------------------------------
# Full Zero-Lookahead Session Dataset Builder
# ---------------------------------------------------------------------------
def build_session_dataset(
    df_bars: pd.DataFrame,
    timeframe: str = DEFAULT_BAR_TF,
    min_completeness: float = 0.80,
) -> pd.DataFrame:
    """Build session-level feature & raw-target dataset with strict zero-lookahead cutoff.

    For each target session S_i = [target_open, target_close):
      - Features (#1-#12) are computed strictly on S_i's pre-open observation window
        [obs_start, obs_end) where obs_end <= target_open.
      - Feature #14 (inter_session_gap) measures drift from the most recent completed
        session's close (close_time <= target_open) to the last bar strictly before target_open.
      - Historical features (#13 volume_zscore, #17 er_same_session_lag1, #18 rolling_mean_er)
        use ONLY completed sessions with session_close <= target_open.
      - Targets (target_er, target_rv) are computed strictly on [target_open, target_close).
    """
    bar_minutes = 1 if timeframe in ("1min", "1m", "M1") else int(timeframe.replace("min", "").replace("m", ""))
    bar_ms = bar_minutes * 60 * 1000
    hour_ms = 3600 * 1000
    day_ms = 24 * hour_ms

    open_times = df_bars["open_time"].to_numpy(dtype=np.int64)
    close_times = df_bars["close_time"].to_numpy(dtype=np.int64)
    opens = df_bars["open"].to_numpy(dtype=np.float64)
    highs = df_bars["high"].to_numpy(dtype=np.float64)
    lows = df_bars["low"].to_numpy(dtype=np.float64)
    closes = df_bars["close"].to_numpy(dtype=np.float64)
    volumes = df_bars["volume"].to_numpy(dtype=np.float64)

    first_day_ms = (int(open_times[0]) // day_ms) * day_ms
    last_day_ms = (int(open_times[-1]) // day_ms) * day_ms
    days = range(first_day_ms, last_day_ms + day_ms, day_ms)

    # First pass: extract every valid target session + its pre-open observation window
    rows: list[dict[str, Any]] = []
    # Also track completed full sessions by (day_ms, session_name) for lag/gap lookups
    completed_sessions: list[dict[str, Any]] = []

    for d_ms in days:
        for spec in SESSIONS:
            t_open = d_ms + spec.open_hour * hour_ms
            t_close = d_ms + spec.close_hour * hour_ms
            obs_start = d_ms + spec.obs_day_offset * day_ms + spec.obs_start_hour * hour_ms
            obs_end = d_ms + spec.obs_day_offset * day_ms + spec.obs_end_hour * hour_ms

            assert obs_end <= t_open, f"Lookahead violation in config for {spec.name}"

            # Target slice [t_open, t_close)
            t_i0 = int(np.searchsorted(open_times, t_open, side="left"))
            t_i1 = int(np.searchsorted(open_times, t_close, side="left"))
            expected_t_bars = (spec.close_hour - spec.open_hour) * (60 // bar_minutes)
            if (t_i1 - t_i0) < int(expected_t_bars * min_completeness):
                continue

            # Target raw metrics
            t_close_arr = closes[t_i0:t_i1]
            t_log_ret = np.diff(np.log(np.maximum(t_close_arr, 1e-12)))
            target_er = compute_efficiency_ratio(t_close_arr)
            target_rv = compute_realized_volatility(t_log_ret)
            session_close_price = float(t_close_arr[-1])

            completed_sessions.append(
                {
                    "day_ms": d_ms,
                    "session": spec.name,
                    "target_open": t_open,
                    "target_close": t_close,
                    "target_er": target_er,
                    "target_rv": target_rv,
                    "close_price": session_close_price,
                }
            )

            # Observation window slice [obs_start, obs_end)
            # For forex-hours assets (e.g. Dukascopy XAUUSD closed on weekends), Monday Asia's
            # Sunday NY window is empty; fall back strictly backward up to 3 days (Friday NY).
            expected_o_bars = (spec.obs_end_hour - spec.obs_start_hour) * (60 // bar_minutes)
            o_i0 = int(np.searchsorted(open_times, obs_start, side="left"))
            o_i1 = int(np.searchsorted(open_times, obs_end, side="left"))
            if (o_i1 - o_i0) < int(expected_o_bars * min_completeness) and spec.obs_day_offset < 0:
                for back_days in (1, 2, 3):
                    cand_start = obs_start - back_days * day_ms
                    cand_end = obs_end - back_days * day_ms
                    c_i0 = int(np.searchsorted(open_times, cand_start, side="left"))
                    c_i1 = int(np.searchsorted(open_times, cand_end, side="left"))
                    if (c_i1 - c_i0) >= int(expected_o_bars * min_completeness):
                        obs_start, obs_end = cand_start, cand_end
                        o_i0, o_i1 = c_i0, c_i1
                        break
            if (o_i1 - o_i0) < int(expected_o_bars * min_completeness):
                continue

            # Strict timestamp guard: last bar in observation window must close before target_open
            obs_last_close_ms = int(close_times[o_i1 - 1])
            if obs_last_close_ms >= t_open:
                # Trim any bar whose close_time spills over target_open
                while o_i1 > o_i0 and int(close_times[o_i1 - 1]) >= t_open:
                    o_i1 -= 1
                if (o_i1 - o_i0) < int(expected_o_bars * min_completeness):
                    continue
                obs_last_close_ms = int(close_times[o_i1 - 1])

            feats = extract_window_features(
                opens[o_i0:o_i1],
                highs[o_i0:o_i1],
                lows[o_i0:o_i1],
                closes[o_i0:o_i1],
                volumes[o_i0:o_i1],
            )

            # Last known price strictly before target_open (for #14 inter_session_gap)
            pre_idx = int(np.searchsorted(open_times, t_open, side="left")) - 1
            last_pre_open_close = float(closes[pre_idx]) if pre_idx >= 0 and close_times[pre_idx] < t_open else float(closes[o_i1 - 1])

            dt_open = pd.Timestamp(t_open, unit="ms", tz="UTC")
            dow = dt_open.day_of_week  # 0=Mon..6=Sun
            feats["dow_sin"] = math.sin(2.0 * math.pi * dow / 7.0)
            feats["dow_cos"] = math.cos(2.0 * math.pi * dow / 7.0)
            feats["sess_asia"] = 1.0 if spec.name == "Asia" else 0.0
            feats["sess_london"] = 1.0 if spec.name == "London" else 0.0
            feats["sess_ny"] = 1.0 if spec.name == "NY" else 0.0

            row: dict[str, Any] = {
                "target_open": t_open,
                "target_close": t_close,
                "target_open_dt": dt_open,
                "session": spec.name,
                "obs_start": obs_start,
                "obs_end": obs_end,
                "obs_last_bar_close": obs_last_close_ms,
                "last_pre_open_close": last_pre_open_close,
                "target_er": target_er,
                "target_rv": target_rv,
                "session_close_price": session_close_price,
                **feats,
            }
            rows.append(row)

    df = pd.DataFrame(rows).sort_values(["target_open", "target_close"]).reset_index(drop=True)
    comp_df = pd.DataFrame(completed_sessions).sort_values("target_close").reset_index(drop=True)

    # Second pass: strictly causal historical features (#13, #14, #17, #18)
    comp_close_ts = comp_df["target_close"].to_numpy(dtype=np.int64)
    comp_er = comp_df["target_er"].to_numpy(dtype=np.float64)
    comp_close_px = comp_df["close_price"].to_numpy(dtype=np.float64)

    # #14 inter_session_gap & #18 rolling_mean_er using only completed sessions with target_close <= target_open
    inter_gap = np.full(len(df), np.nan, dtype=np.float64)
    rolling_er = np.full(len(df), np.nan, dtype=np.float64)
    t_opens = df["target_open"].to_numpy(dtype=np.int64)
    pre_px = df["last_pre_open_close"].to_numpy(dtype=np.float64)

    for i in range(len(df)):
        # Number of completed sessions whose target_close <= t_opens[i]
        k = int(np.searchsorted(comp_close_ts, t_opens[i], side="right"))
        if k >= 1:
            prev_px = comp_close_px[k - 1]
            if prev_px > 0:
                inter_gap[i] = (pre_px[i] - prev_px) / prev_px
        if k >= ROLLING_ER_WINDOW:
            rolling_er[i] = float(np.nanmean(comp_er[k - ROLLING_ER_WINDOW : k]))

    df["inter_session_gap"] = inter_gap
    df["rolling_mean_er"] = rolling_er

    # #13 volume_zscore & #17 er_same_session_lag1 (strictly per session type, shifted by 1)
    df["volume_zscore"] = np.nan
    df["er_same_session_lag1"] = np.nan

    for sess_name in df["session"].unique():
        mask = df["session"] == sess_name
        sub_vol = df.loc[mask, "volume_sum"]
        vol_mean = sub_vol.shift(1).rolling(VOLUME_ZSCORE_WINDOW, min_periods=VOLUME_ZSCORE_MIN_PERIODS).mean()
        vol_std = sub_vol.shift(1).rolling(VOLUME_ZSCORE_WINDOW, min_periods=VOLUME_ZSCORE_MIN_PERIODS).std(ddof=1)
        df.loc[mask, "volume_zscore"] = (sub_vol - vol_mean) / vol_std.replace(0.0, np.nan)

        # Previous day's completed ER of the exact same session (always closed >= 15h prior)
        df.loc[mask, "er_same_session_lag1"] = df.loc[mask, "target_er"].shift(1)

    # Assert strict no-lookahead invariant
    assert bool((df["obs_last_bar_close"] < df["target_open"]).all()), "Lookahead detected in obs_last_bar_close!"

    return df


def build_features_for_symbol(symbol: str, timeframe: str = DEFAULT_BAR_TF) -> pd.DataFrame:
    """Convenience entrypoint: load Parquet M1 -> resample -> compute 18-feature session table."""
    df_m1 = load_symbol_m1(symbol)
    df_bars = resample_ohlcv(df_m1, timeframe=timeframe)
    return build_session_dataset(df_bars, timeframe=timeframe)


def get_feature_columns() -> list[str]:
    return list(FEATURE_COLUMNS)
