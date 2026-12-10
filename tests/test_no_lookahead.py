"""Unit tests verifying zero-lookahead guarantees, purging, and forecast integrity (PRD §4, §8, §14)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, PURGE_SESSIONS
from src.features import build_session_dataset
from src.labeling import add_walkforward_labels, prepare_modeling_frame
from src.validation import make_temporal_split, purged_walk_forward_folds


def _make_synthetic_m5(n_days: int = 130, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_bars = n_days * 24 * 12  # 5-min bars
    start_ms = int(pd.Timestamp("2025-01-01 00:00:00", tz="UTC").value // 10**6)
    step_ms = 5 * 60 * 1000
    open_time = start_ms + np.arange(n_bars, dtype=np.int64) * step_ms
    close_time = open_time + step_ms - 1

    log_ret = rng.normal(0.0, 0.001, size=n_bars)
    close = 2500.0 * np.exp(np.cumsum(log_ret))
    open_ = np.concatenate([[2500.0], close[:-1]])
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.0008, size=n_bars))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.0008, size=n_bars))
    volume = rng.uniform(10.0, 200.0, size=n_bars)

    return pd.DataFrame(
        {
            "open_time": open_time,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "close_time": close_time,
        }
    )


def test_strict_no_lookahead_perturbation():
    """Perturbing all market bars at and after target_open must NOT change any feature or locked threshold."""
    df_bars = _make_synthetic_m5(n_days=130)
    ds1 = add_walkforward_labels(build_session_dataset(df_bars, timeframe="5min"), window=60)
    clean1 = prepare_modeling_frame(ds1)

    # Pick a session in the second half (test all 3 session types: Asia, London, NY)
    for sess_name in ("Asia", "London", "NY"):
        sub = clean1[clean1["session"] == sess_name]
        row_orig = sub.iloc[len(sub) // 2]
        t_open = int(row_orig["target_open"])

        # Corrupt EVERY bar with open_time >= t_open wildly
        df_mod = df_bars.copy()
        future_mask = df_mod["open_time"] >= t_open
        df_mod.loc[future_mask, ["open", "high", "low", "close"]] *= 5.0
        df_mod.loc[future_mask, "volume"] *= 99.0

        ds2 = add_walkforward_labels(build_session_dataset(df_mod, timeframe="5min"), window=60)
        row_mod = ds2[(ds2["target_open"] == t_open) & (ds2["session"] == sess_name)].iloc[0]

        for col in FEATURE_COLUMNS + ["er_th_low", "er_th_high", "rv_th_low", "rv_th_high", "persist_prev_eff", "persist_prev_vol"]:
            np.testing.assert_allclose(
                float(row_mod[col]),
                float(row_orig[col]),
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"LOOKAHEAD LEAKAGE in column '{col}' for session '{sess_name}'!",
            )


def test_purged_splits_have_gap():
    split = make_temporal_split(1000, purge=PURGE_SESSIONS)
    assert split.val_idx[0] - split.train_idx[-1] > PURGE_SESSIONS
    assert split.test_idx[0] - split.trainval_idx[-1] > PURGE_SESSIONS

    folds = purged_walk_forward_folds(800, n_folds=5, purge=PURGE_SESSIONS)
    assert len(folds) == 5
    for tr, va in folds:
        assert va[0] - tr[-1] > PURGE_SESSIONS


def test_inference_miss_the_open_guard():
    """PRD §8/§13: Forecast at or after target session open must be DISCARDED_MISSED_OPEN, and PAXGUSDT defaults to gold_hybrid."""
    from src.inference import forecast_session

    latest = forecast_session("PAXGUSDT")
    t_open = pd.Timestamp(latest["target_open_utc"])

    pre = forecast_session("PAXGUSDT", decision_time_utc=t_open - pd.Timedelta(minutes=5))
    assert pre["status"] == "PUBLISHED_PRE_OPEN"
    assert pre["model_mode"] == "gold_hybrid"
    assert pre["efficiency_forecast"]["source"] == "paxgusdt_standalone"
    assert "gold_cluster_uniform" in pre["volatility_forecast"]["source"]
    assert 0.0 <= pre["efficiency_forecast"]["gauge_score_0_100"] <= 100.0
    assert 0.0 <= pre["volatility_forecast"]["gauge_score_0_100"] <= 100.0

    late = forecast_session("PAXGUSDT", decision_time_utc=t_open)
    assert late["status"] == "DISCARDED_MISSED_OPEN"


def test_btcusdt_futures_inference():
    """Verify locked BTCUSDT futures-enhanced models run cleanly in pre-open & miss-open modes."""
    from src.inference import forecast_session

    latest = forecast_session("BTCUSDT")
    t_open = pd.Timestamp(latest["target_open_utc"])

    pre = forecast_session("BTCUSDT", decision_time_utc=t_open - pd.Timedelta(minutes=5))
    assert pre["status"] == "PUBLISHED_PRE_OPEN"
    assert pre["model_mode"] == "standalone"
    assert 0.0 <= pre["efficiency_forecast"]["gauge_score_0_100"] <= 100.0
    assert 0.0 <= pre["volatility_forecast"]["gauge_score_0_100"] <= 100.0

    late = forecast_session("BTCUSDT", decision_time_utc=t_open)
    assert late["status"] == "DISCARDED_MISSED_OPEN"


def test_ethusdt_futures_inference():
    """Verify locked ETHUSDT models run cleanly in pre-open & miss-open modes."""
    from src.inference import forecast_session

    latest = forecast_session("ETHUSDT")
    t_open = pd.Timestamp(latest["target_open_utc"])

    pre = forecast_session("ETHUSDT", decision_time_utc=t_open - pd.Timedelta(minutes=5))
    assert pre["status"] == "PUBLISHED_PRE_OPEN"
    assert pre["model_mode"] == "standalone"
    assert 0.0 <= pre["efficiency_forecast"]["gauge_score_0_100"] <= 100.0
    assert 0.0 <= pre["volatility_forecast"]["gauge_score_0_100"] <= 100.0

    late = forecast_session("ETHUSDT", decision_time_utc=t_open)
    assert late["status"] == "DISCARDED_MISSED_OPEN"


def test_realtime_partial_window_no_nan():
    """Ensure realtime detector never throws NaN error when observation window has < 20 bars (e.g., 13:22 UTC)."""
    from src.realtime import RealtimeRegimeEngine, get_session_clock_state

    eng = RealtimeRegimeEngine()
    # Simulate 13:22 UTC (16 bars into NY observation window)
    last_day = pd.Timestamp(int(eng.base_5m["PAXGUSDT"]["open_time"].max()), unit="ms", tz="UTC").floor("D")
    edge_utc = last_day + pd.Timedelta(hours=13, minutes=22)
    clock = get_session_clock_state(edge_utc)

    for sym in ("PAXGUSDT", "BTCUSDT", "ETHUSDT"):
        res, _ = eng._detect_pair(sym, edge_utc, clock)
        ns = res["next_session_forecast"]
        assert 0.0 <= ns["efficiency"]["gauge_score_0_100"] <= 100.0
        assert 0.0 <= ns["volatility"]["gauge_score_0_100"] <= 100.0
