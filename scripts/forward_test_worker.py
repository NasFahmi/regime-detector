"""Live Forward-Test Worker for PostgreSQL (PRD §14.8).

Usage:
  1. Initialize tables & views:
     PYTHONPATH=. .venv/bin/python scripts/forward_test_worker.py --init-db
  2. Log pre-open prediction for the upcoming session (enforces miss-the-open guard):
     PYTHONPATH=. .venv/bin/python scripts/forward_test_worker.py --log-pre-open
  3. Settle completed sessions against real closed Binance 5m bars:
     PYTHONPATH=. .venv/bin/python scripts/forward_test_worker.py --settle
  4. Run continuous 24/7 forward-test loop (logs 3m before each open, settles 3m after each close):
     PYTHONPATH=. .venv/bin/python scripts/forward_test_worker.py --loop
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import EFFICIENCY_CLASSES, SESSION_BY_NAME, VOLATILITY_CLASSES
from src.db import (
    fetch_forward_test_dashboard,
    fetch_unsettled_predictions,
    init_schema,
    upsert_bars_5m,
    upsert_prediction,
    upsert_session_actual,
)
from src.features import compute_efficiency_ratio, compute_realized_volatility, extract_window_features
from src.realtime import RealtimeRegimeEngine, SYMBOLS, _classify_val


def log_upcoming_pre_open(engine: RealtimeRegimeEngine, max_minutes_before_open: int | None = None) -> int:
    """Capture & store immutable pre-open forecasts for all 3 pairs in PostgreSQL."""
    snap = engine.get_realtime_snapshot(force=True)
    now_utc = pd.Timestamp(snap["server_time_utc"])
    nxt = snap["clock"]["next_session"]

    if max_minutes_before_open is not None and nxt["countdown_sec"] > max_minutes_before_open * 60:
        return 0

    spec = SESSION_BY_NAME[nxt["name"]]
    t_open = pd.Timestamp(nxt["open_utc"])
    t_close = pd.Timestamp(nxt["close_utc"])
    status = "PUBLISHED_PRE_OPEN" if now_utc < t_open else "DISCARDED_MISSED_OPEN"

    logged = 0
    for sym in SYMBOLS:
        d = snap["pairs"][sym]
        ns = d["next_session_forecast"]
        th = d["locked_252_thresholds"]
        tk = d["ticker"]
        ef = ns["efficiency"]
        vf = ns["volatility"]

        upsert_prediction(
            {
                "symbol": sym,
                "session_name": nxt["name"],
                "target_open_utc": t_open.to_pydatetime(),
                "target_close_utc": t_close.to_pydatetime(),
                "decision_time_utc": now_utc.to_pydatetime(),
                "forecast_status": status,
                "model_mode": d["model_mode"],
                "eff_model_name": ef["model_used"],
                "vol_model_name": vf["model_used"],
                "eff_active": d["eff_status"] == "ACTIVE",
                "er_th_low": th["er_p33"],
                "er_th_high": th["er_p67"],
                "rv_th_low": th["rv_p33"],
                "rv_th_high": th["rv_p67"],
                "eff_pred_class": ef["predicted_class"],
                "eff_gauge_score": ef["gauge_score_0_100"],
                "eff_prob_ineff": ef["probabilities"]["Inefficient"],
                "eff_prob_neut": ef["probabilities"]["Neutral"],
                "eff_prob_eff": ef["probabilities"]["Efficient"],
                "vol_pred_class": vf["predicted_class"],
                "vol_gauge_score": vf["gauge_score_0_100"],
                "vol_prob_low": vf["probabilities"]["Rendah"],
                "vol_prob_med": vf["probabilities"]["Sedang"],
                "vol_prob_high": vf["probabilities"]["Tinggi"],
                "mark_price_at_decision": tk["mark_price"],
                "funding_rate_at_decision": tk["live_funding_rate"],
                "open_interest_at_decision": tk["live_open_interest"],
                "obs_completeness_pct": ns["obs_completeness_pct"],
                "features_json": {
                    "obs_bars": ns["obs_bars"],
                    "expected_obs_bars": ns["expected_obs_bars"],
                    "features": ns.get("features", {}),
                },
            }
        )
        logged += 1
        print(
            f"[PG Log] {sym} {nxt['name']} ({str(t_open)[:16]} UTC) [{status}] | "
            f"Eff={ef['predicted_class']}({ef['gauge_score_0_100']}) Vol={vf['predicted_class']}({vf['gauge_score_0_100']})",
            flush=True,
        )
    return logged


def settle_finished_sessions(engine: RealtimeRegimeEngine) -> int:
    """Fetch real closed 5m bars from Binance for completed predicted sessions and record actual outcomes."""
    pending = fetch_unsettled_predictions()
    if not pending:
        return 0

    settled = 0
    for rec in pending:
        sym = rec["symbol"]
        t_open_ms = int(pd.Timestamp(rec["target_open_utc"]).timestamp() * 1000)
        t_close_ms = int(pd.Timestamp(rec["target_close_utc"]).timestamp() * 1000)

        df_bars = engine._fetch_live_5m_delta(sym, t_open_ms, t_close_ms)
        df_bars = df_bars[(df_bars["open_time"] >= t_open_ms) & (df_bars["open_time"] < t_close_ms)].reset_index(drop=True)
        if len(df_bars) < 20:
            continue

        # Persist raw 5m bars for auditability
        bar_rows = [
            {
                "symbol": sym,
                "open_time_utc": pd.Timestamp(int(r["open_time"]), unit="ms", tz="UTC").to_pydatetime(),
                "close_time_utc": pd.Timestamp(int(r["close_time"]), unit="ms", tz="UTC").to_pydatetime(),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]),
                "taker_buy_base": float(r["taker_buy_base"]),
                "open_interest": None,
                "funding_rate": None,
            }
            for _, r in df_bars.iterrows()
        ]
        upsert_bars_5m(bar_rows)

        opens = df_bars["open"].to_numpy(dtype=np.float64)
        highs = df_bars["high"].to_numpy(dtype=np.float64)
        lows = df_bars["low"].to_numpy(dtype=np.float64)
        closes = df_bars["close"].to_numpy(dtype=np.float64)
        vols = df_bars["volume"].to_numpy(dtype=np.float64)
        lr = np.diff(np.log(np.maximum(closes, 1e-12)))

        actual_er = float(compute_efficiency_ratio(closes))
        actual_rv = float(compute_realized_volatility(lr))
        feats = extract_window_features(opens, highs, lows, closes, vols)

        actual_eff_cls = _classify_val(actual_er, rec["er_th_low"], rec["er_th_high"], EFFICIENCY_CLASSES)
        actual_vol_cls = _classify_val(actual_rv, rec["rv_th_low"], rec["rv_th_high"], VOLATILITY_CLASSES)

        # Compute prior completed session actual class for persistence baseline
        prev_df = engine._fetch_live_5m_delta(sym, t_open_ms - 12 * 3600 * 1000, t_open_ms)
        if len(prev_df) >= 20:
            p_cl = prev_df["close"].to_numpy(dtype=np.float64)
            p_lr = np.diff(np.log(np.maximum(p_cl, 1e-12)))
            persist_eff = _classify_val(float(compute_efficiency_ratio(p_cl)), rec["er_th_low"], rec["er_th_high"], EFFICIENCY_CLASSES)
            persist_vol = _classify_val(float(compute_realized_volatility(p_lr)), rec["rv_th_low"], rec["rv_th_high"], VOLATILITY_CLASSES)
        else:
            persist_eff, persist_vol = None, None

        upsert_session_actual(
            {
                "symbol": sym,
                "session_name": rec["session_name"],
                "target_open_utc": rec["target_open_utc"],
                "target_close_utc": rec["target_close_utc"],
                "bars_count_5m": int(len(df_bars)),
                "open_price": float(opens[0]),
                "high_price": float(np.max(highs)),
                "low_price": float(np.min(lows)),
                "close_price": float(closes[-1]),
                "session_return_pct": float((closes[-1] - opens[0]) / opens[0] * 100.0),
                "session_range_pct": float((np.max(highs) - np.min(lows)) / opens[0] * 100.0),
                "volume_sum": float(np.sum(vols)),
                "actual_er": actual_er,
                "actual_rv": actual_rv,
                "actual_hurst": None if np.isnan(feats["hurst_exponent"]) else float(feats["hurst_exponent"]),
                "actual_entropy": None if np.isnan(feats["shannon_entropy"]) else float(feats["shannon_entropy"]),
                "actual_eff_class": actual_eff_cls,
                "actual_vol_class": actual_vol_cls,
                "persist_prev_eff_class": persist_eff,
                "persist_prev_vol_class": persist_vol,
            }
        )
        settled += 1
        print(
            f"[PG Settle] {sym} {rec['session_name']} ({str(rec['target_open_utc'])[:16]} UTC) | "
            f"Actual Eff={actual_eff_cls} ({actual_er:.4f}) | Actual Vol={actual_vol_cls} ({actual_rv:.5f})",
            flush=True,
        )
    return settled


def main() -> int:
    parser = argparse.ArgumentParser(description="PostgreSQL Forward-Test Worker (PRD §14.8).")
    parser.add_argument("--init-db", action="store_true", help="Apply db/schema.sql to PostgreSQL.")
    parser.add_argument("--log-pre-open", action="store_true", help="Log pre-open predictions for next session now.")
    parser.add_argument("--settle", action="store_true", help="Settle any completed sessions in PostgreSQL.")
    parser.add_argument("--status", action="store_true", help="Print live forward-test summary from PostgreSQL.")
    parser.add_argument("--loop", action="store_true", help="Run continuous forward-test scheduler loop.")
    args = parser.parse_args()

    if args.init_db:
        init_schema()
        print("[PG] Schema applied successfully (regime_predictions, session_actuals, market_bars_5m, views).")

    if args.log_pre_open or args.settle or args.loop:
        engine = RealtimeRegimeEngine()
        if args.log_pre_open:
            log_upcoming_pre_open(engine, max_minutes_before_open=None)
        if args.settle:
            settle_finished_sessions(engine)
        if args.loop:
            print("[PG Worker] Continuous forward-test loop started (logs 5m pre-open, settles post-close)...", flush=True)
            while True:
                try:
                    log_upcoming_pre_open(engine, max_minutes_before_open=5)
                    settle_finished_sessions(engine)
                except Exception as exc:
                    print(f"[PG Worker ERROR] {exc}", flush=True)
                time.sleep(60)

    if args.status:
        import json

        print(json.dumps(fetch_forward_test_dashboard(), indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
