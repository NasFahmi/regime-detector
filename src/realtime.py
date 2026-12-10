"""Real-time Market Regime Detector combining local Parquet history + live Binance USD-M Futures REST API.

Produces TWO live detections per pair (PAXGUSDT Gold Hybrid, BTCUSDT, ETHUSDT):
  1. Current Active Session Live Monitor:
     - Locked pre-open model forecast made strictly before the current session opened
     - Live intrabar running ER, RV, Hurst, Entropy, Range % compared against locked 252-session thresholds
  2. Next Upcoming Session Live Pre-Open Forecast:
     - Runs the locked production model on the live pre-open observation window accumulated up to NOW
     - Includes Telonics-style 0-100 gauges, 3-class probabilities, and pre-open integrity status
"""

from __future__ import annotations

import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter

from src.btc_futures import BTC_FUTURES_EXTRA_COLUMNS, attach_futures_features
from src.config import (
    ARTIFACTS_DIR,
    DATA_PARQUET_DIR,
    DEFAULT_BAR_TF,
    EFFICIENCY_CLASSES,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    ROLLING_ER_WINDOW,
    SESSION_BY_NAME,
    SESSIONS,
    THRESHOLD_HIGH_Q,
    THRESHOLD_LOW_Q,
    THRESHOLD_WINDOW,
    VOLATILITY_CLASSES,
    VOLUME_ZSCORE_MIN_PERIODS,
    VOLUME_ZSCORE_WINDOW,
)
from src.features import build_session_dataset, compute_efficiency_ratio, compute_realized_volatility, extract_window_features
from src.labeling import add_walkforward_labels
from src.sessions import resample_ohlcv

load_dotenv(PROJECT_ROOT / ".env", override=False)
FAPI_BASE = os.getenv("BINANCE_FAPI_BASE", "https://fapi.binance.com").rstrip("/")
SYMBOLS = ("PAXGUSDT", "BTCUSDT", "ETHUSDT")
LOOKBACK_DAYS_PARQUET = 115  # enough for 252 completed sessions (~84d) + warmup margin


def _make_http_session() -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12, max_retries=2)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "Mozilla/5.0 (RegimeDetector-Realtime/1.0)"})
    return s


def get_session_clock_state(now_utc: pd.Timestamp) -> dict[str, Any]:
    """Compute currently active session(s), overlap status, and next upcoming session open."""
    if now_utc.tzinfo is None:
        now_utc = now_utc.tz_localize("UTC")
    else:
        now_utc = now_utc.tz_convert("UTC")

    day_start = now_utc.floor("D")
    active: list[dict[str, Any]] = []
    upcoming: list[dict[str, Any]] = []

    for day_off in (0, 1):
        d = day_start + pd.Timedelta(days=day_off)
        for spec in SESSIONS:
            t_open = d + pd.Timedelta(hours=spec.open_hour)
            t_close = d + pd.Timedelta(hours=spec.close_hour)
            if t_open <= now_utc < t_close:
                elapsed_s = (now_utc - t_open).total_seconds()
                total_s = (t_close - t_open).total_seconds()
                active.append(
                    {
                        "name": spec.name,
                        "open_utc": t_open.isoformat(),
                        "close_utc": t_close.isoformat(),
                        "open_ms": int(t_open.timestamp() * 1000),
                        "close_ms": int(t_close.timestamp() * 1000),
                        "progress_pct": round(elapsed_s / total_s * 100.0, 1),
                        "remaining_sec": int(max(0, total_s - elapsed_s)),
                    }
                )
            elif t_open > now_utc:
                upcoming.append(
                    {
                        "name": spec.name,
                        "open_utc": t_open.isoformat(),
                        "close_utc": t_close.isoformat(),
                        "open_ms": int(t_open.timestamp() * 1000),
                        "close_ms": int(t_close.timestamp() * 1000),
                        "countdown_sec": int((t_open - now_utc).total_seconds()),
                    }
                )

    upcoming.sort(key=lambda x: x["open_ms"])
    next_sess = upcoming[0]

    # Determine primary active session (most recently opened if overlap)
    if active:
        active.sort(key=lambda x: x["open_ms"])
        primary_active = active[-1]
        active_label = " + ".join(a["name"] for a in active) + (" Overlap" if len(active) > 1 else "")
    else:
        primary_active = None
        active_label = "Dead Zone (21:00–00:00 UTC)"

    return {
        "now_utc": now_utc.isoformat(),
        "now_ms": int(now_utc.timestamp() * 1000),
        "active_sessions": active,
        "primary_active": primary_active,
        "active_label": active_label,
        "is_overlap": len(active) > 1,
        "next_session": next_sess,
    }


def _classify_val(val: float, low_th: float, high_th: float, names: tuple[str, str, str]) -> str:
    if np.isnan(val) or np.isnan(low_th) or np.isnan(high_th):
        return "N/A"
    if val <= low_th:
        return names[0]
    if val >= high_th:
        return names[2]
    return names[1]


class RealtimeRegimeEngine:
    """Stateful real-time detector caching trailing Parquet bars & locked model artifacts."""

    def __init__(self, parquet_dir: Path = DATA_PARQUET_DIR, artifacts_dir: Path = ARTIFACTS_DIR):
        self.parquet_dir = parquet_dir
        self.artifacts_dir = artifacts_dir
        self.http = _make_http_session()
        self._lock = threading.Lock()
        self._last_payload: dict[str, Any] | None = None
        self._last_fetch_mono: float = 0.0
        self.cache_ttl_sec: float = 20.0

        # Cached trailing 5m bars, funding, metrics, and loaded artifacts per symbol
        self.base_5m: dict[str, pd.DataFrame] = {}
        self.base_funding: dict[str, pd.DataFrame] = {}
        self.base_metrics: dict[str, pd.DataFrame] = {}
        self.models: dict[str, dict[str, Any]] = {}

        self._load_initial_state()

    def _load_initial_state(self) -> None:
        now_ms = int(time.time() * 1000)
        bootstrap_start_ms = now_ms - 100 * 24 * 3600 * 1000  # 100 days covers 252+ sessions if no local Parquet

        for sym in SYMBOLS:
            pq_path = self.parquet_dir / sym / f"{sym}_merged.parquet"
            if pq_path.exists():
                df_m1 = pd.read_parquet(
                    pq_path,
                    columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "taker_buy_base"],
                )
                max_ot = int(df_m1["open_time"].max())
                cutoff_ot = max_ot - LOOKBACK_DAYS_PARQUET * 24 * 3600 * 1000
                df_m1 = df_m1[df_m1["open_time"] >= cutoff_ot].sort_values("open_time").drop_duplicates("open_time")

                tmp = df_m1.copy()
                tmp["dt"] = pd.to_datetime(tmp["open_time"], unit="ms", utc=True)
                tmp = tmp.set_index("dt")
                df_5m = tmp.resample("5min", label="left", closed="left").agg(
                    open_time=("open_time", "first"),
                    open=("open", "first"),
                    high=("high", "max"),
                    low=("low", "min"),
                    close=("close", "last"),
                    volume=("volume", "sum"),
                    close_time=("close_time", "last"),
                    taker_buy_base=("taker_buy_base", "sum"),
                ).dropna(subset=["open", "close"]).reset_index(drop=True)
                df_5m["open_time"] = df_5m["open_time"].astype("int64")
                df_5m["close_time"] = df_5m["close_time"].astype("int64")
                self.base_5m[sym] = df_5m
                hist_cutoff = cutoff_ot
            else:
                print(f"[Realtime] No local Parquet for {sym}; bootstrapping trailing 100d 5m bars from Binance API...", flush=True)
                self.base_5m[sym] = self._fetch_live_5m_delta(sym, bootstrap_start_ms, now_ms)
                hist_cutoff = bootstrap_start_ms

            # Funding & metrics for BTCUSDT / ETHUSDT (local Parquet or live API bootstrap)
            f_path = self.parquet_dir / sym / f"{sym}_funding.parquet"
            m_path = self.parquet_dir / sym / f"{sym}_metrics.parquet"
            if f_path.exists():
                fdf = pd.read_parquet(f_path)
                self.base_funding[sym] = fdf[fdf["calc_time"] >= hist_cutoff].reset_index(drop=True)
            elif sym in ("BTCUSDT", "ETHUSDT"):
                self.base_funding[sym] = self._fetch_live_funding_delta(sym, bootstrap_start_ms)

            if m_path.exists():
                mdf = pd.read_parquet(m_path)
                self.base_metrics[sym] = mdf[mdf["ts_ms"] >= hist_cutoff].reset_index(drop=True)
            elif sym in ("BTCUSDT", "ETHUSDT"):
                self.base_metrics[sym] = self._fetch_live_metrics(sym)

            # Load locked production artifacts (PAXGUSDT = Gold Hybrid!)
            if sym == "PAXGUSDT":
                eff_art = joblib.load(self.artifacts_dir / "paxgusdt_efficiency_model.joblib")
                vol_art = joblib.load(self.artifacts_dir / "gold_cluster_uniform_volatility_model.joblib")
                self.models[sym] = {
                    "mode": "gold_hybrid",
                    "eff_art": eff_art,
                    "vol_art": vol_art,
                    "eff_status": "ACTIVE",
                    "vol_status": "ACTIVE",
                    "eff_source": "paxgusdt_standalone",
                    "vol_source": "gold_cluster_uniform",
                }
            else:
                eff_art = joblib.load(self.artifacts_dir / f"{sym.lower()}_efficiency_model.joblib")
                vol_art = joblib.load(self.artifacts_dir / f"{sym.lower()}_volatility_model.joblib")
                self.models[sym] = {
                    "mode": "standalone",
                    "eff_art": eff_art,
                    "vol_art": vol_art,
                    "eff_status": "DISABLED" if sym == "ETHUSDT" else "ACTIVE",
                    "vol_status": "ACTIVE",
                    "eff_source": f"{sym.lower()}_standalone",
                    "vol_source": f"{sym.lower()}_standalone",
                }

    def _fetch_live_5m_delta(self, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        rows = []
        cur = start_ms
        while cur < end_ms:
            r = self.http.get(
                f"{FAPI_BASE}/fapi/v1/klines",
                params={"symbol": symbol, "interval": "5m", "startTime": cur, "limit": 1500},
                timeout=12,
            )
            r.raise_for_status()
            batch = r.json()
            if not batch:
                break
            rows.extend(batch)
            last_ot = int(batch[-1][0])
            if last_ot <= cur or len(batch) < 1500:
                break
            cur = last_ot + 5 * 60 * 1000

        if not rows:
            return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "taker_buy_base"])

        df = pd.DataFrame(
            [
                {
                    "open_time": int(k[0]),
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                    "close_time": int(k[6]),
                    "taker_buy_base": float(k[9]),
                }
                for k in rows
            ]
        )
        return df

    def _fetch_live_ticker_meta(self, symbol: str) -> dict[str, Any]:
        t24 = self.http.get(f"{FAPI_BASE}/fapi/v1/ticker/24hr", params={"symbol": symbol}, timeout=10).json()
        prem = self.http.get(f"{FAPI_BASE}/fapi/v1/premiumIndex", params={"symbol": symbol}, timeout=10).json()
        oi = self.http.get(f"{FAPI_BASE}/fapi/v1/openInterest", params={"symbol": symbol}, timeout=10).json()
        return {
            "last_price": float(t24.get("lastPrice", prem.get("markPrice", 0.0))),
            "mark_price": float(prem.get("markPrice", 0.0)),
            "change_24h_pct": float(t24.get("priceChangePercent", 0.0)),
            "quote_vol_24h_usd": float(t24.get("quoteVolume", 0.0)),
            "live_funding_rate": float(prem.get("lastFundingRate", 0.0)),
            "next_funding_time_ms": int(prem.get("nextFundingTime", 0)),
            "live_open_interest": float(oi.get("openInterest", 0.0)),
        }

    def _fetch_live_funding_delta(self, symbol: str, start_ms: int) -> pd.DataFrame:
        r = self.http.get(
            f"{FAPI_BASE}/fapi/v1/fundingRate",
            params={"symbol": symbol, "startTime": start_ms, "limit": 1000},
            timeout=10,
        )
        r.raise_for_status()
        data = r.json()
        if not data:
            return pd.DataFrame(columns=["calc_time", "last_funding_rate"])
        return pd.DataFrame(
            [{"calc_time": int(x["fundingTime"]), "last_funding_rate": float(x["fundingRate"])} for x in data]
        )

    def _fetch_live_metrics(self, symbol: str) -> pd.DataFrame:
        r_oi = self.http.get(
            f"{FAPI_BASE}/futures/data/openInterestHist",
            params={"symbol": symbol, "period": "5m", "limit": 500},
            timeout=10,
        )
        r_oi.raise_for_status()
        oi_data = r_oi.json()

        r_ls = self.http.get(
            f"{FAPI_BASE}/futures/data/topLongShortPositionRatio",
            params={"symbol": symbol, "period": "5m", "limit": 500},
            timeout=10,
        )
        r_ls.raise_for_status()
        ls_data = r_ls.json()

        if not oi_data:
            return pd.DataFrame(columns=["ts_ms", "sum_open_interest", "sum_toptrader_long_short_ratio"])

        df_oi = pd.DataFrame(
            [{"ts_ms": int(x["timestamp"]), "sum_open_interest": float(x["sumOpenInterest"])} for x in oi_data]
        )
        df_ls = pd.DataFrame(
            [{"ts_ms": int(x["timestamp"]), "sum_toptrader_long_short_ratio": float(x["longShortRatio"])} for x in ls_data]
        )
        merged = pd.merge_asof(
            df_oi.sort_values("ts_ms"),
            df_ls.sort_values("ts_ms"),
            on="ts_ms",
            direction="nearest",
            tolerance=600_000,
        )
        return merged

    def _predict_row(self, art: dict[str, Any], row_df: pd.DataFrame, symbol: str, source: str) -> dict[str, Any]:
        # Fill any residual NaN/Inf defensively so LogisticRegression never raises on edge-case windows
        safe_df = row_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if "normalizer" in art and "winner_clf" in art:
            X = np.nan_to_num(art["normalizer"].transform_df(symbol, safe_df), nan=0.0, posinf=0.0, neginf=0.0)
            probs = art["winner_clf"].predict_proba(X)[0]
            mname = art["winner_arch"]
            n_feat = len(art["feature_cols"])
        else:
            cols = art["winner_features"]
            X = np.nan_to_num(safe_df[cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            probs = art["winner_model"].predict_proba(X)[0]
            mname = art["winner_name"]
            n_feat = len(cols)

        pred_idx = int(np.argmax(probs))
        gauge = float(round((probs[2] - probs[0] + 1.0) * 50.0, 2))
        return {
            "source": source,
            "model_used": mname,
            "n_features": n_feat,
            "predicted_class": art["class_names"][pred_idx],
            "gauge_score_0_100": gauge,
            "probabilities": {art["class_names"][i]: round(float(probs[i]), 4) for i in range(3)},
        }

    def _detect_pair(self, symbol: str, now_utc: pd.Timestamp, clock: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        now_ms = clock["now_ms"]
        base_df = self.base_5m[symbol]
        last_base_ot = int(base_df["open_time"].max())
        live_err: str | None = None

        # Fetch live 5m delta bars up to NOW and stitch seamlessly (graceful fallback to local Parquet if blocked/offline)
        try:
            delta_df = self._fetch_live_5m_delta(symbol, last_base_ot + 5 * 60 * 1000, now_ms)
            if not delta_df.empty:
                df_5m = pd.concat([base_df, delta_df], ignore_index=True)
                df_5m = df_5m.sort_values("open_time").drop_duplicates("open_time", keep="last").reset_index(drop=True)
                keep_from = now_ms - LOOKBACK_DAYS_PARQUET * 24 * 3600 * 1000
                self.base_5m[symbol] = df_5m[df_5m["open_time"] >= keep_from].reset_index(drop=True)
            else:
                df_5m = base_df
            ticker = self._fetch_live_ticker_meta(symbol)
        except Exception as exc:
            live_err = f"{type(exc).__name__}: {exc}"
            df_5m = base_df
            last_px = float(df_5m["close"].iloc[-1])
            ref_24h_idx = max(0, len(df_5m) - 288)
            px_24h = float(df_5m["close"].iloc[ref_24h_idx])
            chg_24h = (last_px - px_24h) / px_24h * 100.0 if px_24h > 0 else 0.0
            qvol_24h = float((df_5m["volume"].iloc[ref_24h_idx:] * df_5m["close"].iloc[ref_24h_idx:]).sum())
            f_cached = self.base_funding.get(symbol)
            m_cached = self.base_metrics.get(symbol)
            ticker = {
                "last_price": last_px,
                "mark_price": last_px,
                "change_24h_pct": chg_24h,
                "quote_vol_24h_usd": qvol_24h,
                "live_funding_rate": float(f_cached["last_funding_rate"].iloc[-1]) if f_cached is not None and len(f_cached) else 0.0,
                "next_funding_time_ms": 0,
                "live_open_interest": float(m_cached["sum_open_interest"].iloc[-1]) if m_cached is not None and len(m_cached) else 0.0,
            }

        # Build completed sessions up to NOW + walk-forward 252-session thresholds
        df_sessions = build_session_dataset(df_5m, timeframe="5min", min_completeness=0.80)

        # Attach live funding + metrics if this pair uses futures features
        m_cfg = self.models[symbol]
        needs_futures = bool(
            m_cfg["eff_art"].get("requires_futures_features") or m_cfg["vol_art"].get("requires_futures_features")
        )
        df_funding = None
        df_metrics = None
        if needs_futures:
            bf = self.base_funding[symbol]
            bm = self.base_metrics[symbol]
            if live_err is None:
                try:
                    f_delta = self._fetch_live_funding_delta(symbol, int(bf["calc_time"].max()) + 1)
                    df_funding = pd.concat([bf, f_delta], ignore_index=True).sort_values("calc_time").drop_duplicates("calc_time").reset_index(drop=True)
                    self.base_funding[symbol] = df_funding.tail(400).reset_index(drop=True)

                    m_live = self._fetch_live_metrics(symbol)
                    df_metrics = pd.concat([bm[["ts_ms", "sum_open_interest", "sum_toptrader_long_short_ratio"]], m_live], ignore_index=True)
                    df_metrics = df_metrics.sort_values("ts_ms").drop_duplicates("ts_ms", keep="last").reset_index(drop=True)
                    self.base_metrics[symbol] = df_metrics.tail(35_000).reset_index(drop=True)
                except Exception as exc:
                    live_err = f"{type(exc).__name__}: {exc}"
                    df_funding = bf
                    df_metrics = bm[["ts_ms", "sum_open_interest", "sum_toptrader_long_short_ratio"]]
            else:
                df_funding = bf
                df_metrics = bm[["ts_ms", "sum_open_interest", "sum_toptrader_long_short_ratio"]]

            df_sessions = attach_futures_features(df_sessions, df_5m, df_funding, df_metrics)

        df_lab = add_walkforward_labels(df_sessions)

        # Compute live locked 252-session thresholds from the 252 most recent COMPLETED sessions (target_close <= now_ms)
        comp = df_sessions[df_sessions["target_close"] <= now_ms].sort_values("target_close")
        tail_252 = comp.tail(THRESHOLD_WINDOW)
        er_p33, er_p67 = np.nanquantile(tail_252["target_er"].to_numpy(), [THRESHOLD_LOW_Q, THRESHOLD_HIGH_Q])
        rv_p33, rv_p67 = np.nanquantile(tail_252["target_rv"].to_numpy(), [THRESHOLD_LOW_Q, THRESHOLD_HIGH_Q])
        locked_th = {
            "er_p33": round(float(er_p33), 6),
            "er_p67": round(float(er_p67), 6),
            "rv_p33": round(float(rv_p33), 6),
            "rv_p67": round(float(rv_p67), 6),
        }

        # --- Helper to build live feature row for any target session S (current or next) strictly using bars < cutoff_ms ---
        open_times = df_5m["open_time"].to_numpy(dtype=np.int64)
        opens = df_5m["open"].to_numpy(dtype=np.float64)
        highs = df_5m["high"].to_numpy(dtype=np.float64)
        lows = df_5m["low"].to_numpy(dtype=np.float64)
        closes = df_5m["close"].to_numpy(dtype=np.float64)
        volumes = df_5m["volume"].to_numpy(dtype=np.float64)
        taker_buy = df_5m["taker_buy_base"].to_numpy(dtype=np.float64)

        def _build_live_feature_row(sess_name: str, t_open_ms: int, cutoff_ms: int) -> tuple[pd.DataFrame, dict[str, Any]]:
            spec = SESSION_BY_NAME[sess_name]
            day_ms = 24 * 3600 * 1000
            hour_ms = 3600 * 1000
            d_ms = (t_open_ms // day_ms) * day_ms
            obs_start = d_ms + spec.obs_day_offset * day_ms + spec.obs_start_hour * hour_ms
            obs_end = min(d_ms + spec.obs_day_offset * day_ms + spec.obs_end_hour * hour_ms, cutoff_ms)

            i0 = int(np.searchsorted(open_times, obs_start, side="left"))
            i1 = int(np.searchsorted(open_times, obs_end, side="left"))
            obs_bars_collected = max(0, i1 - i0)
            expected_obs_bars = (spec.obs_end_hour - spec.obs_start_hour) * 12

            # Ensure >= 24 closed 5m bars so Hurst (>=20) and Fractal Dim (>=16) never return NaN
            if (i1 - i0) < 24:
                if i1 == 0 or i1 <= i0:
                    i1 = int(np.searchsorted(open_times, cutoff_ms, side="left"))
                i0 = max(0, i1 - 24)

            feats = extract_window_features(opens[i0:i1], highs[i0:i1], lows[i0:i1], closes[i0:i1], volumes[i0:i1])

            # Scale volume_sum proportionally to expected session length when window is partial
            used_completeness = min(1.0, (i1 - i0) / max(1, expected_obs_bars))
            if 0.05 < used_completeness < 0.95:
                feats["volume_sum"] = feats["volume_sum"] / used_completeness
            obs_completeness = min(1.0, obs_bars_collected / max(1, expected_obs_bars))

            # Historical causal features strictly from completed sessions <= cutoff_ms
            comp_before = df_sessions[df_sessions["target_close"] <= cutoff_ms].sort_values("target_close")
            prev_close_px = float(comp_before["session_close_price"].iloc[-1])
            last_px = float(closes[max(0, int(np.searchsorted(open_times, cutoff_ms, side="left")) - 1)])
            feats["inter_session_gap"] = (last_px - prev_close_px) / prev_close_px if prev_close_px > 0 else 0.0
            feats["rolling_mean_er"] = float(comp_before["target_er"].tail(ROLLING_ER_WINDOW).mean())

            same_hist = df_sessions[(df_sessions["session"] == sess_name) & (df_sessions["target_close"] <= cutoff_ms)]
            vol_tail = same_hist["volume_sum"].tail(VOLUME_ZSCORE_WINDOW)
            v_mean = float(vol_tail.mean())
            v_std = float(vol_tail.std(ddof=1))
            feats["volume_zscore"] = (feats["volume_sum"] - v_mean) / v_std if v_std > 1e-12 else 0.0
            feats["er_same_session_lag1"] = float(same_hist["target_er"].iloc[-1]) if len(same_hist) else feats["rolling_mean_er"]

            dt_open = pd.Timestamp(t_open_ms, unit="ms", tz="UTC")
            dow = dt_open.day_of_week
            feats["dow_sin"] = math.sin(2.0 * math.pi * dow / 7.0)
            feats["dow_cos"] = math.cos(2.0 * math.pi * dow / 7.0)
            feats["sess_asia"] = 1.0 if sess_name == "Asia" else 0.0
            feats["sess_london"] = 1.0 if sess_name == "London" else 0.0
            feats["sess_ny"] = 1.0 if sess_name == "NY" else 0.0

            if needs_futures and df_funding is not None and df_metrics is not None:
                f_pre = df_funding[df_funding["calc_time"] < cutoff_ms]
                f_val = float(f_pre["last_funding_rate"].iloc[-1]) if len(f_pre) else ticker["live_funding_rate"]
                f_tail = f_pre["last_funding_rate"].iloc[:-1].tail(90)
                f_std = float(f_tail.std(ddof=1)) if len(f_tail) >= 10 else 0.0
                feats["funding_last"] = f_val
                feats["funding_abs"] = abs(f_val)
                feats["funding_zscore_30d"] = (f_val - float(f_tail.mean())) / f_std if f_std > 1e-12 else 0.0

                m_pre = df_metrics[df_metrics["ts_ms"] < cutoff_ms]
                oi_e = float(m_pre["sum_open_interest"].iloc[-1]) if len(m_pre) else ticker["live_open_interest"]
                ls_e = float(m_pre["sum_toptrader_long_short_ratio"].iloc[-1]) if len(m_pre) else 1.0
                feats["ls_ratio_imbalance"] = abs(math.log(max(ls_e, 1e-6)))

                m_start = m_pre[m_pre["ts_ms"] >= obs_start]
                oi_s = float(m_start["sum_open_interest"].iloc[0]) if len(m_start) else oi_e
                oi_chg = (oi_e - oi_s) / oi_s if oi_s > 0 else 0.0
                feats["oi_change_pct"] = oi_chg
                feats["oi_change_abs_pct"] = abs(oi_chg)

                m_24 = m_pre[m_pre["ts_ms"] >= cutoff_ms - day_ms]
                oi_24_start = float(m_24["sum_open_interest"].iloc[0]) if len(m_24) else oi_e
                feats["oi_24h_change_pct"] = (oi_e - oi_24_start) / oi_24_start if oi_24_start > 0 else 0.0

                # 30d OI z-score from metrics history
                m_30d = m_pre[m_pre["ts_ms"] >= cutoff_ms - 30 * day_ms]["sum_open_interest"]
                oi_std = float(m_30d.std(ddof=1)) if len(m_30d) >= 50 else 0.0
                feats["oi_zscore_30d"] = (oi_e - float(m_30d.mean())) / oi_std if oi_std > 1e-12 else 0.0

                v_sum_raw = float(np.sum(volumes[i0:i1]))
                tb_ratio = float(np.sum(taker_buy[i0:i1])) / v_sum_raw if v_sum_raw > 0 else 0.5
                feats["taker_imbalance_abs"] = abs(tb_ratio - 0.5)

            meta = {
                "obs_bars": int(obs_bars_collected),
                "expected_obs_bars": int(expected_obs_bars),
                "obs_completeness_pct": round(obs_completeness * 100.0, 1),
            }
            return pd.DataFrame([feats]), meta

        # 1. LIVE CURRENT SESSION INTRABAR MONITOR + LOCKED PRE-OPEN FORECAST FOR CURRENT SESSION
        primary_active = clock["primary_active"]
        current_session_live: dict[str, Any] | None = None
        if primary_active is not None:
            cs_open = primary_active["open_ms"]
            ci0 = int(np.searchsorted(open_times, cs_open, side="left"))
            ci1 = int(np.searchsorted(open_times, now_ms, side="right"))
            if ci1 - ci0 >= 3:
                c_close = closes[ci0:ci1]
                c_open = opens[ci0:ci1]
                c_high = highs[ci0:ci1]
                c_low = lows[ci0:ci1]
                c_vol = volumes[ci0:ci1]
                c_lr = np.diff(np.log(np.maximum(c_close, 1e-12)))
                live_er = float(compute_efficiency_ratio(c_close))
                live_rv = float(compute_realized_volatility(c_lr))
                live_feats = extract_window_features(c_open, c_high, c_low, c_close, c_vol)
                sess_ret_pct = float((c_close[-1] - c_open[0]) / c_open[0] * 100.0)
            else:
                live_er, live_rv, sess_ret_pct = np.nan, np.nan, 0.0
                live_feats = {"hurst_exponent": np.nan, "shannon_entropy": np.nan, "session_range_pct": 0.0}

            # Also compute what the locked pre-open model predicted right before cs_open!
            cur_pre_df, _ = _build_live_feature_row(primary_active["name"], cs_open, cs_open)
            cur_pre_eff = self._predict_row(m_cfg["eff_art"], cur_pre_df, symbol, m_cfg["eff_source"])
            cur_pre_vol = self._predict_row(m_cfg["vol_art"], cur_pre_df, symbol, m_cfg["vol_source"])

            current_session_live = {
                "session": primary_active["name"],
                "open_utc": primary_active["open_utc"],
                "close_utc": primary_active["close_utc"],
                "progress_pct": primary_active["progress_pct"],
                "bars_elapsed_5m": int(max(0, ci1 - ci0)),
                "session_return_pct": round(sess_ret_pct, 3),
                "live_er": None if np.isnan(live_er) else round(live_er, 5),
                "live_er_regime": _classify_val(live_er, er_p33, er_p67, EFFICIENCY_CLASSES),
                "live_rv": None if np.isnan(live_rv) else round(live_rv, 6),
                "live_rv_regime": _classify_val(live_rv, rv_p33, rv_p67, VOLATILITY_CLASSES),
                "live_range_pct": round(float(live_feats.get("session_range_pct", 0.0)) * 100.0, 3),
                "live_hurst": None if np.isnan(live_feats.get("hurst_exponent", np.nan)) else round(float(live_feats["hurst_exponent"]), 3),
                "live_entropy": None if np.isnan(live_feats.get("shannon_entropy", np.nan)) else round(float(live_feats["shannon_entropy"]), 3),
                "pre_open_forecast": {
                    "efficiency": cur_pre_eff,
                    "volatility": cur_pre_vol,
                },
            }

        # 2. NEXT UPCOMING SESSION LIVE PRE-OPEN FORECAST
        nxt = clock["next_session"]
        nxt_df, nxt_meta = _build_live_feature_row(nxt["name"], nxt["open_ms"], now_ms)
        nxt_eff = self._predict_row(m_cfg["eff_art"], nxt_df, symbol, m_cfg["eff_source"])
        nxt_vol = self._predict_row(m_cfg["vol_art"], nxt_df, symbol, m_cfg["vol_source"])
        lock_status = "READY_PRE_OPEN_LOCK" if nxt["countdown_sec"] <= 600 else "LIVE_PREVIEW_UPDATING"
        clean_features = {
            k: (None if (v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))) else round(float(v), 8))
            for k, v in nxt_df.iloc[0].to_dict().items()
        }

        return (
            {
                "symbol": symbol,
                "model_mode": m_cfg["mode"],
                "eff_status": m_cfg["eff_status"],
                "vol_status": m_cfg["vol_status"],
                "last_bar_utc": pd.Timestamp(int(df_5m["open_time"].iloc[-1]), unit="ms", tz="UTC").isoformat(),
                "ticker": ticker,
                "locked_252_thresholds": locked_th,
                "current_session_live": current_session_live,
                "next_session_forecast": {
                    "session": nxt["name"],
                    "target_open_utc": nxt["open_utc"],
                    "countdown_sec": nxt["countdown_sec"],
                    "lock_status": lock_status,
                    **nxt_meta,
                    "features": clean_features,
                    "efficiency": nxt_eff,
                    "volatility": nxt_vol,
                },
            },
            live_err,
        )

    def get_realtime_snapshot(self, force: bool = False) -> dict[str, Any]:
        with self._lock:
            now_mono = time.monotonic()
            if not force and self._last_payload is not None and (now_mono - self._last_fetch_mono) < self.cache_ttl_sec:
                return self._last_payload

            # Sync exact UTC time with Binance server (fallback to local UTC)
            try:
                srv_ms = int(self.http.get(f"{FAPI_BASE}/fapi/v1/time", timeout=6).json()["serverTime"])
                now_utc = pd.Timestamp(srv_ms, unit="ms", tz="UTC")
            except Exception:
                now_utc = pd.Timestamp(datetime.now(timezone.utc))

            clock = get_session_clock_state(now_utc)
            pairs_out = {}
            errors = []
            for sym in SYMBOLS:
                res, err = self._detect_pair(sym, now_utc, clock)
                pairs_out[sym] = res
                if err:
                    errors.append(f"{sym}: {err}")

            if errors:
                payload = {
                    "status": "OFFLINE_FALLBACK",
                    "warning": (
                        "Koneksi ke fapi.binance.com diblokir ISP/DNS atau offline (SSLError/Network). "
                        "Menampilkan data Parquet lokal terakhir — aktifkan VPN/Cloudflare WARP atau jalankan di VPS luar negeri untuk feed live."
                    ),
                    "server_time_utc": now_utc.isoformat(),
                    "clock": clock,
                    "pairs": pairs_out,
                }
            else:
                payload = {
                    "status": "LIVE",
                    "server_time_utc": now_utc.isoformat(),
                    "clock": clock,
                    "pairs": pairs_out,
                }
            self._last_payload = payload
            self._last_fetch_mono = time.monotonic()
            return payload
