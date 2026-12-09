"""Sync local Parquet datasets from last stored bar up to LIVE NOW (2026-12-09+) via Binance USD-M Futures API."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from src.config import DATA_PARQUET_DIR

FAPI_BASE = "https://fapi.binance.com"
ALL_BINANCE_SYMBOLS = ("PAXGUSDT", "XAUUSDT", "XAUTUSDT", "BTCUSDT", "ETHUSDT")
FUTURES_METRICS_SYMBOLS = ("BTCUSDT", "ETHUSDT")


def _session() -> requests.Session:
    s = requests.Session()
    ad = HTTPAdapter(pool_connections=12, pool_maxsize=12, max_retries=3)
    s.mount("https://", ad)
    s.headers.update({"User-Agent": "Mozilla/5.0 (RegimeDetector-Sync/1.0)"})
    return s


def sync_m1_klines(http: requests.Session, symbol: str, now_ms: int) -> None:
    pq_path = DATA_PARQUET_DIR / symbol / f"{symbol}_merged.parquet"
    df_old = pd.read_parquet(pq_path)
    last_ot = int(df_old["open_time"].max())
    start_ms = last_ot + 60_000

    rows = []
    cur = start_ms
    # Only include CLOSED M1 bars (close_time < now_ms)
    while cur + 60_000 <= now_ms:
        r = http.get(
            f"{FAPI_BASE}/fapi/v1/klines",
            params={"symbol": symbol, "interval": "1m", "startTime": cur, "limit": 1500},
            timeout=15,
        )
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        for k in batch:
            if int(k[6]) < now_ms:
                rows.append(
                    {
                        "open_time": int(k[0]),
                        "open": float(k[1]),
                        "high": float(k[2]),
                        "low": float(k[3]),
                        "close": float(k[4]),
                        "volume": float(k[5]),
                        "close_time": int(k[6]),
                        "quote_volume": float(k[7]),
                        "trades": int(k[8]),
                        "taker_buy_base": float(k[9]),
                        "taker_buy_quote": float(k[10]),
                    }
                )
        last_batch_ot = int(batch[-1][0])
        if last_batch_ot <= cur or len(batch) < 1500:
            break
        cur = last_batch_ot + 60_000
        time.sleep(0.05)

    if not rows:
        print(f"[Sync M1] {symbol}: already up to date ({pd.to_datetime(last_ot, unit='ms', utc=True)})")
        return

    df_new = pd.DataFrame(rows)
    # Match exact columns of df_old
    for col in df_old.columns:
        if col not in df_new.columns:
            df_new[col] = 0
    df_new = df_new[df_old.columns]

    combined = pd.concat([df_old, df_new], ignore_index=True)
    combined = combined.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last").reset_index(drop=True)
    combined.to_parquet(pq_path, engine="pyarrow", compression="snappy", index=False)

    t0 = pd.to_datetime(int(combined["open_time"].min()), unit="ms", utc=True)
    t1 = pd.to_datetime(int(combined["open_time"].max()), unit="ms", utc=True)
    print(f"[Sync M1] {symbol}: +{len(df_new):,} new bars -> total {len(combined):,} ({t0} -> {t1})")


def sync_funding(http: requests.Session, symbol: str) -> None:
    pq_path = DATA_PARQUET_DIR / symbol / f"{symbol}_funding.parquet"
    df_old = pd.read_parquet(pq_path)
    last_ct = int(df_old["calc_time"].max())

    r = http.get(
        f"{FAPI_BASE}/fapi/v1/fundingRate",
        params={"symbol": symbol, "startTime": last_ct + 1, "limit": 1000},
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()
    if not data:
        print(f"[Sync Funding] {symbol}: already up to date")
        return

    df_new = pd.DataFrame(
        [
            {
                "calc_time": int(x["fundingTime"]),
                "funding_interval_hours": 8,
                "last_funding_rate": float(x["fundingRate"]),
            }
            for x in data
        ]
    )
    combined = pd.concat([df_old, df_new[df_old.columns]], ignore_index=True)
    combined = combined.sort_values("calc_time").drop_duplicates(subset=["calc_time"], keep="last").reset_index(drop=True)
    combined.to_parquet(pq_path, engine="pyarrow", compression="snappy", index=False)
    print(f"[Sync Funding] {symbol}: +{len(df_new)} settlements -> last={pd.to_datetime(int(combined['calc_time'].max()), unit='ms', utc=True)}")


def sync_metrics_daily_and_live(http: requests.Session, symbol: str) -> None:
    """Sync daily metrics ZIPs from Binance Vision (Dec 1..Dec 8) + live 5m REST hist up to NOW."""
    import io
    import zipfile
    from datetime import date, timedelta

    pq_path = DATA_PARQUET_DIR / symbol / f"{symbol}_metrics.parquet"
    df_old = pd.read_parquet(pq_path)
    last_ts = int(df_old["ts_ms"].max())
    start_day = pd.to_datetime(last_ts, unit="ms", utc=True).date()
    today = pd.Timestamp.now(tz="UTC").date()

    frames = [df_old]
    cur = start_day
    added_zip = 0
    while cur <= today:
        url = f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{cur.isoformat()}.zip"
        r = http.get(url, timeout=15)
        if r.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                with zf.open(zf.namelist()[0]) as fh:
                    df = pd.read_csv(
                        fh,
                        usecols=[
                            "create_time",
                            "sum_open_interest",
                            "sum_open_interest_value",
                            "count_toptrader_long_short_ratio",
                            "sum_toptrader_long_short_ratio",
                            "count_long_short_ratio",
                            "sum_taker_long_short_vol_ratio",
                        ],
                    )
            dt = pd.to_datetime(df["create_time"], utc=True)
            unit = dt.dtype.unit
            div = 10**6 if unit == "ns" else (10**3 if unit == "us" else 1)
            df["ts_ms"] = (dt.astype("int64") // div).astype("int64")
            df = df.drop(columns=["create_time"])
            frames.append(df[df_old.columns])
            added_zip += len(df)
        cur += timedelta(days=1)

    # Also stitch live REST 5m OI + L/S ratio for today (since Vision daily zip lags 1 day)
    r_oi = http.get(f"{FAPI_BASE}/futures/data/openInterestHist", params={"symbol": symbol, "period": "5m", "limit": 500}, timeout=12)
    r_ls = http.get(f"{FAPI_BASE}/futures/data/topLongShortPositionRatio", params={"symbol": symbol, "period": "5m", "limit": 500}, timeout=12)
    if r_oi.status_code == 200 and r_ls.status_code == 200:
        oi_d = r_oi.json()
        ls_d = r_ls.json()
        if oi_d and ls_d:
            d1 = pd.DataFrame([{"ts_ms": int(x["timestamp"]), "sum_open_interest": float(x["sumOpenInterest"]), "sum_open_interest_value": float(x["sumOpenInterestValue"])} for x in oi_d])
            d2 = pd.DataFrame([{"ts_ms": int(x["timestamp"]), "sum_toptrader_long_short_ratio": float(x["longShortRatio"])} for x in ls_d])
            m = pd.merge_asof(d1.sort_values("ts_ms"), d2.sort_values("ts_ms"), on="ts_ms", direction="nearest", tolerance=600_000)
            for col in df_old.columns:
                if col not in m.columns:
                    m[col] = float("nan")
            frames.append(m[df_old.columns])

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("ts_ms").drop_duplicates(subset=["ts_ms"], keep="last").reset_index(drop=True)
    combined.to_parquet(pq_path, engine="pyarrow", compression="snappy", index=False)
    print(f"[Sync Metrics] {symbol}: +{added_zip} vision rows + live REST -> last={pd.to_datetime(int(combined['ts_ms'].max()), unit='ms', utc=True)}")


def main() -> int:
    http = _session()
    now_ms = int(http.get(f"{FAPI_BASE}/fapi/v1/time", timeout=10).json()["serverTime"])
    print(f"[Sync] Binance Server UTC: {pd.to_datetime(now_ms, unit='ms', utc=True)}")

    for sym in ALL_BINANCE_SYMBOLS:
        sync_m1_klines(http, sym, now_ms)

    for sym in FUTURES_METRICS_SYMBOLS:
        sync_funding(http, sym)
        sync_metrics_daily_and_live(http, sym)

    print("[Sync] All Parquet datasets updated through LIVE NOW.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
