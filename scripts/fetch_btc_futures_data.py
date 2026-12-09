"""Fast parallel downloader & Parquet converter for BTCUSDT fundingRate (2020-01..2026-11) & 5m OI metrics (2020-09..2026-11)."""

from __future__ import annotations

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from src.config import DATA_PARQUET_DIR, PROJECT_ROOT

BASE_URL = "https://data.binance.vision/data/futures/um"
RAW_FUTURES_DIR = PROJECT_ROOT / "data" / "futures-history"


def _make_session(pool_size: int = 24) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=2)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "Mozilla/5.0 (RegimeDetector-Futures/1.0)"})
    return s


def _download_zip(session: requests.Session, url: str, dest: Path) -> tuple[str, Path | None]:
    if dest.exists() and dest.stat().st_size > 0:
        return ("skipped", dest)
    try:
        r = session.get(url, timeout=20)
        if r.status_code == 404:
            return ("missing_404", None)
        r.raise_for_status()
        # Quick integrity check: ensure valid zip
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            if not zf.namelist():
                return ("empty_zip", None)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        return ("downloaded", dest)
    except Exception:
        return ("failed", None)


def fetch_funding(symbol: str = "BTCUSDT", start_ym: str = "2020-01", end_ym: str = "2026-11", workers: int = 12) -> Path:
    y0, m0 = map(int, start_ym.split("-"))
    y1, m1 = map(int, end_ym.split("-"))
    months = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1

    dest_dir = RAW_FUTURES_DIR / "fundingRate" / symbol
    dest_dir.mkdir(parents=True, exist_ok=True)
    session = _make_session(workers + 4)

    jobs = [
        (f"{BASE_URL}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip", dest_dir / f"{symbol}-fundingRate-{ym}.zip")
        for ym in months
    ]
    counts = {"downloaded": 0, "skipped": 0, "missing_404": 0, "failed": 0}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_download_zip, session, u, p) for u, p in jobs]
        for fut in as_completed(futs):
            st, _ = fut.result()
            counts[st] = counts.get(st, 0) + 1

    frames = []
    for zp in sorted(dest_dir.glob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as fh:
                df = pd.read_csv(fh)
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    full["calc_time"] = pd.to_numeric(full["calc_time"], errors="coerce").astype("int64")
    full["last_funding_rate"] = pd.to_numeric(full["last_funding_rate"], errors="coerce").astype("float64")
    full = full.sort_values("calc_time").drop_duplicates(subset=["calc_time"]).reset_index(drop=True)

    out_pq = DATA_PARQUET_DIR / symbol / f"{symbol}_funding.parquet"
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(out_pq, engine="pyarrow", compression="snappy", index=False)
    t0 = pd.to_datetime(full["calc_time"].min(), unit="ms", utc=True)
    t1 = pd.to_datetime(full["calc_time"].max(), unit="ms", utc=True)
    print(f"[Funding] {symbol}: {counts} | {len(full):,} rows ({t0} -> {t1}) -> {out_pq}")
    return out_pq


def fetch_metrics(symbol: str = "BTCUSDT", start_day: str = "2020-09-01", end_day: str = "2026-11-30", workers: int = 16) -> Path:
    d0 = date.fromisoformat(start_day)
    d1 = date.fromisoformat(end_day)
    days = []
    cur = d0
    while cur <= d1:
        days.append(cur.isoformat())
        cur += timedelta(days=1)

    dest_dir = RAW_FUTURES_DIR / "metrics" / symbol
    dest_dir.mkdir(parents=True, exist_ok=True)
    session = _make_session(workers + 8)

    jobs = [
        (f"{BASE_URL}/daily/metrics/{symbol}/{symbol}-metrics-{ds}.zip", dest_dir / f"{symbol}-metrics-{ds}.zip")
        for ds in days
    ]
    counts = {"downloaded": 0, "skipped": 0, "missing_404": 0, "failed": 0}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_download_zip, session, u, p) for u, p in jobs]
        done = 0
        for fut in as_completed(futs):
            st, _ = fut.result()
            counts[st] = counts.get(st, 0) + 1
            done += 1
            if done % 500 == 0 or done == len(jobs):
                print(f"  [Metrics] progress: {done}/{len(jobs)} ({counts})")

    frames = []
    for zp in sorted(dest_dir.glob("*.zip")):
        try:
            with zipfile.ZipFile(zp) as zf:
                csv_name = zf.namelist()[0]
                with zf.open(csv_name) as fh:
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
            frames.append(df)
        except Exception:
            continue

    full = pd.concat(frames, ignore_index=True)
    dt = pd.to_datetime(full["create_time"], utc=True)
    unit = dt.dtype.unit
    div = 10**6 if unit == "ns" else (10**3 if unit == "us" else 1)
    full["ts_ms"] = (dt.astype("int64") // div).astype("int64")
    for col in (
        "sum_open_interest",
        "sum_open_interest_value",
        "count_toptrader_long_short_ratio",
        "sum_toptrader_long_short_ratio",
        "count_long_short_ratio",
        "sum_taker_long_short_vol_ratio",
    ):
        full[col] = pd.to_numeric(full[col], errors="coerce").astype("float64")

    full = full.drop(columns=["create_time"]).sort_values("ts_ms").drop_duplicates(subset=["ts_ms"]).reset_index(drop=True)

    out_pq = DATA_PARQUET_DIR / symbol / f"{symbol}_metrics.parquet"
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(out_pq, engine="pyarrow", compression="snappy", index=False)
    t0 = pd.to_datetime(full["ts_ms"].min(), unit="ms", utc=True)
    t1 = pd.to_datetime(full["ts_ms"].max(), unit="ms", utc=True)
    sz = out_pq.stat().st_size / (1024 * 1024)
    print(f"[Metrics] {symbol}: {counts} | {len(full):,} rows ({t0} -> {t1}, {sz:.1f} MB) -> {out_pq}")
    return out_pq


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch Binance USD-M fundingRate & 5m OI metrics.")
    parser.add_argument("--symbol", default="BTCUSDT", help="Futures symbol (default: BTCUSDT)")
    parser.add_argument("--start-ym", default="2020-01")
    parser.add_argument("--end-ym", default="2026-11")
    parser.add_argument("--start-day", default="2020-09-01")
    parser.add_argument("--end-day", default="2026-11-30")
    args = parser.parse_args()

    sym = args.symbol.upper()
    fetch_funding(sym, start_ym=args.start_ym, end_ym=args.end_ym)
    fetch_metrics(sym, start_day=args.start_day, end_day=args.end_day)
