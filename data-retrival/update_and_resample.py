"""
Fetch the latest M1 bars from Binance API to fill the gap up to present,
and then resample to M5, M15, M30, H1, H4, D1.
"""

from __future__ import annotations

import argparse
import datetime
import sys
import time
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dyadix.data.resampler import resample_ohlcv

TARGET_TIMEFRAMES = ["M5", "M15", "M30", "H1", "H4", "D1"]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def update_m1_to_latest(symbol: str, parquet_path: Path | None = None) -> Path:
    symbol_upper = symbol.upper()
    symbol_lower = symbol.lower()
    m1_path = parquet_path or (PROCESSED_DIR / f"{symbol_lower}_m1.parquet")

    if not m1_path.exists():
        print(f"[ERROR] {m1_path} not found. Run scraper first.")
        sys.exit(1)

    df = pd.read_parquet(m1_path)
    required_flow = {"taker_buy_volume", "trades_count"}
    has_flow = required_flow.issubset(df.columns)
    if (not has_flow and not required_flow.isdisjoint(df.columns)) or (has_flow and df[list(required_flow)].isna().any().any()):
        raise ValueError(f"{m1_path} has incomplete taker data; rebuild from monthly CSVs before updating")
    last_ts = df["timestamp"].max()
    print(f"[INFO] Current {symbol_upper} M1 in parquet: {len(df):,} bars | {df['timestamp'].min()} -> {last_ts}")

    start_ms = int(last_ts.timestamp() * 1000) + 60000
    now_ms = int(time.time() * 1000)

    if start_ms >= now_ms:
        print("[INFO] Parquet is already up to date.")
        return m1_path

    print(f"[INFO] Fetching latest M1 bars from Binance Futures API since {last_ts}...")
    new_bars = []
    curr_start = start_ms

    while True:
        url = f"https://fapi.binance.com/fapi/v1/klines?symbol={symbol_upper}&interval=1m&startTime={curr_start}&limit=1500"
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            raise RuntimeError(f"M1 API request failed at {curr_start}: {e}") from e

        if not data or not isinstance(data, list) or len(data) == 0:
            break

        current_time_ms = int(time.time() * 1000)
        valid_bars_in_batch = 0
        for b in data:
            # b[0]=open_time, b[1]=open, b[2]=high, b[3]=low, b[4]=close, b[5]=volume, b[6]=close_time
            if b[6] > current_time_ms:
                # Still active candle, don't include unclosed candle
                continue
            new_bars.append({
                "timestamp": pd.to_datetime(b[0], unit="ms", utc=True),
                "open": float(b[1]),
                "high": float(b[2]),
                "low": float(b[3]),
                "close": float(b[4]),
                "volume": float(b[5]),
                "quote_volume": float(b[7]),
                "trades_count": int(b[8]),
                "taker_buy_volume": float(b[9]),
                "taker_buy_quote_volume": float(b[10]),
            })
            valid_bars_in_batch += 1

        if len(data) < 1500:
            break
        curr_start = data[-1][0] + 60000
        time.sleep(0.1)

    if new_bars:
        print(f"[INFO] Fetched {len(new_bars):,} additional bars from API.")
        df_new = pd.DataFrame(new_bars)
        if not has_flow:
            for col in ["open", "high", "low", "close", "volume"]:
                df_new[col] = df_new[col].astype("float32")
            df_new = df_new[df.columns]

        if df_new["timestamp"].iloc[0] != last_ts + pd.Timedelta(minutes=1) or (
                df_new["timestamp"].diff().dropna() != pd.Timedelta(minutes=1)).any():
            raise ValueError(f"Nonconsecutive new M1 timestamps in {m1_path}; refusing to save")

        df_combined = pd.concat([df, df_new], ignore_index=True)
        df_combined = df_combined.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        if has_flow and ((df_new["taker_buy_volume"] < 0) |
                (df_new["taker_buy_volume"] > df_new["volume"] + 1e-8)).any():
            raise ValueError(f"Invalid taker volume in {m1_path}; refusing to save")
        from dyadix.binance_m1 import write_parquet_atomically
        write_parquet_atomically(df_combined, m1_path)
        print(f"[SUCCESS] Updated {m1_path.name}: {len(df_combined):,} bars | {df_combined['timestamp'].min()} -> {df_combined['timestamp'].max()}")
    else:
        print("[INFO] No new completed bars found.")

    return m1_path


def resample_all_tfs(symbol: str, target_tfs: list[str] = TARGET_TIMEFRAMES):
    symbol_lower = symbol.lower()
    symbol_upper = symbol.upper()
    m1_path = PROCESSED_DIR / f"{symbol_lower}_m1.parquet"

    df_m1 = pd.read_parquet(m1_path)
    print(f"\n{'='*60}")
    print(f"[START] Resampling {symbol_upper} (Total M1: {len(df_m1):,} bars)")
    print(f"Range: {df_m1['timestamp'].min()} -> {df_m1['timestamp'].max()}")
    print(f"{'='*60}")

    for tf in target_tfs:
        t0 = time.time()
        resampled_df = resample_ohlcv(df_m1, timeframe=tf, include_closed_at=True)
        out_file = PROCESSED_DIR / f"{symbol_lower}_{tf.lower()}.parquet"
        resampled_df.to_parquet(out_file, compression="snappy", index=False)
        dur = time.time() - t0
        size_mb = out_file.stat().st_size / (1024 * 1024)
        print(
            f"  -> {tf:<4}: {len(resampled_df):>7,} bars | "
            f"{size_mb:>6.2f} MB | {out_file.name} ({dur:.2f}s) | "
            f"{resampled_df['timestamp'].min()} -> {resampled_df['timestamp'].max()}"
        )

    print(f"\n[ALL DONE] Resampling selesai untuk {symbol_upper}!\n")


def main():
    parser = argparse.ArgumentParser(description="Update M1 to latest and resample to M5..D1")
    parser.add_argument("--symbol", type=str, default="HYPEUSDT", help="Pair symbol, misal HYPEUSDT")
    parser.add_argument("--parquet-path", type=Path, default=None, help="Override M1 parquet path for staged updates")
    parser.add_argument("--m1-only", action="store_true", help="Update M1 without rebuilding timeframe caches")
    args = parser.parse_args()

    if args.parquet_path is not None and not args.m1_only:
        parser.error("--parquet-path requires --m1-only")
    update_m1_to_latest(args.symbol, parquet_path=args.parquet_path)
    if not args.m1_only:
        resample_all_tfs(args.symbol)


if __name__ == "__main__":
    main()
