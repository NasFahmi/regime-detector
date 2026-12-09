"""Convert Dukascopy XAUUSD M1 CSV files into standard UTC Parquet schema matching Binance klines."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DATA_PARQUET_DIR, PROJECT_ROOT

RAW_XAUUSD_DIR = PROJECT_ROOT / "data" / "raw-data" / "XAUUSD"
OUT_XAUUSD_DIR = DATA_PARQUET_DIR / "XAUUSD"


def convert_dukascopy_xauusd(raw_dir: Path = RAW_XAUUSD_DIR, out_dir: Path = OUT_XAUUSD_DIR) -> Path:
    csv_files = sorted(raw_dir.glob("XAUUSD_M1_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No XAUUSD_M1_*.csv files found in {raw_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        dt = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str), format="%Y.%m.%d %H:%M:%S", utc=True)
        # Convert UTC timestamps to integer milliseconds robustly across pandas 2/3 datetime resolutions
        open_time_ms = (dt.astype("int64") // (10**6 if dt.dtype.unit == "ns" else (10**3 if dt.dtype.unit == "us" else 1))).astype("int64")
        close_time_ms = open_time_ms + 59_999

        out = pd.DataFrame(
            {
                "open_time": open_time_ms,
                "open": df["Open"].astype("float64"),
                "high": df["High"].astype("float64"),
                "low": df["Low"].astype("float64"),
                "close": df["Close"].astype("float64"),
                "volume": df["Volume"].astype("float64"),
                "close_time": close_time_ms,
                "quote_volume": (df["Volume"].astype("float64") * df["Close"].astype("float64")),
                "trades": 0,
            }
        )
        out["trades"] = out["trades"].astype("int64")
        frames.append(out)

        per_file_pq = out_dir / f"{csv_path.stem}.parquet"
        out.to_parquet(per_file_pq, engine="pyarrow", compression="snappy", index=False)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("open_time").drop_duplicates(subset=["open_time"]).reset_index(drop=True)
    merged_path = out_dir / "XAUUSD_merged.parquet"
    combined.to_parquet(merged_path, engine="pyarrow", compression="snappy", index=False)

    t0 = pd.to_datetime(combined["open_time"].min(), unit="ms", utc=True)
    t1 = pd.to_datetime(combined["open_time"].max(), unit="ms", utc=True)
    sz_mb = merged_path.stat().st_size / (1024 * 1024)
    print(f"[XAUUSD] Converted {len(csv_files)} CSVs -> {merged_path} ({len(combined):,} rows | {t0} -> {t1} | {sz_mb:.1f} MB)")
    return merged_path


if __name__ == "__main__":
    convert_dukascopy_xauusd()
