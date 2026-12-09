"""Normalize checksum-verified Binance Vision funding CSVs for QVB replay."""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dyadix.binance_m1 import write_parquet_atomically


def prepare_funding(symbol: str, source: Path, output: Path) -> Path:
    files = sorted(source.glob(f"{symbol.upper()}-fundingRate-*.csv"))
    if not files:
        raise FileNotFoundError(f"No funding CSVs found in {source}")
    frames = []
    for path in files:
        df = pd.read_csv(path)
        needed = {"calc_time", "funding_interval_hours", "last_funding_rate"}
        if not needed.issubset(df.columns) or df[list(needed)].isna().any().any():
            raise ValueError(f"Incomplete funding file: {path}")
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)
    merged["timestamp"] = pd.to_datetime(merged["calc_time"], unit="ms", utc=True).dt.floor("min")
    merged["rate"] = pd.to_numeric(merged["last_funding_rate"], errors="raise")
    merged = merged[["timestamp", "rate", "funding_interval_hours"]].sort_values("timestamp")
    if merged["timestamp"].duplicated().any() or (merged["funding_interval_hours"] <= 0).any():
        raise ValueError("Duplicated or invalid funding settlement timestamps")
    if (merged["timestamp"].diff().dropna() > pd.Timedelta(hours=8)).any():
        raise ValueError("Funding gap exceeds eight hours")
    return write_parquet_atomically(merged.reset_index(drop=True), output)


def main():
    parser = argparse.ArgumentParser(description="Prepare Binance Vision USD-M funding history")
    parser.add_argument("--symbol", default="HYPEUSDT")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/funding/HYPEUSDT")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/hypeusdt_funding.parquet")
    args = parser.parse_args()
    path = prepare_funding(args.symbol, args.input_dir, args.output)
    print(f"Funding parquet: {path}")


if __name__ == "__main__":
    main()
