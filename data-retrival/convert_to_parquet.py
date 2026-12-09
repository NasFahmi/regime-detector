"""
Generic converter: gabungkan CSV bulanan Binance M1 (12 kolom tanpa header)
menjadi satu parquet sorted + deduplicated.

Mirip scripts/prepare_btcusdt_data.py tapi generik untuk semua symbol.

Usage:
    python data-retrival/convert_to_parquet.py --symbol BTCUSDT
    python data-retrival/convert_to_parquet.py --symbol ETHUSDT --output data/processed/ethusdt_m1.parquet
    python data-retrival/convert_to_parquet.py --symbol BTCUSDT --input-dir data/BTCUSDT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dyadix.binance_m1 import build_complete_h1, convert_binance_m1_csvs


def convert(symbol: str, input_dir: Path | None = None, output_path: Path | None = None):
    symbol = symbol.upper()
    src_dir = input_dir or (PROJECT_ROOT / "data" / symbol)
    out_parquet = output_path or (PROJECT_ROOT / "data" / "processed" / f"{symbol.lower()}_m1.parquet")

    if not src_dir.exists():
        print(f"[ERROR] folder tidak ditemukan: {src_dir}")
        print(f"  jalankan dulu: python data-retrival/binance_futures_m1_scraper.py --symbols {symbol}")
        sys.exit(1)

    csv_files = sorted(src_dir.glob(f"{symbol}-1m-*.csv"))
    if not csv_files:
        # fallback: case-insensitive glob
        csv_files = sorted(src_dir.glob("*.csv"))
    if not csv_files:
        print(f"[ERROR] tidak ada CSV di {src_dir}")
        sys.exit(1)

    print(f"[INFO] Found {len(csv_files)} CSV untuk {symbol} di {src_dir}")
    print(f"  Range: {csv_files[0].name} -> {csv_files[-1].name}")
    print(f"  Output: {out_parquet}")

    convert_binance_m1_csvs(csv_files, out_parquet)
    print(f"[SUCCESS] {symbol} -> {out_parquet} ({out_parquet.stat().st_size / (1024 * 1024):.1f} MB)")
    return out_parquet


def parse_args():
    p = argparse.ArgumentParser(description="Convert Binance M1 monthly CSVs -> single parquet")
    p.add_argument("--symbol", "-s", required=True, help="Pair, mis: BTCUSDT")
    p.add_argument("--input-dir", type=str, default=None, help="Folder sumber CSV (default: data/{SYMBOL})")
    p.add_argument("--output", type=str, default=None, help="Path parquet output (default: data/processed/{symbol}_m1.parquet)")
    p.add_argument("--complete-h1-output", type=str, default=None,
                   help="Also build H1 indicator parquet from complete 60-minute hours")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    m1_path = convert(
        symbol=args.symbol,
        input_dir=Path(args.input_dir) if args.input_dir else None,
        output_path=Path(args.output) if args.output else None,
    )
    if args.complete_h1_output:
        h1_path = build_complete_h1(m1_path, Path(args.complete_h1_output))
        print(f"[SUCCESS] Complete H1 -> {h1_path}")
