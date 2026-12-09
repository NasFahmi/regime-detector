"""Convert Binance kline CSV files (e.g. data/BTCUSDT/*.csv) into Parquet under data/data-parquet/<SYMBOL>/."""

import argparse
from pathlib import Path
from typing import List, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_ROOT = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "data-parquet"

EXCLUDED_DIRS = {"data-parquet", "processed", "paper_trading", "fase2_microlive", "funding"}

BINANCE_KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]


def _has_header(csv_path: Path) -> bool:
    with csv_path.open("r", encoding="utf-8") as fh:
        first_line = fh.readline().strip()
    if not first_line:
        return False
    first_token = first_line.split(",", 1)[0].strip()
    try:
        int(first_token)
        return False
    except ValueError:
        return True


def read_binance_kline_csv(csv_path: Path) -> pd.DataFrame:
    """Read a Binance Vision kline CSV (with or without header) or resampled OHLCV CSV."""
    if _has_header(csv_path):
        df = pd.read_csv(csv_path)
        if len(df.columns) == 12:
            df.columns = BINANCE_KLINE_COLUMNS
    else:
        df = pd.read_csv(csv_path, header=None, names=BINANCE_KLINE_COLUMNS)

    for col in ("open_time", "close_time", "trades"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")
    for col in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"):
        if col in df.columns:
            df[col] = df[col].astype("float64")
    if "ignore" in df.columns:
        df = df.drop(columns=["ignore"])
    return df


def convert_symbol_dir(
    symbol: str,
    input_root: Path = DEFAULT_INPUT_ROOT,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    overwrite: bool = False,
    merge: bool = False,
) -> List[Path]:
    """Convert all CSV files in `input_root/<symbol>/` to `output_root/<symbol>/`."""
    src_dir = input_root / symbol
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    csv_files = sorted(src_dir.glob("*.csv"))
    if not csv_files:
        return []

    dst_dir = output_root / symbol
    dst_dir.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    merged_frames: List[pd.DataFrame] = []

    for csv_path in csv_files:
        pq_path = dst_dir / f"{csv_path.stem}.parquet"
        if pq_path.exists() and not overwrite and not merge:
            continue
        df = read_binance_kline_csv(csv_path)
        if merge:
            merged_frames.append(df)
        if not pq_path.exists() or overwrite:
            df.to_parquet(pq_path, engine="pyarrow", compression="snappy", index=False)
            written.append(pq_path)

    if merge and merged_frames:
        combined = pd.concat(merged_frames, ignore_index=True)
        combined = combined.sort_values("open_time").drop_duplicates(subset=["open_time"]).reset_index(drop=True)
        merged_path = dst_dir / f"{symbol}_merged.parquet"
        combined.to_parquet(merged_path, engine="pyarrow", compression="snappy", index=False)
        written.append(merged_path)

    return written


def discover_symbol_dirs(input_root: Path, output_root: Path) -> List[str]:
    """Find symbol subdirectories under `input_root` that contain CSV files."""
    symbols: List[str] = []
    for child in sorted(input_root.iterdir()):
        if not child.is_dir() or child.resolve() == output_root.resolve():
            continue
        if child.name in EXCLUDED_DIRS:
            continue
        if any(child.glob("*.csv")):
            symbols.append(child.name)
    return symbols


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Convert Binance kline CSVs to Parquet.")
    parser.add_argument("--symbol", default=None, help="Symbol folder under data/ (e.g. BTCUSDT).")
    parser.add_argument("--all", action="store_true", help="Convert all symbol folders under data/.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .parquet files.")
    parser.add_argument("--merge", action="store_true", help="Also write <SYMBOL>_merged.parquet.")
    args = parser.parse_args(argv)

    if not args.symbol and not args.all:
        parser.error("Specify --symbol <SYMBOL> or --all")

    symbols = [args.symbol] if args.symbol else discover_symbol_dirs(args.input_dir, args.output_dir)
    if not symbols:
        print("[Parquet] No CSV symbol directories found.")
        return 0

    for sym in symbols:
        out_files = convert_symbol_dir(
            symbol=sym,
            input_root=args.input_dir,
            output_root=args.output_dir,
            overwrite=args.overwrite,
            merge=args.merge,
        )
        print(f"[Parquet] {sym}: converted {len(out_files)} file(s) -> {args.output_dir / sym}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
