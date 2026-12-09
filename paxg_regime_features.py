"""Entry-point script matching PRD §8 (`paxg_regime_features.py`).

Generates the 18-feature session dataset for PAXGUSDT (or any specified symbol)
and saves it to outputs/artifacts/<symbol>_features.parquet.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import ARTIFACTS_DIR, DEFAULT_BAR_TF, FEATURE_COLUMNS
from src.features import build_features_for_symbol


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 18-feature zero-lookahead regime dataset.")
    parser.add_argument("--symbol", default="PAXGUSDT", help="Symbol to process (default: PAXGUSDT)")
    parser.add_argument("--tf", default=DEFAULT_BAR_TF, help=f"Bar timeframe (default: {DEFAULT_BAR_TF})")
    parser.add_argument("--out", type=Path, default=None, help="Optional output parquet path")
    args = parser.parse_args()

    sym = args.symbol.upper()
    df = build_features_for_symbol(sym, timeframe=args.tf)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = args.out or (ARTIFACTS_DIR / f"{sym.lower()}_features_{args.tf}.parquet")
    df.to_parquet(out_path, index=False)

    valid_rows = df.dropna(subset=FEATURE_COLUMNS).shape[0]
    print(f"[Features] {sym} ({args.tf}): {len(df)} total sessions, {valid_rows} feature-complete -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
