"""Data loading, resampling, and empirical 24-hour session profile analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PARQUET_DIR, DEFAULT_BAR_TF


def load_symbol_m1(symbol: str, parquet_dir: Path = DATA_PARQUET_DIR) -> pd.DataFrame:
    """Load merged M1 OHLCV Parquet for a symbol, sorted and deduplicated by open_time."""
    sym = symbol.upper()
    merged_path = parquet_dir / sym / f"{sym}_merged.parquet"
    if not merged_path.exists():
        raise FileNotFoundError(f"Merged parquet not found: {merged_path}")

    df = pd.read_parquet(
        merged_path,
        columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades"],
    )
    df = df.sort_values("open_time").drop_duplicates(subset=["open_time"]).reset_index(drop=True)
    return df


def resample_ohlcv(df_m1: pd.DataFrame, timeframe: str = DEFAULT_BAR_TF) -> pd.DataFrame:
    """Resample M1 OHLCV DataFrame to target timeframe (e.g. '1min' or '5min') aligned to UTC clock."""
    if timeframe in ("1min", "1m", "M1"):
        out = df_m1[["open_time", "open", "high", "low", "close", "volume", "close_time"]].copy()
        out["dt"] = pd.to_datetime(out["open_time"], unit="ms", utc=True)
        return out

    tf = timeframe.replace("m", "min") if timeframe.endswith("m") and not timeframe.endswith("min") else timeframe
    tmp = df_m1[["open_time", "open", "high", "low", "close", "volume", "close_time"]].copy()
    tmp["dt"] = pd.to_datetime(tmp["open_time"], unit="ms", utc=True)
    tmp = tmp.set_index("dt")

    agg = tmp.resample(tf, label="left", closed="left").agg(
        open_time=("open_time", "first"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        close_time=("close_time", "last"),
    ).dropna(subset=["open", "close"])

    agg["open_time"] = agg["open_time"].astype("int64")
    agg["close_time"] = agg["close_time"].astype("int64")
    agg = agg.reset_index()
    return agg


def compute_hourly_profile(df_m1: pd.DataFrame) -> pd.DataFrame:
    """Empirically profile 24-hour UTC volume, range %, and realized volatility (PRD §4 & §12)."""
    df = df_m1[["open_time", "open", "high", "low", "close", "volume", "quote_volume"]].copy()
    dt = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["hour_utc"] = dt.dt.hour
    df["date"] = dt.dt.date
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))

    # Aggregate per (date, hour_utc) first, then average across days
    hourly_day = df.groupby(["date", "hour_utc"], sort=False).agg(
        volume=("volume", "sum"),
        quote_volume=("quote_volume", "sum"),
        high=("high", "max"),
        low=("low", "min"),
        open=("open", "first"),
        close=("close", "last"),
        rv_1m=("log_ret", lambda x: float(np.nanstd(x, ddof=1)) * np.sqrt(60.0) if x.notna().sum() >= 10 else np.nan),
        bar_count=("close", "count"),
    ).reset_index()

    hourly_day = hourly_day[hourly_day["bar_count"] >= 50].copy()
    hourly_day["range_pct"] = (hourly_day["high"] - hourly_day["low"]) / hourly_day["open"] * 100.0

    profile = hourly_day.groupby("hour_utc").agg(
        days=("date", "nunique"),
        mean_volume=("volume", "mean"),
        median_volume=("volume", "median"),
        mean_quote_vol_usd=("quote_volume", "mean"),
        mean_range_pct=("range_pct", "mean"),
        mean_rv_pct=("rv_1m", lambda s: float(np.nanmean(s)) * 100.0),
    ).reset_index()

    profile["vol_share_pct"] = profile["mean_volume"] / profile["mean_volume"].sum() * 100.0
    return profile
