"""Configuration and constants matching prd.md."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PARQUET_DIR = PROJECT_ROOT / "data" / "parquet"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
ARTIFACTS_DIR = OUTPUT_DIR / "artifacts"
REPORTS_DIR = OUTPUT_DIR / "reports"
CHARTS_DIR = OUTPUT_DIR / "charts"


@dataclass(frozen=True)
class SessionSpec:
    name: str
    open_hour: int   # UTC inclusive
    close_hour: int  # UTC exclusive
    # Pre-open feature window strictly ending <= target open (zero lookahead):
    # (day_offset, start_hour_utc, end_hour_utc)
    obs_day_offset: int
    obs_start_hour: int
    obs_end_hour: int


# PRD §4 & §12: Konvensi jam forex/emas spot dengan cutoff ketat sebelum open sesi target
SESSIONS: tuple[SessionSpec, ...] = (
    # Predicting Asia (00:00-08:00 d): observe completed NY (12:00-21:00 d-1)
    SessionSpec(
        name="Asia",
        open_hour=0,
        close_hour=8,
        obs_day_offset=-1,
        obs_start_hour=12,
        obs_end_hour=21,
    ),
    # Predicting London (07:00-16:00 d): observe Asia pre-open cutoff (00:00-07:00 d)
    SessionSpec(
        name="London",
        open_hour=7,
        close_hour=16,
        obs_day_offset=0,
        obs_start_hour=0,
        obs_end_hour=7,
    ),
    # Predicting NY (12:00-21:00 d): observe London pre-open cutoff (07:00-12:00 d)
    SessionSpec(
        name="NY",
        open_hour=12,
        close_hour=21,
        obs_day_offset=0,
        obs_start_hour=7,
        obs_end_hour=12,
    ),
)

SESSION_NAMES: tuple[str, ...] = tuple(s.name for s in SESSIONS)
SESSION_BY_NAME: dict[str, SessionSpec] = {s.name: s for s in SESSIONS}

# Default bar timeframe resampled from M1 (5min gives ~60-108 bars/session, low microstructure noise)
DEFAULT_BAR_TF = "5min"

# PRD §5: Rolling walk-forward threshold window (252 completed sessions)
THRESHOLD_WINDOW = 252
THRESHOLD_LOW_Q = 1.0 / 3.0   # 33.33rd percentile
THRESHOLD_HIGH_Q = 2.0 / 3.0  # 66.67th percentile

# PRD §6: Rolling feature windows (strictly causal)
VOLUME_ZSCORE_WINDOW = 60     # 60 prior observations of the same session type
VOLUME_ZSCORE_MIN_PERIODS = 20
ROLLING_ER_WINDOW = 9         # 9 prior completed sessions (~3 days)

# PRD §5 & §12: 3 classes for both models
EFFICIENCY_CLASSES = ("Inefficient", "Neutral", "Efficient")
VOLATILITY_CLASSES = ("Rendah", "Sedang", "Tinggi")

# PRD §6: 18 logical features -> 21 numeric model columns
FEATURE_COLUMNS: list[str] = [
    "efficiency_ratio",      # #1
    "monotonicity_count",    # #2
    "r2_linear_trend",       # #3
    "autocorr_lag1",         # #4
    "autocorr_lag2",         # #5
    "hurst_exponent",        # #6
    "fractal_dimension",     # #7
    "shannon_entropy",       # #8
    "realized_volatility",   # #9
    "atr_normalized",        # #10
    "session_range_pct",     # #11
    "volume_sum",            # #12
    "volume_zscore",         # #13
    "inter_session_gap",     # #14
    "dow_sin",               # #15a
    "dow_cos",               # #15b
    "sess_asia",             # #16a
    "sess_london",           # #16b
    "sess_ny",               # #16c
    "er_same_session_lag1",  # #17
    "rolling_mean_er",       # #18
]

# PRD §14: Strict 3-way split & purging/embargo
TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20
PURGE_SESSIONS = 9
EMBARGO_SESSIONS = 9

RANDOM_STATE = 42
