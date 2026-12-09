"""Fase 5 (Opsional): Session-level inference CLI with Telonics miss-the-open integrity guard (PRD §8 & §13).

Production Gold Hybrid Default (locked for PAXGUSDT):
  - Model A (Efficiency): PAXGUSDT Standalone (`paxgusdt_efficiency_model.joblib`, logreg_l2_trimmed)
  - Model B (Volatility): Pooled Gold Cluster (`gold_cluster_uniform_volatility_model.joblib`, gbt + PerPairNormalizer)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, DEFAULT_BAR_TF, SESSION_BY_NAME
from src.features import build_features_for_symbol
from src.labeling import add_walkforward_labels

GOLD_HYBRID_SYMBOLS = {"PAXGUSDT", "XAUUSDT", "XAUTUSDT", "XAUUSD"}


def _predict_artifact(art: dict[str, Any], row_df: pd.DataFrame, symbol: str, source_tag: str) -> dict[str, Any]:
    """Run prediction for either a standalone sklearn Pipeline artifact or a Gold-Cluster PerPairNormalizer artifact."""
    if "normalizer" in art and "winner_clf" in art:
        X = art["normalizer"].transform_df(symbol, row_df)
        probs = art["winner_clf"].predict_proba(X)[0]
        model_name = art["winner_arch"]
        n_features = len(art["feature_cols"])
    else:
        cols = art["winner_features"]
        X = row_df[cols].to_numpy(dtype=np.float64)
        probs = art["winner_model"].predict_proba(X)[0]
        model_name = art["winner_name"]
        n_features = len(cols)

    pred_idx = int(np.argmax(probs))
    # Telonics-style 0-100 gauge score: maps P(class=2) - P(class=0) from [-1, +1] to [0, 100]
    gauge = float(round((probs[2] - probs[0] + 1.0) * 50.0, 2))
    return {
        "source": source_tag,
        "model_used": model_name,
        "n_features": n_features,
        "predicted_class": art["class_names"][pred_idx],
        "gauge_score_0_100": gauge,
        "probabilities": {art["class_names"][i]: round(float(probs[i]), 4) for i in range(3)},
    }


def _required_cols(art: dict[str, Any]) -> list[str]:
    return list(art["feature_cols"]) if "feature_cols" in art else list(art["winner_features"])


def forecast_session(
    symbol: str,
    target_session: str | None = None,
    decision_time_utc: pd.Timestamp | None = None,
    timeframe: str = DEFAULT_BAR_TF,
    artifacts_dir: Path = ARTIFACTS_DIR,
    mode: str = "auto",
) -> dict[str, Any]:
    """Generate Efficiency + Volatility forecast for the next (or specified) session.

    Enforces PRD §8 / §13 forecast integrity rule:
      - If `decision_time_utc >= target_open_dt`, the forecast MISSED THE OPEN
        and is explicitly DISCARDED (`status="DISCARDED_MISSED_OPEN"`).
    """
    sym = symbol.upper()
    resolved_mode = ("gold_hybrid" if sym == "PAXGUSDT" else "standalone") if mode == "auto" else mode

    if resolved_mode == "gold_hybrid":
        if sym not in GOLD_HYBRID_SYMBOLS:
            raise ValueError(f"Mode 'gold_hybrid' is only valid for gold instruments {sorted(GOLD_HYBRID_SYMBOLS)}, got {sym}.")
        eff_art_path = artifacts_dir / "paxgusdt_efficiency_model.joblib"
        vol_art_path = artifacts_dir / "gold_cluster_uniform_volatility_model.joblib"
        eff_source = "paxgusdt_standalone"
        vol_source = "gold_cluster_uniform (XAUUSD+PAXGUSDT+XAUUSDT+XAUTUSDT)"
    elif resolved_mode == "standalone":
        eff_art_path = artifacts_dir / f"{sym.lower()}_efficiency_model.joblib"
        vol_art_path = artifacts_dir / f"{sym.lower()}_volatility_model.joblib"
        eff_source = f"{sym.lower()}_standalone"
        vol_source = f"{sym.lower()}_standalone"
    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose from 'auto', 'gold_hybrid', 'standalone'.")

    if not eff_art_path.exists() or not vol_art_path.exists():
        raise FileNotFoundError(
            f"Required model artifacts not found ({eff_art_path.name}, {vol_art_path.name}) in {artifacts_dir}."
        )

    eff_art = joblib.load(eff_art_path)
    vol_art = joblib.load(vol_art_path)

    needs_futures = bool(eff_art.get("requires_futures_features") or vol_art.get("requires_futures_features"))
    if needs_futures:
        from src.btc_futures import build_futures_dataset

        df_lab = build_futures_dataset(sym, timeframe=timeframe)
    else:
        df_feat = build_features_for_symbol(sym, timeframe=timeframe)
        df_lab = add_walkforward_labels(df_feat)

    if target_session:
        if target_session not in SESSION_BY_NAME:
            raise ValueError(f"Unknown session '{target_session}'. Choose from {list(SESSION_BY_NAME.keys())}.")
        df_lab = df_lab[df_lab["session"] == target_session]

    # Pick the latest session row with complete features & locked thresholds
    req_cols = list(set(_required_cols(eff_art)) | set(_required_cols(vol_art))) + [
        "er_th_low",
        "er_th_high",
        "rv_th_low",
        "rv_th_high",
    ]
    valid = df_lab.dropna(subset=req_cols)
    if valid.empty:
        raise RuntimeError(f"No feature-complete session available for {sym}")

    row_df = valid.iloc[[-1]]
    row = valid.iloc[-1]
    target_open_dt = pd.Timestamp(row["target_open_dt"])

    # Telonics miss-the-open integrity rule (PRD §8 & §13)
    if decision_time_utc is not None:
        dec_ts = pd.Timestamp(decision_time_utc)
        if dec_ts.tzinfo is None:
            dec_ts = dec_ts.tz_localize("UTC")
        if dec_ts >= target_open_dt:
            return {
                "status": "DISCARDED_MISSED_OPEN",
                "reason": "Decision timestamp is at or after target session open — forecast discarded per PRD §8/§13.",
                "symbol": sym,
                "model_mode": resolved_mode,
                "target_session": str(row["session"]),
                "target_open_utc": str(target_open_dt),
                "decision_time_utc": str(dec_ts),
            }

    return {
        "status": "PUBLISHED_PRE_OPEN",
        "symbol": sym,
        "model_mode": resolved_mode,
        "target_session": str(row["session"]),
        "target_open_utc": str(target_open_dt),
        "obs_cutoff_utc": str(pd.Timestamp(row["obs_last_bar_close"], unit="ms", tz="UTC")),
        "decision_time_utc": str(decision_time_utc) if decision_time_utc is not None else "pre-open (historical latest)",
        "locked_252_thresholds": {
            "er_p33": round(float(row["er_th_low"]), 6),
            "er_p67": round(float(row["er_th_high"]), 6),
            "rv_p33": round(float(row["rv_th_low"]), 6),
            "rv_p67": round(float(row["rv_th_high"]), 6),
        },
        "efficiency_forecast": _predict_artifact(eff_art, row_df, sym, eff_source),
        "volatility_forecast": _predict_artifact(vol_art, row_df, sym, vol_source),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate pre-open Market Regime forecast (Telonics-style gauge).")
    parser.add_argument("--symbol", default="PAXGUSDT", help="Symbol (default: PAXGUSDT)")
    parser.add_argument("--mode", default="auto", choices=["auto", "gold_hybrid", "standalone"], help="Model mode (default: auto -> gold_hybrid for PAXGUSDT)")
    parser.add_argument("--session", default=None, help="Optional session filter: Asia, London, NY")
    parser.add_argument("--decision-time-utc", default=None, help="Optional ISO UTC decision timestamp to test miss-the-open guard")
    parser.add_argument("--tf", default=DEFAULT_BAR_TF, help=f"Bar timeframe (default: {DEFAULT_BAR_TF})")
    args = parser.parse_args()

    dec_ts = pd.Timestamp(args.decision_time_utc) if args.decision_time_utc else None
    out = forecast_session(
        symbol=args.symbol,
        target_session=args.session,
        decision_time_utc=dec_ts,
        timeframe=args.tf,
        mode=args.mode,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
