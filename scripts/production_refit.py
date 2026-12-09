"""Production Refit up to LIVE 2026-12-09+ using EXACT locked architectures & hyperparameters (no re-tuning).

Preserves the original 80%-trained OOS audit artifacts inside outputs/artifacts/oos_audit/.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.btc_futures import BTC_FUTURES_EXTRA_COLUMNS, build_futures_dataset
from src.config import ARTIFACTS_DIR, DEFAULT_BAR_TF, FEATURE_COLUMNS
from src.features import build_features_for_symbol
from src.gold_cluster import PerPairNormalizer
from src.labeling import add_walkforward_labels, prepare_modeling_frame

AUDIT_DIR = ARTIFACTS_DIR / "oos_audit"


def _backup_oos_artifact(filename: str) -> Path:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    src = ARTIFACTS_DIR / filename
    dst = AUDIT_DIR / filename
    if not dst.exists() and src.exists():
        shutil.copy2(src, dst)
    return dst


def _refit_standalone_artifact(filename: str, df_full: pd.DataFrame, y_col: str) -> dict[str, Any]:
    audit_path = _backup_oos_artifact(filename)
    art = joblib.load(audit_path)

    cols = list(art["winner_features"])
    fresh_model = clone(art["winner_model"])
    fresh_model.fit(df_full[cols].to_numpy(dtype=np.float64), df_full[y_col].to_numpy(dtype=int))

    base_cols = list(art["baseline_logreg_features"])
    fresh_base = clone(art["baseline_logreg_model"])
    fresh_base.fit(df_full[base_cols].to_numpy(dtype=np.float64), df_full[y_col].to_numpy(dtype=int))

    updated = {
        **art,
        "winner_model": fresh_model,
        "baseline_logreg_model": fresh_base,
        "production_refit": True,
        "production_refit_at_utc": datetime.now(timezone.utc).isoformat(),
        "production_train_rows": int(len(df_full)),
        "production_train_start_utc": str(df_full["target_open_dt"].iloc[0]),
        "production_train_end_utc": str(df_full["target_open_dt"].iloc[-1]),
    }
    out_path = ARTIFACTS_DIR / filename
    joblib.dump(updated, out_path)
    return {
        "file": filename,
        "winner": art["winner_name"],
        "rows": int(len(df_full)),
        "start": str(df_full["target_open_dt"].iloc[0]),
        "end": str(df_full["target_open_dt"].iloc[-1]),
    }


def _refit_gold_cluster_volatility(gold_frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    filename = "gold_cluster_uniform_volatility_model.joblib"
    audit_path = _backup_oos_artifact(filename)
    art = joblib.load(audit_path)

    pool_symbols = list(art["pool_symbols"])
    feature_cols = list(art["feature_cols"])

    # Fit per-pair normalizer on 100% of completed sessions up to today across all 4 gold instruments
    norm = PerPairNormalizer(feature_cols=feature_cols).fit({s: gold_frames[s] for s in pool_symbols})
    X_parts = []
    y_parts = []
    counts: dict[str, int] = {}
    ranges: dict[str, list[str]] = {}
    for sym in pool_symbols:
        df = gold_frames[sym]
        X_parts.append(norm.transform_df(sym, df))
        y_parts.append(df["y_vol"].to_numpy(dtype=int))
        counts[sym] = int(len(df))
        ranges[sym] = [str(df["target_open_dt"].iloc[0])[:10], str(df["target_open_dt"].iloc[-1])[:10]]

    X_all = np.vstack(X_parts)
    y_all = np.concatenate(y_parts)

    fresh_clf = clone(art["winner_clf"])
    fresh_clf.fit(X_all, y_all)

    updated = {
        **art,
        "winner_clf": fresh_clf,
        "normalizer": norm,
        "production_refit": True,
        "production_refit_at_utc": datetime.now(timezone.utc).isoformat(),
        "production_train_rows_total": int(len(y_all)),
        "production_train_rows_by_symbol": counts,
        "production_train_ranges_by_symbol": ranges,
    }
    joblib.dump(updated, ARTIFACTS_DIR / filename)
    return {"file": filename, "winner": art["winner_arch"], "total_rows": int(len(y_all)), "by_symbol": counts, "ranges": ranges}


def main() -> int:
    print("[Refit 1/4] Building latest completed sessions through LIVE 2026-12-09 for Gold Cluster...")
    gold_frames: dict[str, pd.DataFrame] = {}
    for sym in ("XAUUSD", "PAXGUSDT", "XAUUSDT", "XAUTUSDT"):
        df_f = build_features_for_symbol(sym, timeframe=DEFAULT_BAR_TF)
        df_l = prepare_modeling_frame(add_walkforward_labels(df_f))
        gold_frames[sym] = df_l
        df_l.to_parquet(ARTIFACTS_DIR / f"{sym.lower()}_labeled_features_{DEFAULT_BAR_TF}.parquet", index=False)
        print(f"  -> {sym}: {len(df_l):,} completed sessions ({str(df_l['target_open_dt'].iloc[0])[:16]} -> {str(df_l['target_open_dt'].iloc[-1])[:16]})")

    paxg_eff_info = _refit_standalone_artifact("paxgusdt_efficiency_model.joblib", gold_frames["PAXGUSDT"], "y_eff")
    paxg_vol_info = _refit_gold_cluster_volatility(gold_frames)
    print(f"  [OK] PAXG Hybrid Eff: {paxg_eff_info['rows']:,} rows up to {paxg_eff_info['end'][:16]}")
    print(f"  [OK] PAXG Hybrid Vol: {paxg_vol_info['total_rows']:,} rows ({paxg_vol_info['by_symbol']})")

    # Update gold_hybrid_manifest.json
    gman_path = ARTIFACTS_DIR / "gold_hybrid_manifest.json"
    if gman_path.exists():
        gman = json.loads(gman_path.read_text(encoding="utf-8"))
        gman["production_refit_at_utc"] = datetime.now(timezone.utc).isoformat()
        gman["model_a_efficiency"]["production_train_range"] = [paxg_eff_info["start"][:16], paxg_eff_info["end"][:16]]
        gman["model_a_efficiency"]["production_train_rows"] = paxg_eff_info["rows"]
        gman["model_b_volatility"]["production_train_rows_total"] = paxg_vol_info["total_rows"]
        gman["model_b_volatility"]["production_train_rows_by_symbol"] = paxg_vol_info["by_symbol"]
        gman["model_b_volatility"]["production_train_ranges_by_symbol"] = paxg_vol_info["ranges"]
        gman_path.write_text(json.dumps(gman, indent=2), encoding="utf-8")

    print("\n[Refit 2/4] Refitting BTCUSDT (OHLCV + Funding + OI + Taker) through LIVE 2026-12-09...")
    df_btc = build_futures_dataset("BTCUSDT", timeframe=DEFAULT_BAR_TF)
    df_btc.to_parquet(ARTIFACTS_DIR / f"btcusdt_futures_labeled_{DEFAULT_BAR_TF}.parquet", index=False)
    btc_eff = _refit_standalone_artifact("btcusdt_efficiency_model.joblib", df_btc, "y_eff")
    btc_vol = _refit_standalone_artifact("btcusdt_volatility_model.joblib", df_btc, "y_vol")
    print(f"  [OK] BTCUSDT Eff & Vol: {btc_eff['rows']:,} rows ({btc_eff['start'][:16]} -> {btc_eff['end'][:16]})")

    bman_path = ARTIFACTS_DIR / "btcusdt_manifest.json"
    if bman_path.exists():
        bman = json.loads(bman_path.read_text(encoding="utf-8"))
        bman["production_refit_at_utc"] = datetime.now(timezone.utc).isoformat()
        bman["production_train_rows"] = btc_eff["rows"]
        bman["production_train_range"] = [btc_eff["start"][:16], btc_eff["end"][:16]]
        bman_path.write_text(json.dumps(bman, indent=2), encoding="utf-8")

    print("\n[Refit 3/4] Refitting ETHUSDT (OHLCV + Funding + OI + Taker) through LIVE 2026-12-09...")
    df_eth = build_futures_dataset("ETHUSDT", timeframe=DEFAULT_BAR_TF)
    df_eth.to_parquet(ARTIFACTS_DIR / f"ethusdt_futures_labeled_{DEFAULT_BAR_TF}.parquet", index=False)
    eth_eff = _refit_standalone_artifact("ethusdt_efficiency_model.joblib", df_eth, "y_eff")
    eth_vol = _refit_standalone_artifact("ethusdt_volatility_model.joblib", df_eth, "y_vol")
    print(f"  [OK] ETHUSDT Eff & Vol: {eth_eff['rows']:,} rows ({eth_eff['start'][:16]} -> {eth_eff['end'][:16]})")

    eman_path = ARTIFACTS_DIR / "ethusdt_manifest.json"
    if eman_path.exists():
        eman = json.loads(eman_path.read_text(encoding="utf-8"))
        eman["production_refit_at_utc"] = datetime.now(timezone.utc).isoformat()
        eman["production_train_rows"] = eth_eff["rows"]
        eman["production_train_range"] = [eth_eff["start"][:16], eth_eff["end"][:16]]
        eman_path.write_text(json.dumps(eman, indent=2), encoding="utf-8")

    print(f"\n[Refit 4/4] Done! Original OOS audit models preserved in {AUDIT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
