"""Run Gold-Cluster experiment: XAUUSD (2021-2026) standalone + Pooled Gold Cluster vs PAXGUSDT standalone."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, CHARTS_DIR, DEFAULT_BAR_TF, REPORTS_DIR
from src.features import build_session_dataset
from src.gold_cluster import run_gold_pooled_experiment
from src.labeling import add_walkforward_labels, prepare_modeling_frame
from src.models import run_full_model_experiment
from src.sessions import load_symbol_m1, resample_ohlcv


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def plot_gold_cluster_comparison(results: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    labels = [
        "Baseline\n(Persist)",
        "PAXG Alone\n(20m)",
        "XAUUSD->PAXG\n(2021-26 Transfer)",
        "Pooled Gold\n(Uniform)",
        "Pooled Gold\n(Time-Weighted)",
    ]

    for row_i, (kind, title) in enumerate([("efficiency", "Model A — Efficiency (PAXGUSDT Locked OOS)"), ("volatility", "Model B — Volatility (PAXGUSDT Locked OOS)")]):
        paxg_alone = results["paxg_standalone"][kind]
        w_alone = paxg_alone["selected_winner_from_val"]
        bb = paxg_alone["oos_locked"]["best_baseline_name"]
        base_acc = paxg_alone["oos_locked"]["baselines"][bb]["accuracy"]

        m_alone = paxg_alone["oos_locked"]["models"][w_alone]["metrics"]
        m_xfer = results["xauusd_to_paxg"][kind]["oos_locked"]["models"][results["xauusd_to_paxg"][kind]["selected_winner_from_val"]]["metrics"]
        m_unif = results["pooled_gold_uniform"][kind]["oos_locked"]["models"][results["pooled_gold_uniform"][kind]["selected_winner_from_val"]]["metrics"]
        m_tw = results["pooled_gold_time_weighted"][kind]["oos_locked"]["models"][results["pooled_gold_time_weighted"][kind]["selected_winner_from_val"]]["metrics"]

        accs = [base_acc, m_alone["accuracy"], m_xfer["accuracy"], m_unif["accuracy"], m_tw["accuracy"]]
        rhos = [0.0, m_alone["spearman_rho"], m_xfer["spearman_rho"], m_unif["spearman_rho"], m_tw["spearman_rho"]]

        colors = ["#94a3b8", "#3b82f6", "#f59e0b", "#10b981", "#059669"]

        ax_acc = axes[row_i, 0]
        bars1 = ax_acc.bar(labels, accs, color=colors)
        ax_acc.set_title(f"{title} — OOS Accuracy")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.set_ylim(0, max(accs) * 1.18)
        ax_acc.grid(axis="y", alpha=0.3)
        for b, v in zip(bars1, accs):
            ax_acc.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

        ax_rho = axes[row_i, 1]
        bars2 = ax_rho.bar(labels[1:], rhos[1:], color=colors[1:])
        ax_rho.set_title(f"{title} — OOS Spearman ρ (Ranking)")
        ax_rho.set_ylabel("Spearman ρ")
        ax_rho.axhline(0, color="gray", linewidth=0.8)
        ax_rho.set_ylim(min(0, min(rhos[1:]) - 0.05), max(rhos[1:]) * 1.22)
        ax_rho.grid(axis="y", alpha=0.3)
        for b, v in zip(bars2, rhos[1:]):
            ax_rho.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:+.3f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_gold_report(results: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# Laporan Eksperimen Gold-Cluster (`XAUUSD` 2021–2026 + `PAXGUSDT` + `XAUTUSDT` + `XAUUSDT`)")
    lines.append("")
    lines.append("- **Normalisasi fitur:** Per-pair `StandardScaler` fit ketat hanya pada data training masing-masing instrumen (`clip ±5σ`, zero lookahead).")
    lines.append("- **Purging lintas instrumen:** Seluruh data training dari keempat pair emas dipotong ketat `target_close <= oos_start - 72 jam` sebelum periode OOS `PAXGUSDT` (`2026-08-17` → `2026-11-30`).")
    lines.append("")

    lines.append("## 1. Ringkasan Dataset Emas")
    lines.append("")
    lines.append("| Instrumen | Sumber | Jumlah Sesi Berlabel (252-warmup) | Rentang Waktu (UTC) |")
    lines.append("| :--- | :--- | ---: | :--- |")
    for sym, info in results["dataset_summary"].items():
        lines.append(f"| **{sym}** | {info['source']} | {info['n_labeled']:,} | `{info['start'][:10]}` → `{info['end'][:10]}` |")
    lines.append("")

    lines.append("## 2. Hasil Standalone `XAUUSD` Dukascopy (2021–2026, ~5 Tahun)")
    lines.append("")
    lines.append("| Target | Winner (WF Val) | N OOS | Periode OOS | Best Base Acc | Model OOS Acc | Macro F1 | Spearman ρ (p-val) | ΔAcc vs Base (p McNemar) | Shuffle Acc |")
    lines.append("| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for kind in ("efficiency", "volatility"):
        r = results["xauusd_standalone"][kind]
        w = r["selected_winner_from_val"]
        sp = r["split_info"]
        oos = r["oos_locked"]
        bb = oos["best_baseline_name"]
        bb_acc = oos["baselines"][bb]["accuracy"]
        mm = oos["models"][w]
        mt = mm["metrics"]
        sg = mm["significance_vs_best_baseline"]
        sh = oos["winner_label_shuffle_test"]["shuffled_acc_mean"]
        lines.append(
            f"| **{kind.title()}** | `{w}` | {sp['n_oos']} | `{sp['oos_start'][:10]}` → `{sp['oos_end'][:10]}` "
            f"| {bb_acc:.4f} (`{bb}`) | **{mt['accuracy']:.4f}** | {mt['macro_f1']:.4f} "
            f"| **{mt['spearman_rho']:+.4f}** ({mt['spearman_p']:.3g}) "
            f"| {sg['delta_acc_vs_best_baseline']:+.4f} (p={sg['mcnemar_p_greater']:.3g}) | {sh:.4f} |"
        )
    lines.append("")

    lines.append("## 3. Perbandingan Head-to-Head di Locked OOS `PAXGUSDT` (317 sesi: `2026-08-17` → `2026-11-30`)")
    lines.append("")
    for kind, label in [("efficiency", "Model A — Efficiency"), ("volatility", "Model B — Volatility")]:
        lines.append(f"### {label}")
        lines.append("")
        lines.append("| Strategi Training | Train Rows (Total) | Winner (WF Val) | OOS Acc | Macro F1 | Spearman ρ (p-val) | Tertile Spread | ECE | ΔAcc vs Persist (p McNemar) | Shuffle Acc |")
        lines.append("| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

        pa = results["paxg_standalone"][kind]
        bb = pa["oos_locked"]["best_baseline_name"]
        bb_acc = pa["oos_locked"]["baselines"][bb]["accuracy"]
        bb_f1 = pa["oos_locked"]["baselines"][bb]["macro_f1"]
        lines.append(f"| Baseline: `{bb}` | — | — | {bb_acc:.4f} | {bb_f1:.4f} | — | — | — | — | — |")

        entries = [
            ("PAXGUSDT Standalone (20 bln)", pa["split_info"]["n_trainval_purged"], pa),
            ("XAUUSD (2021–26) → PAXG Transfer", results["xauusd_to_paxg"][kind]["pool_train_rows_total"], results["xauusd_to_paxg"][kind]),
            ("Pooled Gold Cluster (Uniform)", results["pooled_gold_uniform"][kind]["pool_train_rows_total"], results["pooled_gold_uniform"][kind]),
            ("Pooled Gold Cluster (Time-Weighted)", results["pooled_gold_time_weighted"][kind]["pool_train_rows_total"], results["pooled_gold_time_weighted"][kind]),
        ]
        for name, n_tr, r in entries:
            w = r["selected_winner_from_val"]
            mm = r["oos_locked"]["models"][w]
            mt = mm["metrics"]
            sg = mm["significance_vs_best_baseline"]
            sh = r["oos_locked"]["winner_label_shuffle_test"]["shuffled_acc_mean"]
            lines.append(
                f"| **{name}** | {n_tr:,} | `{w}` | **{mt['accuracy']:.4f}** | {mt['macro_f1']:.4f} "
                f"| **{mt['spearman_rho']:+.4f}** ({mt['spearman_p']:.3g}) "
                f"| {mt['tertile_mean_target']['spread_top_minus_bottom']:+.5f} "
                f"| {mt['calibration']['ece']:.4f} "
                f"| {sg['delta_acc_vs_best_baseline']:+.4f} (p={sg['mcnemar_p_greater']:.3g}) | {sh:.4f} |"
            )

        # Also list all 3 architectures inside Pooled Gold (Time-Weighted) for transparency
        lines.append("")
        lines.append(f"*Detail semua arsitektur di `Pooled Gold Cluster (Time-Weighted)` — {label}:*")
        tw_models = results["pooled_gold_time_weighted"][kind]["oos_locked"]["models"]
        for arch, mm in tw_models.items():
            mt = mm["metrics"]
            sg = mm["significance_vs_best_baseline"]
            lines.append(
                f"- `{arch}`: Acc `{mt['accuracy']:.4f}`, Macro F1 `{mt['macro_f1']:.4f}`, Spearman `{mt['spearman_rho']:+.4f}` (`p={mt['spearman_p']:.3g}`), ΔAcc `{sg['delta_acc_vs_best_baseline']:+.4f}` (`p={sg['mcnemar_p_greater']:.3g}`)"
            )
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    gold_meta = {
        "XAUUSD": "Dukascopy Spot Gold",
        "PAXGUSDT": "Binance Futures UM",
        "XAUUSDT": "Binance Futures UM",
        "XAUTUSDT": "Binance Futures UM",
    }
    timeframe = DEFAULT_BAR_TF
    gold_frames: dict[str, pd.DataFrame] = {}
    dataset_summary: dict[str, Any] = {}

    for sym, src_label in gold_meta.items():
        print(f"[1/4] Building 18-feature + 252-session labeled frame for {sym} ({src_label})...")
        df_m1 = load_symbol_m1(sym)
        df_bars = resample_ohlcv(df_m1, timeframe=timeframe)
        df_feat = build_session_dataset(df_bars, timeframe=timeframe)
        df_lab = add_walkforward_labels(df_feat)
        df_clean = prepare_modeling_frame(df_lab)
        gold_frames[sym] = df_clean

        out_pq = ARTIFACTS_DIR / f"{sym.lower()}_labeled_features_{timeframe}.parquet"
        df_clean.to_parquet(out_pq, index=False)
        dataset_summary[sym] = {
            "source": src_label,
            "n_labeled": int(len(df_clean)),
            "start": str(df_clean["target_open_dt"].iloc[0]),
            "end": str(df_clean["target_open_dt"].iloc[-1]),
        }
        print(f"      -> {len(df_clean):,} labeled sessions ({dataset_summary[sym]['start'][:10]} -> {dataset_summary[sym]['end'][:10]})")

    # 1. XAUUSD standalone (5+ years Dukascopy)
    print("\n[2/4] Running Standalone XAUUSD (2021-2026) & PAXGUSDT (reference)...")
    xauusd_standalone = {}
    paxg_standalone = {}
    for kind in ("efficiency", "volatility"):
        xauusd_standalone[kind] = run_full_model_experiment("XAUUSD", gold_frames["XAUUSD"], target_kind=kind, save_artifact=True)
        paxg_standalone[kind] = run_full_model_experiment("PAXGUSDT", gold_frames["PAXGUSDT"], target_kind=kind, save_artifact=False)

        rx = xauusd_standalone[kind]
        wx = rx["selected_winner_from_val"]
        mx = rx["oos_locked"]["models"][wx]["metrics"]
        bbx = rx["oos_locked"]["best_baseline_name"]
        print(
            f"      -> XAUUSD Standalone ({kind}): Winner={wx} | OOS Acc={mx['accuracy']:.4f} "
            f"(Base[{bbx}]={rx['oos_locked']['baselines'][bbx]['accuracy']:.4f}) | Spearman={mx['spearman_rho']:+.4f} (p={mx['spearman_p']:.3g})"
        )

    # 2. Gold-Cluster experiments evaluated on EXACT SAME PAXGUSDT Locked OOS
    print("\n[3/4] Running Gold-Cluster Pooled & Transfer Experiments on Locked PAXGUSDT OOS...")
    all_gold = ["XAUUSD", "PAXGUSDT", "XAUUSDT", "XAUTUSDT"]
    xauusd_to_paxg = {}
    pooled_uniform = {}
    pooled_tw = {}

    for kind in ("efficiency", "volatility"):
        xauusd_to_paxg[kind] = run_gold_pooled_experiment(
            gold_frames=gold_frames,
            pool_symbols=["XAUUSD"],
            target_symbol="PAXGUSDT",
            target_kind=kind,
            time_weighted=False,
            experiment_name="xauusd_to_paxg",
            save_artifact=False,
        )
        pooled_uniform[kind] = run_gold_pooled_experiment(
            gold_frames=gold_frames,
            pool_symbols=all_gold,
            target_symbol="PAXGUSDT",
            target_kind=kind,
            time_weighted=False,
            experiment_name="gold_cluster_uniform",
            save_artifact=True,
        )
        pooled_tw[kind] = run_gold_pooled_experiment(
            gold_frames=gold_frames,
            pool_symbols=all_gold,
            target_symbol="PAXGUSDT",
            target_kind=kind,
            time_weighted=True,
            experiment_name="gold_cluster_time_weighted",
            save_artifact=True,
        )

        for tag, r in [("XAUUSD->PAXG", xauusd_to_paxg[kind]), ("Pooled-Uniform", pooled_uniform[kind]), ("Pooled-TimeW", pooled_tw[kind])]:
            w = r["selected_winner_from_val"]
            m = r["oos_locked"]["models"][w]["metrics"]
            print(
                f"      -> {tag} ({kind}, train={r['pool_train_rows_total']:,}): Winner={w} | "
                f"OOS Acc={m['accuracy']:.4f} | MacroF1={m['macro_f1']:.4f} | Spearman={m['spearman_rho']:+.4f} (p={m['spearman_p']:.3g})"
            )

    print("\n[4/4] Saving Gold-Cluster charts and reports...")
    summary = {
        "timeframe": timeframe,
        "dataset_summary": dataset_summary,
        "xauusd_standalone": _strip_private(xauusd_standalone),
        "paxg_standalone": _strip_private(paxg_standalone),
        "xauusd_to_paxg": _strip_private(xauusd_to_paxg),
        "pooled_gold_uniform": _strip_private(pooled_uniform),
        "pooled_gold_time_weighted": _strip_private(pooled_tw),
    }

    plot_gold_cluster_comparison(summary, CHARTS_DIR / "gold_cluster_comparison.png")
    (REPORTS_DIR / "gold_cluster_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_gold_report(summary, REPORTS_DIR / "gold_cluster_report.md")
    print(f"[DONE] Saved:\n  - {REPORTS_DIR / 'gold_cluster_report.md'}\n  - {CHARTS_DIR / 'gold_cluster_comparison.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
