"""End-to-end Market Regime Model runner executing PRD Phases 1-4, §14 OOS, and §15 Cross-Pair Testing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Ensure matplotlib has a writable config cache inside sandbox
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, CHARTS_DIR, DEFAULT_BAR_TF, FEATURE_COLUMNS, REPORTS_DIR
from src.cross_pair import compare_feature_importance_across_pairs, run_zero_shot_transfer
from src.features import build_session_dataset
from src.labeling import add_walkforward_labels, prepare_modeling_frame
from src.models import run_full_model_experiment
from src.sessions import compute_hourly_profile, load_symbol_m1, resample_ohlcv


def _strip_private_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private_keys(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_private_keys(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def plot_hourly_profiles(profiles: dict[str, pd.DataFrame], out_path: Path) -> None:
    fig, axes = plt.subplots(len(profiles), 2, figsize=(13, 3.6 * len(profiles)), sharex=True)
    if len(profiles) == 1:
        axes = np.array([axes])

    for idx, (sym, prof) in enumerate(profiles.items()):
        ax_v, ax_r = axes[idx, 0], axes[idx, 1]
        hrs = prof["hour_utc"].to_numpy()

        for ax in (ax_v, ax_r):
            ax.axvspan(0, 8, color="#3b82f6", alpha=0.08, label="Asia (00-08)" if idx == 0 else None)
            ax.axvspan(7, 16, color="#10b981", alpha=0.08, label="London (07-16)" if idx == 0 else None)
            ax.axvspan(12, 21, color="#f59e0b", alpha=0.08, label="NY (12-21)" if idx == 0 else None)

        ax_v.bar(hrs, prof["mean_quote_vol_usd"] / 1e6, color="#2563eb", alpha=0.85, width=0.75)
        ax_v.set_title(f"{sym} — Avg Hourly Quote Volume (USD Millions)")
        ax_v.set_ylabel("USD Millions")
        ax_v.grid(axis="y", alpha=0.3)

        ax_r.plot(hrs, prof["mean_rv_pct"], marker="o", color="#dc2626", linewidth=2)
        ax_r.set_title(f"{sym} — Avg Hourly Realized Volatility (%)")
        ax_r.set_ylabel("RV (%)")
        ax_r.grid(axis="y", alpha=0.3)

        if idx == 0:
            ax_v.legend(loc="upper left", fontsize=8)

    axes[-1, 0].set_xlabel("Hour (UTC)")
    axes[-1, 1].set_xlabel("Hour (UTC)")
    axes[-1, 0].set_xticks(range(0, 24, 2))
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_paxg_diagnostics(eff_res: dict[str, Any], vol_res: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    for row_i, (title, res, y_label) in enumerate(
        [
            ("Model A — Efficiency (PAXGUSDT OOS)", eff_res, "Realized ER"),
            ("Model B — Volatility (PAXGUSDT OOS)", vol_res, "Realized Vol"),
        ]
    ):
        win_name = res["selected_winner_from_val"]
        oos_m = res["oos_locked"]["models"][win_name]["metrics"]

        # 1. Calibration reliability curve for high class (Efficient / Tinggi)
        ax0 = axes[row_i, 0]
        hi_bins = oos_m["calibration"]["high_class_reliability"]
        px = [b["mean_pred_prob"] for b in hi_bins]
        py = [b["empirical_rate"] for b in hi_bins]
        ax0.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
        ax0.plot(px, py, "o-", color="#2563eb", linewidth=2, label=f"{win_name} (ECE={oos_m['calibration']['ece']:.3f})")
        ax0.set_title(f"{title}\nReliability Curve (Top Class)")
        ax0.set_xlabel("Predicted Probability")
        ax0.set_ylabel("Empirical Frequency")
        ax0.set_xlim(0, 1)
        ax0.set_ylim(0, 1)
        ax0.legend(fontsize=8)
        ax0.grid(alpha=0.3)

        # 2. Tertile target separation (Telonics ranking evaluation)
        ax1 = axes[row_i, 1]
        t_sep = oos_m["tertile_mean_target"]
        vals = [t_sep["bottom_tertile"], t_sep["middle_tertile"], t_sep["top_tertile"]]
        bars = ax1.bar(["Bottom 33%\n(Low Score)", "Middle 33%", "Top 33%\n(High Score)"], vals, color=["#ef4444", "#94a3b8", "#10b981"])
        ax1.set_title(f"Ranking Separation (Spearman ρ={oos_m['spearman_rho']:+.3f}, p={oos_m['spearman_p']:.3g})")
        ax1.set_ylabel(y_label)
        ax1.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

        # 3. Top-10 L2 Feature Importance (from Train+Val)
        ax2 = axes[row_i, 2]
        rk = res["fase3_feature_selection"]["feature_ranking"][:10][::-1]
        ax2.barh([r["feature"] for r in rk], [r["l2_coef_abs_mean"] for r in rk], color="#4f46e5")
        ax2.set_title("Top-10 Features (Mean |L2 Coef|, Train+Val)")
        ax2.set_xlabel("Mean |Standardized Coef|")
        ax2.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_cross_pair_summary(
    retrain_eff: dict[str, dict[str, Any]],
    retrain_vol: dict[str, dict[str, Any]],
    zs_eff: dict[str, dict[str, Any]],
    zs_vol: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    pairs = ["PAXGUSDT", "BTCUSDT", "ETHUSDT"]

    for ax, title, ret_map, zs_map in [
        (axes[0], "Model A — Efficiency (Locked OOS)", retrain_eff, zs_eff),
        (axes[1], "Model B — Volatility (Locked OOS)", retrain_vol, zs_vol),
    ]:
        x = np.arange(len(pairs))
        w = 0.22
        best_base = [
            max(b["accuracy"] for b in ret_map[p]["oos_locked"]["baselines"].values())
            for p in pairs
        ]
        retrain_win = [
            ret_map[p]["oos_locked"]["models"][ret_map[p]["selected_winner_from_val"]]["metrics"]["accuracy"]
            for p in pairs
        ]
        zs_acc = [
            np.nan if p == "PAXGUSDT" else zs_map[p]["zero_shot_winner"]["metrics"]["accuracy"]
            for p in pairs
        ]

        ax.bar(x - w, best_base, width=w, label="Best Baseline (Persist/Prior)", color="#94a3b8")
        ax.bar(x, retrain_win, width=w, label="Retrained Winner (OOS)", color="#2563eb")
        ax.bar(x[1:] + w, zs_acc[1:], width=w, label="Zero-Shot from PAXG", color="#f59e0b")

        ax.set_xticks(x)
        ax.set_xticklabels(pairs)
        ax.set_ylim(0, 0.85)
        ax.set_ylabel("OOS Accuracy")
        ax.set_title(title)
        ax.axhline(1 / 3, linestyle=":", color="gray", linewidth=1, label="Random (33.3%)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def generate_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# Laporan Eksekusi Market Regime Model (PAXGUSDT & Cross-Pair)")
    lines.append("")
    lines.append(f"- **Timeframe bar internal:** `{summary['timeframe']}` (di-resample dari Binance M1)")
    lines.append("- **Definisi sesi (UTC):** Asia `00:00–08:00`, London `07:00–16:00`, NY `12:00–21:00` dengan *cutoff* fitur ketat sebelum *open* sesi target (zero lookahead)")
    lines.append("- **Threshold rolling:** 252 sesi selesai sebelumnya (persentil ke-33 & ke-67), 3 kelas")
    lines.append("- **Protokol OOS (§14):** Split 3 bagian `60% Train / 20% Validation / 20% Locked OOS` + *purging* 9 sesi + walk-forward 5-fold di dalam Train+Validation")
    lines.append("")

    # 1. Empirical 24h profile
    lines.append("## 1. Validasi Empiris Profil 24 Jam (PRD §4 & §12)")
    lines.append("")
    lines.append("| Pair | Asia Vol (USD/hr) | London Vol (USD/hr) | NY Vol (USD/hr) | Dead 21–24 (USD/hr) | Asia RV% | London RV% | NY RV% | Dead RV% |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sym, p in summary["hourly_profile_summary"].items():
        lines.append(
            f"| **{sym}** | ${p['asia_vol_usd']:,.0f} | ${p['london_vol_usd']:,.0f} | ${p['ny_vol_usd']:,.0f} | ${p['dead_vol_usd']:,.0f} "
            f"| {p['asia_rv_pct']:.4f}% | {p['london_rv_pct']:.4f}% | {p['ny_rv_pct']:.4f}% | {p['dead_rv_pct']:.4f}% |"
        )
    lines.append("")

    # 2. PAXGUSDT Detailed Results (Model A & Model B)
    for kind_label, key in [("Model A — Efficiency (`PAXGUSDT`)", "efficiency"), ("Model B — Volatility (`PAXGUSDT`)", "volatility")]:
        res = summary["retrain"]["PAXGUSDT"][key]
        sp = res["split_info"]
        win = res["selected_winner_from_val"]
        oos = res["oos_locked"]
        best_b = oos["best_baseline_name"]

        lines.append(f"## 2. Hasil {kind_label}")
        lines.append("")
        lines.append(
            f"- **Sampel:** {sp['n_total']} sesi berlabel (`Train={sp['n_train_purged']}`, `Val={sp['n_val']}`, `Locked OOS={sp['n_oos']}` | periode OOS: `{sp['oos_start'][:10]}` s/d `{sp['oos_end'][:10]}`)"
        )
        lines.append(f"- **Pemenang berdasarkan Walk-Forward Validation:** `{win}` ({oos['models'][win]['n_features']} fitur)")
        lines.append("")
        lines.append("### Perbandingan Locked OOS vs Baseline (§9, §13, §14.4)")
        lines.append("")
        lines.append("| Model / Baseline | Acc (OOS) | Macro F1 | Spearman ρ (p-val) | Tertile Spread (Top − Bot) | ECE | Brier | ΔAcc vs Best Base (p McNemar) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

        for bname, bm in oos["baselines"].items():
            tag = " *(best base)*" if bname == best_b else ""
            lines.append(f"| Baseline: `{bname}`{tag} | {bm['accuracy']:.4f} | {bm['macro_f1']:.4f} | — | — | — | — | — |")

        for mname, mm in oos["models"].items():
            mt = mm["metrics"]
            sig = mm["significance_vs_best_baseline"]
            star = " **★**" if mname == win else ""
            lines.append(
                f"| `{mname}` ({mm['n_features']}f){star} | {mt['accuracy']:.4f} | {mt['macro_f1']:.4f} "
                f"| {mt['spearman_rho']:+.4f} ({mt['spearman_p']:.3g}) "
                f"| {mt['tertile_mean_target']['spread_top_minus_bottom']:+.5f} "
                f"| {mt['calibration']['ece']:.4f} | {mt['calibration']['brier']:.4f} "
                f"| {sig['delta_acc_vs_best_baseline']:+.4f} (p={sig['mcnemar_p_greater']:.3g}) |"
            )
        lines.append("")

        # Bootstrap CI & Leakage/Shuffle checks
        wsig = oos["models"][win]["significance_vs_best_baseline"]
        shuf = oos["winner_label_shuffle_test"]
        mc = oos["winner_monte_carlo_shuffle"]
        lines.append("### Uji Signifikansi, Leakage & Robustness Winner OOS (§9, §14.6–14.7)")
        lines.append("")
        lines.append(f"- **Bootstrap 95% CI Accuracy:** `[{wsig['boot_acc_ci95'][0]:.4f}, {wsig['boot_acc_ci95'][1]:.4f}]` | **Macro F1 CI:** `[{wsig['boot_macro_f1_ci95'][0]:.4f}, {wsig['boot_macro_f1_ci95'][1]:.4f}]` | **Spearman ρ CI:** `[{wsig['boot_spearman_ci95'][0]:+.4f}, {wsig['boot_spearman_ci95'][1]:+.4f}]`")
        lines.append(f"- **OOS Label Shuffle Test (deteksi leakage, 50 iter):** Acc = `{shuf['shuffled_acc_mean']:.4f} ± {shuf['shuffled_acc_std']:.4f}`, Spearman ρ = `{shuf['shuffled_spearman_mean']:+.4f} ± {shuf['shuffled_spearman_std']:.4f}`")
        lines.append(f"- **Monte Carlo Session Shuffle (25 iter):** Acc = `{mc['mc_acc_mean']:.4f} ± {mc['mc_acc_std']:.4f}`, Macro F1 = `{mc['mc_macro_f1_mean']:.4f} ± {mc['mc_macro_f1_std']:.4f}`")
        lines.append("")

        # Quarterly breakdown
        lines.append("### Breakdown OOS per Kuartal (§14.5)")
        lines.append("")
        lines.append("| Kuartal | N | Model Acc | Persist Acc | Macro F1 | Spearman ρ |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for q in oos["winner_quarterly_breakdown"]:
            lines.append(f"| {q['quarter']} | {q['n']} | {q['accuracy']:.4f} | {q['persist_acc']:.4f} | {q['macro_f1']:.4f} | {q['spearman_rho']:+.4f} |")
        lines.append("")

        # Cross-session generalization matrix
        lines.append("### Cross-Session Generalization Matrix di Validation (§9)")
        lines.append("")
        lines.append("| Train \\ Test (Acc / ρ) | Asia | London | NY |")
        lines.append("| :--- | :---: | :---: | :---: |")
        cmat = res["cross_session_transfer_val"]
        for tr_s in ("Asia", "London", "NY"):
            if tr_s not in cmat:
                continue
            cells = []
            for va_s in ("Asia", "London", "NY"):
                if va_s in cmat[tr_s]:
                    c = cmat[tr_s][va_s]
                    cells.append(f"{c['accuracy']:.3f} / {c['spearman_rho']:+.3f}")
                else:
                    cells.append("—")
            lines.append(f"| **{tr_s}** | {' | '.join(cells)} |")
        lines.append("")

    # 3. Cross-Pair Testing (§15)
    lines.append("## 3. Uji Generalisasi Lintas Pair — Cross-Pair Testing (§15)")
    lines.append("")
    for kind_label, key in [("Model A — Efficiency", "efficiency"), ("Model B — Volatility", "volatility")]:
        lines.append(f"### {kind_label}")
        lines.append("")
        lines.append("| Pair | Mode | Model | Best Base Acc | Model OOS Acc | Macro F1 | Spearman ρ (p-val) | ΔAcc vs Base (p) |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for sym in ("PAXGUSDT", "BTCUSDT", "ETHUSDT"):
            r = summary["retrain"][sym][key]
            w = r["selected_winner_from_val"]
            bb = r["oos_locked"]["best_baseline_name"]
            bb_acc = r["oos_locked"]["baselines"][bb]["accuracy"]
            mm = r["oos_locked"]["models"][w]
            mt = mm["metrics"]
            sg = mm["significance_vs_best_baseline"]
            lines.append(
                f"| **{sym}** | Retrain | `{w}` | {bb_acc:.4f} (`{bb}`) | {mt['accuracy']:.4f} | {mt['macro_f1']:.4f} "
                f"| {mt['spearman_rho']:+.4f} ({mt['spearman_p']:.3g}) | {sg['delta_acc_vs_best_baseline']:+.4f} (p={sg['mcnemar_p_greater']:.3g}) |"
            )
            if sym != "PAXGUSDT":
                zs = summary["zero_shot"][sym][key]
                zmt = zs["zero_shot_winner"]["metrics"]
                zsg = zs["zero_shot_winner"]["significance_vs_best_baseline"]
                lines.append(
                    f"| **{sym}** | Zero-Shot (from PAXG) | `{zs['source_winner_name']}` | {bb_acc:.4f} (`{bb}`) | {zmt['accuracy']:.4f} | {zmt['macro_f1']:.4f} "
                    f"| {zmt['spearman_rho']:+.4f} ({zmt['spearman_p']:.3g}) | {zsg['delta_acc_vs_best_baseline']:+.4f} (p={zsg['mcnemar_p_greater']:.3g}) |"
                )
        lines.append("")

    # 4. Cross-Pair Feature Importance Comparison
    lines.append("## 4. Perbandingan Feature Importance Lintas Pair (§15)")
    lines.append("")
    for kind_label, key in [("Efficiency", "efficiency"), ("Volatility", "volatility")]:
        lines.append(f"### Top Fitur — {kind_label} (Mean |L2 Coef| & L1 Zeroed)")
        lines.append("")
        lines.append("| Fitur | PAXG L2 | BTC L2 | ETH L2 | Di-nol-kan oleh L1 pada |")
        lines.append("| :--- | ---: | ---: | ---: | :--- |")
        for row in summary["cross_pair_feature_comparison"][key][:12]:
            z_str = ", ".join(row["zeroed_in_pairs"]) if row["zeroed_in_pairs"] else "—"
            lines.append(f"| `{row['feature']}` | {row['PAXGUSDT_l2']:.4f} | {row['BTCUSDT_l2']:.4f} | {row['ETHUSDT_l2']:.4f} | {z_str} |")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    symbols = ["PAXGUSDT", "BTCUSDT", "ETHUSDT"]
    timeframe = DEFAULT_BAR_TF

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    profiles: dict[str, pd.DataFrame] = {}
    hourly_summary: dict[str, dict[str, float]] = {}
    clean_datasets: dict[str, pd.DataFrame] = {}

    for sym in symbols:
        print(f"\n[1/4] Loading & building features + walk-forward labels for {sym} ({timeframe})...")
        df_m1 = load_symbol_m1(sym)
        prof = compute_hourly_profile(df_m1)
        profiles[sym] = prof
        hourly_summary[sym] = {
            "asia_vol_usd": float(prof[prof["hour_utc"].between(0, 7)]["mean_quote_vol_usd"].mean()),
            "london_vol_usd": float(prof[prof["hour_utc"].between(7, 15)]["mean_quote_vol_usd"].mean()),
            "ny_vol_usd": float(prof[prof["hour_utc"].between(12, 20)]["mean_quote_vol_usd"].mean()),
            "dead_vol_usd": float(prof[prof["hour_utc"].between(21, 23)]["mean_quote_vol_usd"].mean()),
            "asia_rv_pct": float(prof[prof["hour_utc"].between(0, 7)]["mean_rv_pct"].mean()),
            "london_rv_pct": float(prof[prof["hour_utc"].between(7, 15)]["mean_rv_pct"].mean()),
            "ny_rv_pct": float(prof[prof["hour_utc"].between(12, 20)]["mean_rv_pct"].mean()),
            "dead_rv_pct": float(prof[prof["hour_utc"].between(21, 23)]["mean_rv_pct"].mean()),
        }

        df_bars = resample_ohlcv(df_m1, timeframe=timeframe)
        df_feat = build_session_dataset(df_bars, timeframe=timeframe)
        df_lab = add_walkforward_labels(df_feat)
        df_clean = prepare_modeling_frame(df_lab)
        clean_datasets[sym] = df_clean

        feat_out = ARTIFACTS_DIR / f"{sym.lower()}_labeled_features_{timeframe}.parquet"
        df_clean.to_parquet(feat_out, index=False)
        print(f"      -> {len(df_clean)} labeled sessions saved to {feat_out.name}")

    plot_hourly_profiles(profiles, CHARTS_DIR / "hourly_session_profile.png")

    retrain_results: dict[str, dict[str, Any]] = {sym: {} for sym in symbols}
    for sym in symbols:
        for kind in ("efficiency", "volatility"):
            print(f"[2/4] Running Phases 2-4 + Locked OOS: {sym} — {kind}...")
            res = run_full_model_experiment(sym, clean_datasets[sym], target_kind=kind, save_artifact=True)
            retrain_results[sym][kind] = res
            w = res["selected_winner_from_val"]
            m = res["oos_locked"]["models"][w]["metrics"]
            bb = res["oos_locked"]["best_baseline_name"]
            bb_acc = res["oos_locked"]["baselines"][bb]["accuracy"]
            print(
                f"      -> Winner={w} | OOS Acc={m['accuracy']:.4f} (BestBase[{bb}]={bb_acc:.4f}) "
                f"| MacroF1={m['macro_f1']:.4f} | Spearman={m['spearman_rho']:+.4f} (p={m['spearman_p']:.3g})"
            )

    # PRD §15 Stage 1: Zero-shot transfer from locked PAXGUSDT models -> BTCUSDT & ETHUSDT
    print("\n[3/4] Running Cross-Pair Zero-Shot Transfer (PAXGUSDT -> BTCUSDT, ETHUSDT)...")
    zero_shot_results: dict[str, dict[str, Any]] = {"BTCUSDT": {}, "ETHUSDT": {}}
    for target_sym in ("BTCUSDT", "ETHUSDT"):
        for kind in ("efficiency", "volatility"):
            src_art = ARTIFACTS_DIR / f"paxgusdt_{kind}_model.joblib"
            zs = run_zero_shot_transfer(src_art, target_sym, clean_datasets[target_sym])
            zero_shot_results[target_sym][kind] = zs
            m = zs["zero_shot_winner"]["metrics"]
            print(
                f"      -> Zero-Shot PAXG->{target_sym} ({kind}): "
                f"Acc={m['accuracy']:.4f} | MacroF1={m['macro_f1']:.4f} | Spearman={m['spearman_rho']:+.4f} (p={m['spearman_p']:.3g})"
            )

    # PRD §15 Feature importance comparison across pairs
    feat_comp = {
        "efficiency": compare_feature_importance_across_pairs({s: retrain_results[s]["efficiency"] for s in symbols}),
        "volatility": compare_feature_importance_across_pairs({s: retrain_results[s]["volatility"] for s in symbols}),
    }

    print("\n[4/4] Generating charts and reports...")
    plot_paxg_diagnostics(
        retrain_results["PAXGUSDT"]["efficiency"],
        retrain_results["PAXGUSDT"]["volatility"],
        CHARTS_DIR / "paxg_oos_diagnostics.png",
    )
    plot_cross_pair_summary(
        {s: retrain_results[s]["efficiency"] for s in symbols},
        {s: retrain_results[s]["volatility"] for s in symbols},
        {s: zero_shot_results[s]["efficiency"] for s in ("BTCUSDT", "ETHUSDT")},
        {s: zero_shot_results[s]["volatility"] for s in ("BTCUSDT", "ETHUSDT")},
        CHARTS_DIR / "cross_pair_comparison.png",
    )

    summary = {
        "timeframe": timeframe,
        "features": FEATURE_COLUMNS,
        "hourly_profile_summary": hourly_summary,
        "retrain": _strip_private_keys(retrain_results),
        "zero_shot": _strip_private_keys(zero_shot_results),
        "cross_pair_feature_comparison": feat_comp,
    }

    json_path = REPORTS_DIR / "experiment_results.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_path = REPORTS_DIR / "regime_model_report.md"
    generate_markdown_report(summary, md_path)

    print(f"\n[DONE] Reports saved:\n  - {md_path}\n  - {json_path}\n  - {CHARTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
