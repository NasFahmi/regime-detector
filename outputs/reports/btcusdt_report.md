# Laporan Training Khusus `BTCUSDT` (OHLCV vs Futures Positioning — PRD §14 & §15)

- **Sampel aligned (OHLCV + Funding Rate + 5m Open Interest + Taker Flow):** `5,832` sesi berlabel (`2020-09-16` → `2026-11-30`)
- **Split 3 bagian (§14):** `Train=3,490` | `Val=1,167` | `Locked OOS=1,166` (`2025-11-07` → `2026-11-30`)
- **Fitur tambahan Futures (9 fitur, zero-lookahead `< target_open`):** `funding_last`, `funding_abs`, `funding_zscore_30d`, `oi_change_pct`, `oi_change_abs_pct`, `oi_24h_change_pct`, `oi_zscore_30d`, `ls_ratio_imbalance`, `taker_imbalance_abs`.

## Model A — Efficiency (`BTCUSDT`)

- **Pemenang Walk-Forward Validation:** `futures_rf` (`OHLCV+Futures`, `8` fitur)
- **Best OHLCV-only (Val):** `ohlcv_rf` | **Best OHLCV+Futures (Val):** `futures_rf`

| Model / Baseline | Track | Fitur | OOS Acc | Macro F1 | Spearman ρ (p-val) | Tertile Spread | ECE | ΔAcc vs Base (p McNemar) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: `persistence_prev` *(best base)* | — | — | 0.3413 | 0.3409 | — | — | — | — |
| Baseline: `persistence_same_sess` | — | — | 0.3113 | 0.3112 | — | — | — | — |
| Baseline: `class_prior` | — | — | 0.3345 | 0.1671 | — | — | — | — |
| `ohlcv_logreg_full` | OHLCV | 21 | **0.3405** | 0.3251 | **+0.0644** (0.0278) | +0.01570 | 0.0368 | -0.0009 (p=0.534) |
| `ohlcv_logreg_trimmed` | OHLCV | 12 | **0.3413** | 0.3271 | **+0.0639** (0.0291) | +0.01440 | 0.0356 | +0.0000 (p=0.517) |
| `ohlcv_rf` | OHLCV | 12 | **0.3628** | 0.3510 | **+0.0937** (0.00136) | +0.01832 | 0.0150 | +0.0214 (p=0.159) |
| `ohlcv_gbt` | OHLCV | 12 | **0.3508** | 0.3500 | **+0.0562** (0.0553) | +0.01206 | 0.0999 | +0.0094 (p=0.337) |
| `futures_logreg_full` | OHLCV+Futures | 30 | **0.3465** | 0.3274 | **+0.0652** (0.0259) | +0.01413 | 0.0499 | +0.0051 (p=0.417) |
| `futures_logreg_trimmed` | OHLCV+Futures | 8 | **0.3439** | 0.3326 | **+0.0546** (0.0624) | +0.01168 | 0.0398 | +0.0026 (p=0.466) |
| `futures_rf` **★** | OHLCV+Futures | 8 | **0.3645** | 0.3126 | **+0.0793** (0.00675) | +0.01852 | 0.0006 | +0.0232 (p=0.139) |
| `futures_gbt` | OHLCV+Futures | 8 | **0.3516** | 0.3305 | **+0.0816** (0.00528) | +0.01763 | 0.0457 | +0.0103 (p=0.32) |
| `futures_logreg_l1_pruned` | OHLCV+Futures | 24 | **0.3448** | 0.3249 | **+0.0659** (0.0244) | +0.01591 | 0.0520 | +0.0034 (p=0.45) |

### Uji Signifikansi, Leakage & Robustness Winner OOS

- **Bootstrap 95% CI Accuracy:** `[0.3388, 0.3920]` | **Spearman ρ CI:** `[+0.0253, +0.1352]`
- **OOS Label Shuffle (50 iter):** Acc = `0.3374 ± 0.0120`, Spearman = `+0.0036`
- **Monte Carlo Session Shuffle (20 iter):** Acc = `0.3362 ± 0.0149`

### Breakdown OOS per Kuartal (§14.5)

| Kuartal | N | Model Acc | Persist Acc | Macro F1 | Spearman ρ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2025Q4 | 164 | 0.3902 | 0.2866 | 0.2893 | +0.0725 |
| 2026Q1 | 270 | 0.3407 | 0.2889 | 0.2994 | -0.0323 |
| 2026Q2 | 273 | 0.3443 | 0.3077 | 0.3110 | +0.0570 |
| 2026Q3 | 276 | 0.3913 | 0.3732 | 0.3153 | +0.1370 |
| 2026Q4 | 183 | 0.3661 | 0.2787 | 0.3251 | +0.0595 |

### Top-10 Fitur (OHLCV + Futures Positioning)

| Fitur | Tipe | Mean |L2 Coef| | L1 Zeroed? | Perm F1 |
| :--- | :--- | ---: | :---: | ---: |
| `volume_zscore` | OHLCV | 0.0652 | Tidak | +0.0129 |
| `dow_sin` | OHLCV | 0.0988 | Tidak | +0.0031 |
| `ls_ratio_imbalance` | Futures | 0.0389 | Tidak | +0.0189 |
| `efficiency_ratio` | OHLCV | 0.0633 | Tidak | +0.0073 |
| `taker_imbalance_abs` | Futures | 0.0364 | Tidak | +0.0133 |
| `funding_zscore_30d` | Futures | 0.0445 | Tidak | +0.0076 |
| `funding_abs` | Futures | 0.0336 | Ya | +0.0091 |
| `hurst_exponent` | OHLCV | 0.0290 | Tidak | +0.0094 |
| `rolling_mean_er` | OHLCV | 0.0396 | Tidak | +0.0054 |
| `monotonicity_count` | OHLCV | 0.0303 | Tidak | +0.0060 |

## Model B — Volatility (`BTCUSDT`)

- **Pemenang Walk-Forward Validation:** `futures_gbt` (`OHLCV+Futures`, `8` fitur)
- **Best OHLCV-only (Val):** `ohlcv_gbt` | **Best OHLCV+Futures (Val):** `futures_gbt`

| Model / Baseline | Track | Fitur | OOS Acc | Macro F1 | Spearman ρ (p-val) | Tertile Spread | ECE | ΔAcc vs Base (p McNemar) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: `persistence_prev` | — | — | 0.4631 | 0.4541 | — | — | — | — |
| Baseline: `persistence_same_sess` *(best base)* | — | — | 0.5292 | 0.5220 | — | — | — | — |
| Baseline: `class_prior` | — | — | 0.3611 | 0.1769 | — | — | — | — |
| `ohlcv_logreg_full` | OHLCV | 21 | **0.6003** | 0.5803 | **+0.6845** (6.03e-162) | +0.00099 | 0.0699 | +0.0712 (p=5.22e-05) |
| `ohlcv_logreg_trimmed` | OHLCV | 12 | **0.6072** | 0.5859 | **+0.6844** (7.05e-162) | +0.00099 | 0.0762 | +0.0780 (p=1.31e-05) |
| `ohlcv_rf` | OHLCV | 12 | **0.6269** | 0.6042 | **+0.7403** (6.12e-203) | +0.00101 | 0.0601 | +0.0978 (p=5.96e-08) |
| `ohlcv_gbt` | OHLCV | 12 | **0.6252** | 0.5916 | **+0.7400** (9.49e-203) | +0.00101 | 0.0274 | +0.0961 (p=2.02e-07) |
| `futures_logreg_full` | OHLCV+Futures | 30 | **0.6184** | 0.5964 | **+0.6810** (1.01e-159) | +0.00098 | 0.0822 | +0.0892 (p=3.01e-07) |
| `futures_logreg_trimmed` | OHLCV+Futures | 8 | **0.6021** | 0.5889 | **+0.6754** (4.01e-156) | +0.00098 | 0.0428 | +0.0729 (p=3.52e-05) |
| `futures_rf` | OHLCV+Futures | 8 | **0.6381** | 0.6191 | **+0.7405** (3.98e-203) | +0.00101 | 0.0718 | +0.1089 (p=1.5e-09) |
| `futures_gbt` **★** | OHLCV+Futures | 8 | **0.6278** | 0.6068 | **+0.7464** (4.07e-208) | +0.00104 | 0.0189 | +0.0986 (p=8.34e-08) |
| `futures_logreg_l1_pruned` | OHLCV+Futures | 18 | **0.6278** | 0.6060 | **+0.6814** (6.2e-160) | +0.00097 | 0.0777 | +0.0986 (p=1.55e-08) |

### Uji Signifikansi, Leakage & Robustness Winner OOS

- **Bootstrap 95% CI Accuracy:** `[0.6003, 0.6544]` | **Spearman ρ CI:** `[+0.7154, +0.7738]`
- **OOS Label Shuffle (50 iter):** Acc = `0.3351 ± 0.0137`, Spearman = `-0.0058`
- **Monte Carlo Session Shuffle (20 iter):** Acc = `0.3333 ± 0.0240`

### Breakdown OOS per Kuartal (§14.5)

| Kuartal | N | Model Acc | Persist Acc | Macro F1 | Spearman ρ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2025Q4 | 164 | 0.5610 | 0.4939 | 0.5345 | +0.7549 |
| 2026Q1 | 270 | 0.6889 | 0.5519 | 0.6576 | +0.7579 |
| 2026Q2 | 273 | 0.6190 | 0.5348 | 0.5950 | +0.7459 |
| 2026Q3 | 276 | 0.6232 | 0.5217 | 0.5985 | +0.7754 |
| 2026Q4 | 183 | 0.6175 | 0.5301 | 0.5823 | +0.7073 |

### Top-10 Fitur (OHLCV + Futures Positioning)

| Fitur | Tipe | Mean |L2 Coef| | L1 Zeroed? | Perm F1 |
| :--- | :--- | ---: | :---: | ---: |
| `volume_zscore` | OHLCV | 0.3253 | Tidak | +0.0492 |
| `dow_sin` | OHLCV | 0.2141 | Tidak | +0.0701 |
| `atr_normalized` | OHLCV | 0.1345 | Tidak | +0.0175 |
| `sess_asia` | OHLCV | 0.1439 | Tidak | +0.0092 |
| `realized_volatility` | OHLCV | 0.1196 | Ya | +0.0138 |
| `sess_ny` | OHLCV | 0.1096 | Tidak | +0.0167 |
| `oi_zscore_30d` | Futures | 0.1166 | Tidak | -0.0047 |
| `oi_change_pct` | Futures | 0.0672 | Tidak | +0.0032 |
| `shannon_entropy` | OHLCV | 0.0667 | Tidak | +0.0017 |
| `ls_ratio_imbalance` | Futures | 0.0618 | Tidak | -0.0036 |
