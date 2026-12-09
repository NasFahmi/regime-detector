# Laporan Eksekusi Market Regime Model (PAXGUSDT & Cross-Pair)

- **Timeframe bar internal:** `5min` (di-resample dari Binance M1)
- **Definisi sesi (UTC):** Asia `00:00–08:00`, London `07:00–16:00`, NY `12:00–21:00` dengan *cutoff* fitur ketat sebelum *open* sesi target (zero lookahead)
- **Threshold rolling:** 252 sesi selesai sebelumnya (persentil ke-33 & ke-67), 3 kelas
- **Protokol OOS (§14):** Split 3 bagian `60% Train / 20% Validation / 20% Locked OOS` + *purging* 9 sesi + walk-forward 5-fold di dalam Train+Validation

## 1. Validasi Empiris Profil 24 Jam (PRD §4 & §12)

| Pair | Asia Vol (USD/hr) | London Vol (USD/hr) | NY Vol (USD/hr) | Dead 21–24 (USD/hr) | Asia RV% | London RV% | NY RV% | Dead RV% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PAXGUSDT** | $4,246,578 | $5,617,003 | $5,735,491 | $3,700,225 | 0.2027% | 0.2265% | 0.2268% | 0.1783% |
| **BTCUSDT** | $426,060,156 | $634,284,935 | $719,088,788 | $421,100,348 | 0.4778% | 0.5525% | 0.6147% | 0.5397% |
| **ETHUSDT** | $263,487,991 | $377,152,810 | $420,744,751 | $249,571,178 | 0.6365% | 0.7205% | 0.7956% | 0.7022% |

## 2. Hasil Model A — Efficiency (`PAXGUSDT`)

- **Sampel:** 1584 sesi berlabel (`Train=941`, `Val=317`, `Locked OOS=317` | periode OOS: `2026-08-17` s/d `2026-11-30`)
- **Pemenang berdasarkan Walk-Forward Validation:** `logreg_l2_trimmed` (9 fitur)

### Perbandingan Locked OOS vs Baseline (§9, §13, §14.4)

| Model / Baseline | Acc (OOS) | Macro F1 | Spearman ρ (p-val) | Tertile Spread (Top − Bot) | ECE | Brier | ΔAcc vs Best Base (p McNemar) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: `persistence_prev` *(best base)* | 0.3438 | 0.3432 | — | — | — | — | — |
| Baseline: `persistence_same_sess` | 0.2997 | 0.2997 | — | — | — | — | — |
| Baseline: `class_prior` | 0.3407 | 0.1694 | — | — | — | — | — |
| `logreg_l2_full` (21f) | 0.3754 | 0.3729 | +0.1148 (0.0411) | +0.02630 | 0.0191 | 0.6635 | +0.0315 (p=0.228) |
| `logreg_l2_trimmed` (9f) **★** | 0.3722 | 0.3623 | +0.1301 (0.0205) | +0.03004 | 0.0221 | 0.6622 | +0.0284 (p=0.259) |
| `random_forest` (9f) | 0.3659 | 0.3627 | +0.0884 (0.116) | +0.01938 | 0.0257 | 0.6732 | +0.0221 (p=0.308) |
| `gbt` (9f) | 0.3407 | 0.3406 | +0.0578 (0.305) | +0.01217 | 0.1115 | 0.6937 | -0.0032 (p=0.566) |

### Uji Signifikansi, Leakage & Robustness Winner OOS (§9, §14.6–14.7)

- **Bootstrap 95% CI Accuracy:** `[0.3186, 0.4227]` | **Macro F1 CI:** `[0.3084, 0.4104]` | **Spearman ρ CI:** `[+0.0198, +0.2320]`
- **OOS Label Shuffle Test (deteksi leakage, 50 iter):** Acc = `0.3396 ± 0.0247`, Spearman ρ = `-0.0031 ± 0.0594`
- **Monte Carlo Session Shuffle (25 iter):** Acc = `0.3307 ± 0.0192`, Macro F1 = `0.3237 ± 0.0192`

### Breakdown OOS per Kuartal (§14.5)

| Kuartal | N | Model Acc | Persist Acc | Macro F1 | Spearman ρ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2026Q3 | 134 | 0.3881 | 0.3358 | 0.3825 | +0.1351 |
| 2026Q4 | 183 | 0.3607 | 0.3497 | 0.3464 | +0.1236 |

### Cross-Session Generalization Matrix di Validation (§9)

| Train \ Test (Acc / ρ) | Asia | London | NY |
| :--- | :---: | :---: | :---: |
| **Asia** | 0.387 / +0.073 | 0.362 / +0.125 | 0.321 / +0.098 |
| **London** | 0.340 / +0.040 | 0.333 / -0.011 | 0.255 / +0.018 |
| **NY** | 0.415 / +0.092 | 0.286 / +0.012 | 0.330 / +0.002 |

## 2. Hasil Model B — Volatility (`PAXGUSDT`)

- **Sampel:** 1584 sesi berlabel (`Train=941`, `Val=317`, `Locked OOS=317` | periode OOS: `2026-08-17` s/d `2026-11-30`)
- **Pemenang berdasarkan Walk-Forward Validation:** `gbt` (9 fitur)

### Perbandingan Locked OOS vs Baseline (§9, §13, §14.4)

| Model / Baseline | Acc (OOS) | Macro F1 | Spearman ρ (p-val) | Tertile Spread (Top − Bot) | ECE | Brier | ΔAcc vs Best Base (p McNemar) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: `persistence_prev` *(best base)* | 0.4543 | 0.4502 | — | — | — | — | — |
| Baseline: `persistence_same_sess` | 0.4543 | 0.4498 | — | — | — | — | — |
| Baseline: `class_prior` | 0.3312 | 0.1659 | — | — | — | — | — |
| `logreg_l2_full` (21f) | 0.6088 | 0.6084 | +0.6507 (1.47e-39) | +0.00055 | 0.0762 | 0.4830 | +0.1546 (p=1.12e-05) |
| `logreg_l2_trimmed` (9f) | 0.5994 | 0.6013 | +0.6485 (3.24e-39) | +0.00054 | 0.0646 | 0.4842 | +0.1451 (p=1.9e-05) |
| `random_forest` (9f) | 0.6467 | 0.6529 | +0.7098 (7.35e-50) | +0.00058 | 0.0309 | 0.4405 | +0.1924 (p=6.83e-09) |
| `gbt` (9f) **★** | 0.6183 | 0.6232 | +0.6725 (4.48e-43) | +0.00059 | 0.1400 | 0.5000 | +0.1640 (p=2.05e-06) |

### Uji Signifikansi, Leakage & Robustness Winner OOS (§9, §14.6–14.7)

- **Bootstrap 95% CI Accuracy:** `[0.5678, 0.6688]` | **Macro F1 CI:** `[0.5729, 0.6697]` | **Spearman ρ CI:** `[+0.5922, +0.7409]`
- **OOS Label Shuffle Test (deteksi leakage, 50 iter):** Acc = `0.3281 ± 0.0283`, Spearman ρ = `+0.0185 ± 0.0573`
- **Monte Carlo Session Shuffle (25 iter):** Acc = `0.3403 ± 0.0420`, Macro F1 = `0.3350 ± 0.0391`

### Breakdown OOS per Kuartal (§14.5)

| Kuartal | N | Model Acc | Persist Acc | Macro F1 | Spearman ρ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2026Q3 | 134 | 0.5970 | 0.4179 | 0.6047 | +0.6769 |
| 2026Q4 | 183 | 0.6339 | 0.4809 | 0.6359 | +0.6695 |

### Cross-Session Generalization Matrix di Validation (§9)

| Train \ Test (Acc / ρ) | Asia | London | NY |
| :--- | :---: | :---: | :---: |
| **Asia** | 0.519 / +0.460 | 0.410 / +0.572 | 0.491 / +0.551 |
| **London** | 0.387 / +0.423 | 0.695 / +0.742 | 0.660 / +0.740 |
| **NY** | 0.311 / +0.368 | 0.733 / +0.757 | 0.708 / +0.752 |

## 3. Uji Generalisasi Lintas Pair — Cross-Pair Testing (§15)

### Model A — Efficiency

| Pair | Mode | Model | Best Base Acc | Model OOS Acc | Macro F1 | Spearman ρ (p-val) | ΔAcc vs Base (p) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **PAXGUSDT** | Retrain | `logreg_l2_trimmed` | 0.3438 (`persistence_prev`) | 0.3722 | 0.3623 | +0.1301 (0.0205) | +0.0284 (p=0.259) |
| **BTCUSDT** | Retrain | `random_forest` | 0.3367 (`persistence_prev`) | 0.3593 | 0.3368 | +0.0940 (0.000318) | +0.0225 (p=0.12) |
| **BTCUSDT** | Zero-Shot (from PAXG) | `logreg_l2_trimmed` | 0.3367 (`persistence_prev`) | 0.3388 | 0.3034 | +0.0215 (0.41) | +0.0020 (p=0.468) |
| **ETHUSDT** | Retrain | `random_forest` | 0.3518 (`persistence_same_sess`) | 0.3470 | 0.3400 | +0.0597 (0.0224) | -0.0048 (p=0.618) |
| **ETHUSDT** | Zero-Shot (from PAXG) | `logreg_l2_trimmed` | 0.3518 (`persistence_same_sess`) | 0.3477 | 0.2750 | +0.0001 (0.998) | -0.0041 (p=0.609) |

### Model B — Volatility

| Pair | Mode | Model | Best Base Acc | Model OOS Acc | Macro F1 | Spearman ρ (p-val) | ΔAcc vs Base (p) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **PAXGUSDT** | Retrain | `gbt` | 0.4543 (`persistence_prev`) | 0.6183 | 0.6232 | +0.6725 (4.48e-43) | +0.1640 (p=2.05e-06) |
| **BTCUSDT** | Retrain | `gbt` | 0.5260 (`persistence_same_sess`) | 0.6257 | 0.6146 | +0.7072 (2.31e-222) | +0.0997 (p=1.44e-09) |
| **BTCUSDT** | Zero-Shot (from PAXG) | `gbt` | 0.5260 (`persistence_same_sess`) | 0.5758 | 0.5204 | +0.6557 (1.15e-180) | +0.0499 (p=0.00151) |
| **ETHUSDT** | Retrain | `logreg_l2_full` | 0.5314 (`persistence_same_sess`) | 0.5628 | 0.5380 | +0.6506 (5.56e-177) | +0.0314 (p=0.0295) |
| **ETHUSDT** | Zero-Shot (from PAXG) | `gbt` | 0.5314 (`persistence_same_sess`) | 0.5212 | 0.4224 | +0.6285 (9.59e-162) | -0.0102 (p=0.738) |

## 4. Perbandingan Feature Importance Lintas Pair (§15)

### Top Fitur — Efficiency (Mean |L2 Coef| & L1 Zeroed)

| Fitur | PAXG L2 | BTC L2 | ETH L2 | Di-nol-kan oleh L1 pada |
| :--- | ---: | ---: | ---: | :--- |
| `shannon_entropy` | 0.0548 | 0.0017 | 0.0116 | BTCUSDT |
| `hurst_exponent` | 0.0530 | 0.0207 | 0.0210 | — |
| `autocorr_lag2` | 0.0479 | 0.0263 | 0.0138 | ETHUSDT |
| `fractal_dimension` | 0.0402 | 0.0106 | 0.0164 | BTCUSDT, ETHUSDT |
| `volume_zscore` | 0.0379 | 0.0243 | 0.0272 | PAXGUSDT |
| `session_range_pct` | 0.0359 | 0.0148 | 0.0062 | PAXGUSDT, ETHUSDT |
| `efficiency_ratio` | 0.0300 | 0.0196 | 0.0104 | PAXGUSDT |
| `dow_sin` | 0.0289 | 0.0904 | 0.0493 | PAXGUSDT |
| `realized_volatility` | 0.0264 | 0.0110 | 0.0195 | PAXGUSDT, BTCUSDT |
| `dow_cos` | 0.0255 | 0.0182 | 0.0051 | PAXGUSDT, ETHUSDT |
| `r2_linear_trend` | 0.0249 | 0.0204 | 0.0236 | — |
| `atr_normalized` | 0.0239 | 0.0049 | 0.0177 | PAXGUSDT, BTCUSDT, ETHUSDT |

### Top Fitur — Volatility (Mean |L2 Coef| & L1 Zeroed)

| Fitur | PAXG L2 | BTC L2 | ETH L2 | Di-nol-kan oleh L1 pada |
| :--- | ---: | ---: | ---: | :--- |
| `atr_normalized` | 0.9215 | 0.1594 | 0.1558 | — |
| `session_range_pct` | 0.5472 | 0.0624 | 0.0378 | PAXGUSDT, ETHUSDT |
| `volume_zscore` | 0.5436 | 0.4474 | 0.3629 | — |
| `realized_volatility` | 0.5288 | 0.1662 | 0.1095 | PAXGUSDT, ETHUSDT |
| `dow_sin` | 0.3964 | 0.1872 | 0.1402 | — |
| `volume_sum` | 0.3340 | 0.1464 | 0.0830 | — |
| `sess_asia` | 0.2018 | 0.1307 | 0.1263 | — |
| `rolling_mean_er` | 0.1498 | 0.0086 | 0.0180 | BTCUSDT |
| `shannon_entropy` | 0.1483 | 0.1052 | 0.0877 | — |
| `efficiency_ratio` | 0.1269 | 0.0359 | 0.0248 | — |
| `sess_ny` | 0.1244 | 0.0982 | 0.0979 | — |
| `sess_london` | 0.1037 | 0.0325 | 0.0303 | BTCUSDT, ETHUSDT |
