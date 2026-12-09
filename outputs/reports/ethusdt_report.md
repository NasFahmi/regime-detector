# Laporan Training Khusus `ETHUSDT` (OHLCV vs Futures Positioning — PRD §14 & §15)

- **Sampel aligned (OHLCV + Funding Rate + 5m Open Interest + Taker Flow):** `4,468` sesi berlabel (`2021-12-16` → `2026-11-30`)
- **Split 3 bagian (§14):** `Train=2,672` | `Val=893` | `Locked OOS=894` (`2026-02-06` → `2026-11-30`)
- **Fitur tambahan Futures (9 fitur, zero-lookahead `< target_open`):** `funding_last`, `funding_abs`, `funding_zscore_30d`, `oi_change_pct`, `oi_change_abs_pct`, `oi_24h_change_pct`, `oi_zscore_30d`, `ls_ratio_imbalance`, `taker_imbalance_abs`.

## Model A — Efficiency (`ETHUSDT`)

- **Pemenang Walk-Forward Validation:** `ohlcv_rf` (`OHLCV`, `8` fitur)
- **Best OHLCV-only (Val):** `ohlcv_rf` | **Best OHLCV+Futures (Val):** `futures_rf`

| Model / Baseline | Track | Fitur | OOS Acc | Macro F1 | Spearman ρ (p-val) | Tertile Spread | ECE | ΔAcc vs Base (p McNemar) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: `persistence_prev` | — | — | 0.3389 | 0.3389 | — | — | — | — |
| Baseline: `persistence_same_sess` *(best base)* | — | — | 0.3602 | 0.3602 | — | — | — | — |
| Baseline: `class_prior` | — | — | 0.3255 | 0.1637 | — | — | — | — |
| `ohlcv_logreg_full` | OHLCV | 21 | **0.3356** | 0.3248 | **+0.0231** (0.49) | +0.00608 | 0.0379 | -0.0246 (p=0.862) |
| `ohlcv_logreg_trimmed` | OHLCV | 8 | **0.3389** | 0.3209 | **+0.0089** (0.792) | +0.00694 | 0.0283 | -0.0213 (p=0.829) |
| `ohlcv_rf` **★** | OHLCV | 8 | **0.3266** | 0.3107 | **+0.0053** (0.875) | +0.00503 | 0.0463 | -0.0336 (p=0.931) |
| `ohlcv_gbt` | OHLCV | 8 | **0.3311** | 0.3267 | **-0.0053** (0.874) | +0.00023 | 0.0779 | -0.0291 (p=0.912) |
| `futures_logreg_full` | OHLCV+Futures | 30 | **0.3132** | 0.2925 | **+0.0062** (0.852) | +0.00458 | 0.0739 | -0.0470 (p=0.979) |
| `futures_logreg_trimmed` | OHLCV+Futures | 16 | **0.3020** | 0.2721 | **-0.0081** (0.808) | +0.00427 | 0.0811 | -0.0582 (p=0.994) |
| `futures_rf` | OHLCV+Futures | 16 | **0.3400** | 0.3206 | **-0.0036** (0.913) | +0.00296 | 0.0349 | -0.0201 (p=0.817) |
| `futures_gbt` | OHLCV+Futures | 16 | **0.3333** | 0.3321 | **+0.0039** (0.907) | +0.00365 | 0.0706 | -0.0268 (p=0.884) |
| `futures_logreg_l1_pruned` | OHLCV+Futures | 21 | **0.3333** | 0.3160 | **+0.0119** (0.722) | +0.00590 | 0.0416 | -0.0268 (p=0.88) |

### Uji Signifikansi, Leakage & Robustness Winner OOS

- **Bootstrap 95% CI Accuracy:** `[0.2953, 0.3568]` | **Spearman ρ CI:** `[-0.0622, +0.0766]`
- **OOS Label Shuffle (50 iter):** Acc = `0.3333 ± 0.0142`, Spearman = `-0.0045`
- **Monte Carlo Session Shuffle (20 iter):** Acc = `0.3297 ± 0.0141`

### Breakdown OOS per Kuartal (§14.5)

| Kuartal | N | Model Acc | Persist Acc | Macro F1 | Spearman ρ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2026Q1 | 162 | 0.3333 | 0.3272 | 0.3271 | +0.0165 |
| 2026Q2 | 273 | 0.3150 | 0.3663 | 0.2964 | -0.0072 |
| 2026Q3 | 276 | 0.3007 | 0.3804 | 0.2807 | -0.0018 |
| 2026Q4 | 183 | 0.3770 | 0.3497 | 0.3576 | +0.0067 |

### Top-10 Fitur (OHLCV + Futures Positioning)

| Fitur | Tipe | Mean |L2 Coef| | L1 Zeroed? | Perm F1 |
| :--- | :--- | ---: | :---: | ---: |
| `dow_sin` | OHLCV | 0.0754 | Tidak | +0.0120 |
| `atr_normalized` | OHLCV | 0.1897 | Ya | -0.0099 |
| `realized_volatility` | OHLCV | 0.1644 | Ya | -0.0066 |
| `funding_abs` | Futures | 0.0940 | Tidak | +0.0001 |
| `dow_cos` | OHLCV | 0.0232 | Tidak | +0.0067 |
| `ls_ratio_imbalance` | Futures | 0.0292 | Tidak | +0.0057 |
| `funding_last` | Futures | 0.0868 | Ya | -0.0069 |
| `autocorr_lag1` | OHLCV | 0.0283 | Tidak | +0.0046 |
| `hurst_exponent` | OHLCV | 0.0102 | Tidak | +0.0055 |
| `oi_24h_change_pct` | Futures | 0.0251 | Tidak | +0.0032 |

## Model B — Volatility (`ETHUSDT`)

- **Pemenang Walk-Forward Validation:** `futures_gbt` (`OHLCV+Futures`, `16` fitur)
- **Best OHLCV-only (Val):** `ohlcv_gbt` | **Best OHLCV+Futures (Val):** `futures_gbt`

| Model / Baseline | Track | Fitur | OOS Acc | Macro F1 | Spearman ρ (p-val) | Tertile Spread | ECE | ΔAcc vs Base (p McNemar) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: `persistence_prev` | — | — | 0.4530 | 0.4499 | — | — | — | — |
| Baseline: `persistence_same_sess` *(best base)* | — | — | 0.5336 | 0.5310 | — | — | — | — |
| Baseline: `class_prior` | — | — | 0.3423 | 0.1700 | — | — | — | — |
| `ohlcv_logreg_full` | OHLCV | 21 | **0.6018** | 0.5835 | **+0.6681** (1.22e-116) | +0.00113 | 0.0369 | +0.0682 (p=0.000777) |
| `ohlcv_logreg_trimmed` | OHLCV | 16 | **0.5996** | 0.5807 | **+0.6697** (2.23e-117) | +0.00115 | 0.0318 | +0.0660 (p=0.00111) |
| `ohlcv_rf` | OHLCV | 16 | **0.5884** | 0.5672 | **+0.7002** (1.07e-132) | +0.00118 | 0.0368 | +0.0548 (p=0.00666) |
| `ohlcv_gbt` | OHLCV | 16 | **0.6029** | 0.5879 | **+0.6990** (4.94e-132) | +0.00118 | 0.0217 | +0.0694 (p=0.000811) |
| `futures_logreg_full` | OHLCV+Futures | 30 | **0.5917** | 0.5661 | **+0.6595** (1.09e-112) | +0.00113 | 0.0308 | +0.0582 (p=0.0038) |
| `futures_logreg_trimmed` | OHLCV+Futures | 16 | **0.5940** | 0.5707 | **+0.6594** (1.24e-112) | +0.00111 | 0.0429 | +0.0604 (p=0.0027) |
| `futures_rf` | OHLCV+Futures | 16 | **0.5828** | 0.5620 | **+0.6955** (3.37e-130) | +0.00115 | 0.0237 | +0.0492 (p=0.014) |
| `futures_gbt` **★** | OHLCV+Futures | 16 | **0.5772** | 0.5535 | **+0.6816** (3.8e-123) | +0.00113 | 0.0300 | +0.0436 (p=0.023) |
| `futures_logreg_l1_pruned` | OHLCV+Futures | 14 | **0.5951** | 0.5724 | **+0.6678** (1.75e-116) | +0.00114 | 0.0302 | +0.0615 (p=0.00221) |

### Uji Signifikansi, Leakage & Robustness Winner OOS

- **Bootstrap 95% CI Accuracy:** `[0.5459, 0.6119]` | **Spearman ρ CI:** `[+0.6388, +0.7212]`
- **OOS Label Shuffle (50 iter):** Acc = `0.3366 ± 0.0140`, Spearman = `-0.0052`
- **Monte Carlo Session Shuffle (20 iter):** Acc = `0.3364 ± 0.0208`

### Breakdown OOS per Kuartal (§14.5)

| Kuartal | N | Model Acc | Persist Acc | Macro F1 | Spearman ρ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2026Q1 | 162 | 0.5679 | 0.4877 | 0.5546 | +0.6748 |
| 2026Q2 | 273 | 0.5421 | 0.5934 | 0.5106 | +0.6733 |
| 2026Q3 | 276 | 0.6014 | 0.5399 | 0.5714 | +0.6971 |
| 2026Q4 | 183 | 0.6011 | 0.4754 | 0.5585 | +0.6504 |

### Top-10 Fitur (OHLCV + Futures Positioning)

| Fitur | Tipe | Mean |L2 Coef| | L1 Zeroed? | Perm F1 |
| :--- | :--- | ---: | :---: | ---: |
| `dow_sin` | OHLCV | 0.2488 | Tidak | +0.0621 |
| `volume_zscore` | OHLCV | 0.2978 | Tidak | +0.0262 |
| `atr_normalized` | OHLCV | 0.2265 | Tidak | +0.0323 |
| `sess_asia` | OHLCV | 0.1805 | Tidak | +0.0344 |
| `sess_ny` | OHLCV | 0.1533 | Tidak | +0.0253 |
| `realized_volatility` | OHLCV | 0.1701 | Ya | +0.0137 |
| `volume_sum` | OHLCV | 0.1171 | Tidak | +0.0183 |
| `shannon_entropy` | OHLCV | 0.0969 | Tidak | -0.0024 |
| `funding_abs` | Futures | 0.0936 | Tidak | +0.0001 |
| `rolling_mean_er` | OHLCV | 0.0913 | Tidak | -0.0066 |
