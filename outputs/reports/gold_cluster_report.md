# Laporan Eksperimen Gold-Cluster (`XAUUSD` 2021–2026 + `PAXGUSDT` + `XAUTUSDT` + `XAUUSDT`)

- **Normalisasi fitur:** Per-pair `StandardScaler` fit ketat hanya pada data training masing-masing instrumen (`clip ±5σ`, zero lookahead).
- **Purging lintas instrumen:** Seluruh data training dari keempat pair emas dipotong ketat `target_close <= oos_start - 72 jam` sebelum periode OOS `PAXGUSDT` (`2026-08-17` → `2026-11-30`).

## 1. Ringkasan Dataset Emas

| Instrumen | Sumber | Jumlah Sesi Berlabel (252-warmup) | Rentang Waktu (UTC) |
| :--- | :--- | ---: | :--- |
| **XAUUSD** | Dukascopy Spot Gold | 3,227 | `2021-08-06` → `2026-08-27` |
| **PAXGUSDT** | Binance Futures UM | 1,584 | `2025-06-21` → `2026-11-30` |
| **XAUUSDT** | Binance Futures UM | 807 | `2026-03-07` → `2026-11-30` |
| **XAUTUSDT** | Binance Futures UM | 490 | `2026-06-20` → `2026-11-30` |

## 2. Hasil Standalone `XAUUSD` Dukascopy (2021–2026, ~5 Tahun)

| Target | Winner (WF Val) | N OOS | Periode OOS | Best Base Acc | Model OOS Acc | Macro F1 | Spearman ρ (p-val) | ΔAcc vs Base (p McNemar) | Shuffle Acc |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Efficiency** | `logreg_l2_trimmed` | 645 | `2025-03-12` → `2026-08-27` | 0.3287 (`class_prior`) | **0.3318** | 0.2595 | **+0.0069** (0.862) | +0.0031 (p=0.479) | 0.3251 |
| **Volatility** | `logreg_l2_trimmed` | 645 | `2025-03-12` → `2026-08-27` | 0.5767 (`persistence_same_sess`) | **0.5411** | 0.4529 | **+0.6614** (2.18e-82) | -0.0357 (p=0.941) | 0.3998 |

## 3. Perbandingan Head-to-Head di Locked OOS `PAXGUSDT` (317 sesi: `2026-08-17` → `2026-11-30`)

### Model A — Efficiency

| Strategi Training | Train Rows (Total) | Winner (WF Val) | OOS Acc | Macro F1 | Spearman ρ (p-val) | Tertile Spread | ECE | ΔAcc vs Persist (p McNemar) | Shuffle Acc |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: `persistence_prev` | — | — | 0.3438 | 0.3432 | — | — | — | — | — |
| **PAXGUSDT Standalone (20 bln)** | 1,258 | `logreg_l2_trimmed` | **0.3722** | 0.3623 | **+0.1301** (0.0205) | +0.03004 | 0.0221 | +0.0284 (p=0.259) | 0.3396 |
| **XAUUSD (2021–26) → PAXG Transfer** | 3,210 | `random_forest` | **0.3470** | 0.3458 | **+0.0074** (0.896) | -0.00127 | 0.0112 | +0.0032 (p=0.5) | 0.3324 |
| **Pooled Gold Cluster (Uniform)** | 5,110 | `gbt` | **0.3375** | 0.3362 | **+0.0953** (0.0902) | +0.02346 | 0.0630 | -0.0063 (p=0.599) | 0.3348 |
| **Pooled Gold Cluster (Time-Weighted)** | 5,110 | `random_forest` | **0.3754** | 0.3749 | **+0.0572** (0.31) | +0.00829 | 0.0142 | +0.0315 (p=0.227) | 0.3366 |

*Detail semua arsitektur di `Pooled Gold Cluster (Time-Weighted)` — Model A — Efficiency:*
- `logreg_l2`: Acc `0.3722`, Macro F1 `0.3704`, Spearman `+0.0812` (`p=0.149`), ΔAcc `+0.0284` (`p=0.264`)
- `random_forest`: Acc `0.3754`, Macro F1 `0.3749`, Spearman `+0.0572` (`p=0.31`), ΔAcc `+0.0315` (`p=0.227`)
- `gbt`: Acc `0.3312`, Macro F1 `0.3311`, Spearman `+0.0593` (`p=0.293`), ΔAcc `-0.0126` (`p=0.672`)

### Model B — Volatility

| Strategi Training | Train Rows (Total) | Winner (WF Val) | OOS Acc | Macro F1 | Spearman ρ (p-val) | Tertile Spread | ECE | ΔAcc vs Persist (p McNemar) | Shuffle Acc |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: `persistence_prev` | — | — | 0.4543 | 0.4502 | — | — | — | — | — |
| **PAXGUSDT Standalone (20 bln)** | 1,258 | `gbt` | **0.6183** | 0.6232 | **+0.6725** (4.48e-43) | +0.00059 | 0.1400 | +0.1640 (p=2.05e-06) | 0.3281 |
| **XAUUSD (2021–26) → PAXG Transfer** | 3,210 | `logreg_l2` | **0.5678** | 0.5047 | **+0.5562** (3.88e-27) | +0.00047 | 0.0743 | +0.1136 (p=0.000714) | 0.3473 |
| **Pooled Gold Cluster (Uniform)** | 5,110 | `gbt` | **0.6151** | 0.6094 | **+0.7154** (5.53e-51) | +0.00064 | 0.0886 | +0.1609 (p=4.14e-06) | 0.3298 |
| **Pooled Gold Cluster (Time-Weighted)** | 5,110 | `gbt` | **0.6120** | 0.6017 | **+0.7123** (2.37e-50) | +0.00061 | 0.0910 | +0.1577 (p=5.83e-06) | 0.3393 |

*Detail semua arsitektur di `Pooled Gold Cluster (Time-Weighted)` — Model B — Volatility:*
- `logreg_l2`: Acc `0.6372`, Macro F1 `0.5980`, Spearman `+0.6453` (`p=1e-38`), ΔAcc `+0.1830` (`p=9.3e-08`)
- `random_forest`: Acc `0.5836`, Macro F1 `0.5489`, Spearman `+0.6980` (`p=1.31e-47`), ΔAcc `+0.1293` (`p=9.47e-05`)
- `gbt`: Acc `0.6120`, Macro F1 `0.6017`, Spearman `+0.7123` (`p=2.37e-50`), ΔAcc `+0.1577` (`p=5.83e-06`)
