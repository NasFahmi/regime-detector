# Market Regime Detector (`PAXGUSDT` · `BTCUSDT` · `ETHUSDT`)

Sistem prediksi rezim pasar berbasis *walk-forward* (terinspirasi dari metodologi `telonicstrading.com/regime-models.html`) untuk **PAXGUSDT (Gold Hybrid)**, **BTCUSDT**, dan **ETHUSDT**, dilengkapi:

- **2 Model Non-Directional per Sesi:**
  - **Model A — Efficiency:** `Inefficient` / `Neutral` / `Efficient` (apakah sesi berikutnya bergerak searah/bersih atau *choppy/noise*).
  - **Model B — Volatility:** `Rendah` / `Sedang` / `Tinggi` (magnitude volatilitas relatif terhadap 252 sesi selesai sebelumnya).
- **Real-Time Regime Detector & React + TypeScript Dashboard** (`http://127.0.0.1:8765`) dengan jam live UTC/WIB, status sesi aktif, monitor intrabar, dan gauge `0–100` gaya Telonics untuk sesi berikutnya.
- **PostgreSQL 18 Live Forward-Test Tracker (`§14.8`):** otomatis merekam prediksi pre-open sebelum sesi buka dan melakukan *settlement* terhadap hasil aktual pasar setelah sesi tutup.
- **Siap Deploy 1 Perintah** lewat `Dockerfile` (multi-stage) dan `docker-compose.yml`.

> **Disclaimer:** Model ini **tidak memprediksi arah (bullish/bearish)** dan **bukan sinyal entry mandiri**. Output dipakai sebagai filter rezim, *position sizing*, dan pengaturan risiko (SL/grid) untuk strategi lain (mis. EA Gold Trap, CRT per sesi, atau HMM detector).

---

## Ringkasan Performa Locked True OOS (20% Test Set Terkunci)

Seluruh model divalidasi dengan split temporal 3 bagian (`60% Train / 20% Val / 20% Locked OOS`), *purging* 9 sesi (72 jam), *zero-lookahead cutoff*, dan uji *label shuffle* (OOS shuffle acc ≈ `33.4%` — terbukti bebas *leakage*).

| Pair | Model A — Efficiency (Status & OOS) | Model B — Volatility (Status & OOS) |
| :--- | :--- | :--- |
| **`PAXGUSDT`** *(Gold Hybrid)* | **Aktif** (`logreg_l2_trimmed`, 9f)<br>Acc `37.2%` (Base `34.4%`) · **Spearman ρ `+0.130`** (`p=0.021`) · ECE `0.022` | **Aktif** (`Gold Cluster gbt`: `XAUUSD + PAXG + XAU + XAUT`)<br>Acc **`61.5%`** (Base `45.4%`, `p=4.1e-6`) · **Spearman ρ `+0.715`** · ECE `0.089` |
| **`BTCUSDT`** *(Perp Futures)* | **Aktif** (`futures_rf`, 8f: OHLCV + Funding/OI/L-S/Taker)<br>Acc `36.5%` (Base `34.1%`) · **Spearman ρ `+0.079`** (`p=0.007`) · ECE `0.001` | **Aktif** (`futures_gbt`, 8f: OHLCV + OI)<br>Acc **`62.8%`** (Base `52.9%`, `p=8.3e-8`) · **Spearman ρ `+0.746`** · ECE `0.019` |
| **`ETHUSDT`** *(Perp Futures)* | **DISABLED** (`ohlcv_rf`, 8f)<br>Acc `32.7%` · Spearman ρ `+0.005` (`p=0.875`, noise) | **Aktif** (`futures_gbt`, 16f)<br>Acc **`57.7%`** (Base `53.4%`, `p=0.023`) · **Spearman ρ `+0.682`** · ECE `0.030` |

*Model produksi saat ini sudah menjalani production refit dengan arsitektur & hyperparameter terkunci menggunakan seluruh data selesai hingga `2026-12-09`; versi OOS 80% tetap diarsipkan di `outputs/artifacts/oos_audit/`.*

---

## Definisi Sesi & Fitur

Mengikuti konvensi sesi forex/emas spot (sudah tervalidasi profil volume & volatilitas 24 jamnya secara empiris di Binance):

| Sesi | Jam UTC | Jam WIB | Jendela Observasi Pre-Open (Zero Lookahead) |
| :--- | :--- | :--- | :--- |
| **Asia** | `00:00–08:00` | `07:00–15:00` | NY hari sebelumnya (`12:00–21:00 UTC`) |
| **London** | `07:00–16:00` | `14:00–23:00` | Asia pre-open cutoff (`00:00–07:00 UTC`) |
| **New York** | `12:00–21:00` | `19:00–04:00` | London pre-open cutoff (`07:00–12:00 UTC`) |

- **18 Fitur Inti OHLCV (21 kolom):** Efficiency Ratio, Monotonicity, R² linear trend, Autokorelasi lag-1 & lag-2, Hurst exponent, Higuchi Fractal Dimension, Shannon entropy, Realized volatility, ATR ternormalisasi, Session range %, Volume sum, Volume z-score, Inter-session gap, cyclical day-of-week (`sin`/`cos`), one-hot sesi, lag ER sesi sejenis, dan rolling mean ER 9 sesi.
- **9 Fitur Tambahan Perpetual Futures (`BTCUSDT`/`ETHUSDT`):** `funding_last`, `funding_abs`, `funding_zscore_30d`, `oi_change_pct`, `oi_change_abs_pct`, `oi_24h_change_pct`, `oi_zscore_30d`, `ls_ratio_imbalance`, `taker_imbalance_abs`.
- **Aturan Integritas Telonics:** Forecast yang diputuskan pada atau setelah jam open sesi otomatis ditandai `DISCARDED_MISSED_OPEN` (ditegakkan di level kode maupun `CHECK` constraint PostgreSQL).

---

## Struktur Proyek

```text
regime-detector/
├── prd.md                         # Product Requirements Document & Keputusan Desain
├── DEPLOYMENT.md                  # Panduan lengkap deployment Docker & query SQL
├── Dockerfile                     # Multi-stage build (Node 22 React + Python 3.12 Runtime)
├── docker-compose.yml             # Stack PostgreSQL 18 + Regime App (API + Dashboard + Recorder)
├── .env.example                   # Template variabel environment
├── requirements.txt               # Dependensi Python
├── paxg_regime_features.py        # Entrypoint generator 18 fitur
├── db/
│   └── schema.sql                 # Skema PostgreSQL (predictions, actuals, 5m bars, views)
├── src/
│   ├── config.py                  # Konstanta sesi, fitur, window 252, purging
│   ├── sessions.py                # Loader Parquet, resampling M1->M5, profil 24 jam
│   ├── features.py                # Engine 18 fitur zero-lookahead
│   ├── btc_futures.py             # Engine fitur perpetual futures (Funding, OI, L/S, Taker)
│   ├── labeling.py                # Labeling rolling 252-sesi & persistence baseline
│   ├── validation.py              # Purged walk-forward, Spearman, kalibrasi, McNemar, shuffle
│   ├── models.py                  # LogReg L2/L1, Feature Trimming, RF, GBT, Locked OOS
│   ├── cross_pair.py              # Uji generalisasi lintas pair (Zero-shot & Retrain)
│   ├── gold_cluster.py            # Pooled Gold Cluster dengan PerPairNormalizer
│   ├── inference.py               # CLI pre-open forecast dengan miss-the-open guard
│   ├── realtime.py                # Real-time detector engine (Parquet + Live Binance API)
│   └── db.py                      # Repository PostgreSQL (psycopg v3)
├── scripts/
│   ├── serve_realtime.py          # HTTP Server: React Dashboard + Live API + 24/7 PG Recorder
│   ├── forward_test_worker.py     # CLI/daemon pencatat pre-open & settlement aktual Postgres
│   ├── sync_latest_data.py        # Sinkronisasi delta data live Binance ke Parquet lokal
│   ├── production_refit.py        # Production refit model terkunci hingga hari ini
│   ├── run_pipeline.py            # Runner eksperimen utama (PAXG, BTC, ETH + Cross-Pair)
│   ├── run_gold_cluster.py        # Runner eksperimen klaster emas (XAUUSD 2021-2026 + PAXG/XAU/XAUT)
│   ├── train_btc.py               # Runner training OHLCV vs OHLCV+Futures (--symbol BTCUSDT / ETHUSDT)
│   └── convert_dukascopy_xauusd.py
├── dashboard/                     # Frontend React 19 + TypeScript (.tsx) + Vite + Tailwind v4
├── tests/
│   └── test_no_lookahead.py       # Unit test anti-lookahead, purging & inference guard
└── outputs/
    ├── artifacts/                 # Model terkunci (.joblib) & manifest JSON
    ├── reports/                   # Laporan Markdown & JSON hasil eksperimen
    └── charts/                    # Grafik diagnostik PNG
```

---

## Cara Menjalankan

### Opsi A — Deploy Instan dengan Docker Compose (Direkomendasikan)

```bash
cp .env.example .env
# Edit POSTGRES_PASSWORD di .env

docker compose up -d --build
```

Setelah berjalan:
- **Dashboard Real-Time:** `http://localhost:8765`
- **API Real-Time:** `http://localhost:8765/api/realtime`
- **API Forward-Test (PostgreSQL):** `http://localhost:8765/api/forward-test`
- **Healthcheck:** `http://localhost:8765/api/health`

Lihat [DEPLOYMENT.md](file:///Users/user/Data/Project/regime-detector/DEPLOYMENT.md) untuk detail deploy VPS tanpa folder `data/` dan query SQL evaluasi.

---

### Opsi B — Menjalankan Lokal (Tanpa Docker)

#### 1. Setup Environment Python & Frontend
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

cd dashboard && npm install && npm run build && cd ..
```

#### 2. Setup PostgreSQL (Opsional, untuk Forward-Test 2–4 Minggu)
```bash
createdb -h 127.0.0.1 -U postgres regime_detector
cp .env.example .env   # isi DATABASE_URL dengan password Postgres Anda
```

#### 3. Jalankan Server Dashboard + Live API + 24/7 Recorder
```bash
PYTHONPATH=. .venv/bin/python scripts/serve_realtime.py --host 127.0.0.1 --port 8765 --with-recorder
```
*(Untuk development UI dengan hot-reload, jalankan `cd dashboard && npm run dev` di terminal terpisah pada `http://localhost:5173`.)*

---

## Perintah Penting Lainnya

```bash
# 1. Jalankan seluruh unit test (zero-lookahead, purging, miss-the-open guard)
PYTHONPATH=. .venv/bin/pytest -v tests/test_no_lookahead.py

# 2. Forecast pre-open lewat CLI (PAXGUSDT otomatis memakai Gold Hybrid)
PYTHONPATH=. .venv/bin/python -m src.inference --symbol PAXGUSDT
PYTHONPATH=. .venv/bin/python -m src.inference --symbol BTCUSDT
PYTHONPATH=. .venv/bin/python -m src.inference --symbol ETHUSDT

# 3. Sinkronisasi data terbaru dari Binance & refit model produksi
PYTHONPATH=. .venv/bin/python scripts/sync_latest_data.py
PYTHONPATH=. .venv/bin/python scripts/production_refit.py

# 4. Cek ringkasan live forward test dari PostgreSQL
PYTHONPATH=. .venv/bin/python scripts/forward_test_worker.py --status
```

---

## API Endpoints

| Endpoint | Method | Keterangan |
| :--- | :--- | :--- |
| `/` | `GET` | Dashboard React + TypeScript real-time |
| `/api/realtime` | `GET` | Deteksi live saat ini (current session intrabar + next session pre-open gauge) untuk 3 pair (`?force=1` untuk bypass cache 20s) |
| `/api/static` | `GET` | Bundle metrik Locked OOS, profil 24 jam, kalibrasi, dan feature importance |
| `/api/forward-test` | `GET` | Ringkasan akurasi live & riwayat prediksi vs aktual dari PostgreSQL |
| `/api/health` | `GET` | Status kesehatan service untuk Docker/uptime monitor |
