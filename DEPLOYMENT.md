# Deployment Guide — Market Regime Detector (Docker Compose)

Stack ini membungkus **React + TypeScript Dashboard**, **Python Real-Time Regime API** (`PAXGUSDT` Gold Hybrid, `BTCUSDT`, `ETHUSDT`), **24/7 Forward-Test Recorder**, dan **PostgreSQL 18** dalam satu perintah `docker compose`.

## 1. Quick Start (1 Menit)

```bash
# 1. Siapkan environment file (ganti POSTGRES_PASSWORD!)
cp .env.example .env

# 2. Build & jalankan seluruh stack di background
docker compose up -d --build

# 3. Cek status & log
docker compose ps
docker compose logs -f regime-app
```

Setelah container healthy:
- **Dashboard Web (React + TypeScript):** `http://<SERVER_IP>:8765`
- **API Real-Time (untuk EA / bot trading):** `http://<SERVER_IP>:8765/api/realtime`
- **API Forward-Test Scoreboard (PostgreSQL):** `http://<SERVER_IP>:8765/api/forward-test`
- **Healthcheck:** `http://<SERVER_IP>:8765/api/health`

## 2. Yang Berjalan Otomatis 24/7
Di dalam container `regime-app`, background recorder aktif otomatis (`ENABLE_FORWARD_TEST_RECORDER=1`):
- **5 menit sebelum open tiap sesi (`23:55`, `06:55`, `11:55 UTC`):** mencatat prediksi pre-open untuk `PAXGUSDT`, `BTCUSDT`, dan `ETHUSDT` ke tabel `regime_predictions` (dengan constraint DB anti-lookahead `decision_time_utc < target_open_utc`).
- **2+ menit setelah close tiap sesi (`08:02`, `16:02`, `21:02 UTC`):** mengambil candle 5m riil Binance, mencatat hasil aktual ke `session_actuals` & `market_bars_5m`, lalu memperbarui view evaluasi.

## 3. Deploy di VPS Baru (Tanpa Perlu Upload Folder `data/`)
Folder `./data/parquet` bersifat **opsional** sebagai cache agar startup awal lebih cepat (~2 detik). Jika Anda deploy di VPS baru tanpa menyalin `./data/parquet`, `RealtimeRegimeEngine` otomatis melakukan *bootstrap* 100 hari terakhir (cukup untuk 252+ sesi threshold) langsung dari Binance USD-M Futures REST API (~15 detik saat boot pertama).

> **Catatan:** Pastikan file model terkunci `outputs/artifacts/*.joblib` (sekitar ~5 MB total) ikut tersedia saat build image (atau salin ke VPS sebelum `docker compose build`).

## 4. Query Cepat Evaluasi Forward Test 2–4 Minggu di PostgreSQL

```bash
# Ringkasan akurasi live vs baseline persistence per pair
docker compose exec postgres psql -U regime -d regime_detector -c "SELECT * FROM v_forward_test_summary;"

# 20 sesi terakhir (Prediksi Pre-Open vs Realisasi Aktual)
docker compose exec postgres psql -U regime -d regime_detector -c "
SELECT target_open_utc, symbol, session_name, eff_pred_class, actual_eff_class, eff_hit, vol_pred_class, actual_vol_class, vol_hit
FROM v_forward_test_evaluation
ORDER BY target_open_utc DESC
LIMIT 20;
"
```

## 5. Catat Manual / Settle Manual (Opsional)
```bash
docker compose exec regime-app python scripts/forward_test_worker.py --log-pre-open
docker compose exec regime-app python scripts/forward_test_worker.py --settle
docker compose exec regime-app python scripts/forward_test_worker.py --status
```
