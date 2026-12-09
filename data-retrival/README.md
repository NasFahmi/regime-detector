# Binance Futures UM — Monthly Klines Scraper (M1 Only)

Scraper untuk **Binance Vision** `data/futures/um/monthly/klines/` yang **hanya mengambil interval M1 (1m)** untuk pair spesifik dan menyimpan hasilnya ke `../data/{SYMBOL}/`.

> Source: https://data.binance.vision/?prefix=data/futures/um/monthly/klines/
> Struktur server: `data/futures/um/monthly/klines/{SYMBOL}/1m/{SYMBOL}-1m-YYYY-MM.zip`

---

## Lokasi File

- **Script utama:** `data-retrival/binance_futures_m1_scraper.py` → output ke `D:\Project\Python\Bot\dyadix-gold-2\data`
- **Converter Parquet (manual):** `data-retrival/convert_to_parquet.py` → gabung CSV bulanan jadi `data/processed/{symbol}_m1.parquet` (opsional, karena scraper sekarang auto-parquet)
- **Output data:** `data/{SYMBOL}/` berisi `SYMBOL-1m-YYYY-MM.csv` (zip **otomatis dihapus** setelah extract) + `data/processed/{symbol}_m1.parquet` (auto)

Saat ini `data/BTCUSDT/` sudah terisi 80 file CSV (2020-01 → 2026-08, zip sudah dihapus otomatis) dan `data/processed/btcusdt_m1.parquet` sebagai contoh.

---

## Instalasi

```powershell
pip install -r data-retrival/requirements.txt
# minimal: requests, tqdm
```

---

## Penggunaan

### 1. Lihat semua pair yang tersedia (Futures UM)

```powershell
python data-retrival/binance_futures_m1_scraper.py --list
python data-retrival/binance_futures_m1_scraper.py --list --search BTC
python data-retrival/binance_futures_m1_scraper.py --list --search ETH
```

Hasil juga disimpan ke `data-retrival/available_symbols.txt`.

### 2. Download satu pair (semua bulan M1)

```powershell
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT
```

### 3. Download beberapa pair sekaligus

```powershell
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT,ETHUSDT,SOLUSDT --workers 6
```

### 4. Filter rentang bulan

```powershell
# BTCUSDT Jan 2020 - Aug 2026
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT --start 2020-01 --end 2026-08

# hanya 2 bulan terakhir
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT --start 2026-07 --end 2026-08
```

### 5. Dry-run (cek tanpa download)

```powershell
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT --dry-run
```

### 6. Force re-download & verifikasi checksum

```powershell
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT --force
```

### 7. Opsi baru (update: auto-delete zip & auto-parquet)

```powershell
# default sekarang: hapus zip setelah extract + auto parquet ke data/processed
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT

# jika mau simpan zip (jangan hapus)
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT --keep-zip

# jika hanya mau CSV tanpa parquet
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT --no-parquet

# custom parquet dir
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT --processed-dir D:/Project/Python/Bot/dyadix-gold-2/data/processed
```

### 8. Opsi lain

```powershell
# ubah folder output
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT --data-dir D:/data_custom

# paralel 8 thread
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT --workers 8

# hanya download zip, tidak extract (otomatis skip parquet)
python data-retrival/binance_futures_m1_scraper.py --symbols BTCUSDT --no-extract
```

---

## Alur Kerja (M1 Only) — Update Terbaru

1. **Listing via S3 API** `https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix=data/futures/um/monthly/klines/{SYMBOL}/1m/`
2. Filter `.zip` + rentang `YYYY-MM`
3. Download paralel (`--workers`) dengan retry 3x
4. Verifikasi **SHA256** dari file `.CHECKSUM` (`https://data.binance.vision/.../BTCUSDT-1m-YYYY-MM.zip.CHECKSUM`)
5. Extract ke `data/{SYMBOL}/SYMBOL-1m-YYYY-MM.csv` → **otomatis hapus `.zip`** (kecuali `--keep-zip`)
6. Skip otomatis file yang sudah ada (berdasarkan keberadaan CSV + verifikasi checksum) — pakai `--force` untuk overwrite
7. **Auto-convert** semua CSV di `data/{SYMBOL}/` → `data/processed/{symbol}_m1.parquet` (snappy, sorted, dedup) — kecuali `--no-parquet` atau `--no-extract`
   - Lokasi parquet: `D:\Project\Python\Bot\dyadix-gold-2\data\processed`
   - Bisa juga manual via `convert_to_parquet.py` jika mau

### Format CSV (12 kolom, tanpa header)

```
open_time, open, high, low, close, volume, close_time, quote_volume, trades, taker_buy_base, taker_buy_quote, ignore
```

Contoh baris:
```
1577836800000,7189.43,7190.52,7177,7182.44,246.092,1577836859999,1767430.16,336,46.63,334813.19,0
```

---

## Convert ke Parquet (otomatis + manual)

**Otomatis (baru):** scraper sekarang langsung convert setelah download selesai — tidak perlu jalankan manual lagi. Contoh log:
```
[PARQUET] Convert BTCUSDT: 80 CSV -> D:\Project\Python\Bot\dyadix-gold-2\data\processed\btcusdt_m1.parquet
[OK] BTCUSDT parquet: 3,506,400 bars -> D:\Project\Python\Bot\dyadix-gold-2\data\processed\btcusdt_m1.parquet (87 MB)
```

**Manual (opsional, tetap tersedia):**
```powershell
# BTCUSDT (default)
python data-retrival/convert_to_parquet.py --symbol BTCUSDT

# ETHUSDT
python data-retrival/convert_to_parquet.py --symbol ETHUSDT

# Custom output
python data-retrival/convert_to_parquet.py --symbol BTCUSDT --output data/processed/btcusdt_m1.parquet
```

Output ada di `data/processed/{symbol}_m1.parquet` (snappy, sorted by timestamp, deduplicated).

### QVB Fixed: M1 dengan data taker (pilot HYPEUSDT)

Converter sekarang mempertahankan `trades_count`, `taker_buy_volume`, `quote_volume`, dan
`taker_buy_quote_volume` dari CSV Binance, selain OHLCV. File ber-header (`count`) dan
file lama tanpa header sama-sama didukung. CSV harian yang tersedia di folder simbol
juga digabungkan dengan CSV bulanan; jika ada kolom taker yang hilang, konversi gagal
tanpa mengganti Parquet lama.

```powershell
python data-retrival/convert_to_parquet.py --symbol HYPEUSDT --complete-h1-output data/processed/hypeusdt_h1_qvb_fixed.parquet
```

`hypeusdt_h1_qvb_fixed.parquet` hanya memuat jam dengan tepat 60 bar M1 untuk indikator
PRD. Backtest eksekusi intrabar tetap memakai `hypeusdt_m1.parquet`. Histori funding
HYPEUSDT diambil terpisah; funding tidak tersedia dalam CSV kline. Setelah mengunduh
arsip bulanan Binance Vision dari
`data/futures/um/monthly/fundingRate/HYPEUSDT/` ke `data/funding/HYPEUSDT/`, jalankan:

```powershell
python data-retrival/prepare_qvb_funding.py --symbol HYPEUSDT
```

File ini menyimpan `timestamp` settlement UTC dan signed `rate`. Dataset bulan Oktober
2026 belum tersedia saat pilot, jadi replay dengan funding penuh dibatasi sampai
1 Oktober 2026, bukan dipadukan dengan OOS utama yang berakhir 6 Oktober.

Cek kompatibilitas dengan pipeline existing:
- `scripts/prepare_btcusdt_data.py` masih berfungsi untuk BTCUSDT
- `data-retrival/convert_to_parquet.py` adalah versi generik untuk semua symbol (dipakai juga internal oleh scraper)

---

## Contoh Output (update: zip auto-hapus)

```
data/
├── BTCUSDT/
│   ├── BTCUSDT-1m-2020-01.csv
│   ├── BTCUSDT-1m-2020-02.csv
│   ├── ...
│   └── BTCUSDT-1m-2026-08.csv   (tidak ada .zip lagi, sudah dihapus otomatis)
├── ETHUSDT/
│   └── ETHUSDT-1m-2026-08.csv
└── processed/
    ├── btcusdt_m1.parquet       (D:\Project\Python\Bot\dyadix-gold-2\data\processed)
    └── ethusdt_m1.parquet
```
Gunakan `--keep-zip` jika ingin tetap simpan `.zip` di samping `.csv`.

---

## Catatan

- **Hanya M1:** script di-hardcode ke `1m`. Parameter `--interval` ada tapi akan di-warn jika bukan `1m`.
- **Futures UM saja:** prefix `data/futures/um/monthly/klines/` — bukan spot, bukan coin-margined, bukan daily.
- **Incremental:** jalankan ulang script kapan saja; file yang sudah ada akan di-skip. Untuk update bulan terbaru, cukup jalankan tanpa `--start/--end`.
- **Checksum:** tiap zip punya `.CHECKSUM` berisi SHA256. Jika mismatch, file tetap di-extract tapi status `checksum_mismatch` dicatat.
- **Dependensi opsional:** tanpa `requests` akan fallback ke `urllib`, tanpa `tqdm` progress bar dimatikan tapi download tetap jalan.

---

## Troubleshooting

- `Tidak ada file 1m untuk SYMBOL` → cek ejaan symbol via `--list --search`
- Download lambat → naikkan `--workers 6` atau cek koneksi
- Ingin bersih-bersih → hapus `data/{SYMBOL}/` lalu re-download dengan `--force`
