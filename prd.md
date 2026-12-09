# PRD: Market Regime Model untuk PAXGUSDT

> Reverse-engineering pendekatan `telonicstrading.com/regime-models.html` — disusun 9 Desember 2026

## 1. Latar Belakang

`telonicstrading.com` mempublikasikan forecast harian untuk NQ futures berupa dua model:

1. **Efficiency Model** — memprediksi apakah sesi trading berikutnya akan bergerak _efficient_ (trending/searah) atau _inefficient_ (choppy/noise).
2. **Volatility Model** — memprediksi magnitude volatilitas sesi berikutnya.

Kedua model memakai _logistic regression_ dengan 15 fitur, diputuskan pada saat close sesi sebelumnya, dan dinilai terhadap threshold yang dihitung dari 252 sesi trailing (_walk-forward_, tanpa _lookahead_).

Fitur 15 mereka tidak dipublikasikan (_proprietary_). PRD ini menyusun ulang (_reconstruct_) pendekatan yang setara dari prinsip-prinsip publik tentang _regime persistence measures_ (Efficiency Ratio Kaufman, monotonicity, R² trend, autokorelasi, entropy, Hurst exponent, dll), untuk diterapkan ke **PAXGUSDT**.

Proyek ini terhubung dengan riset user sebelumnya: regime detector HMM untuk XAUTUSDT, proyek forecasting arah XAUUSD, dan proyek perbandingan CRT per sesi di PAXGUSDT — ketiganya berbagi kebutuhan definisi sesi dan validasi walk-forward yang sama.

## 2. Tujuan (Goals)

- Membangun model yang memprediksi karakter sesi berikutnya di PAXGUSDT: `efficient` / `neutral` / `inefficient`, dan tingkat volatilitas relatif (`rendah` / `sedang` / `tinggi`).
- Validasi ketat ala _walk-forward_, supaya hasil bisa dipercaya dan bukan hasil _curve-fitting_.
- Output bisa dipakai sebagai filter/fitur tambahan untuk strategi lain (EA Gold Trap, CRT session comparison, HMM regime detector), bukan sebagai sinyal entry berdiri sendiri.

## 3. Non-Goals

- **Tidak memprediksi arah** (bullish/bearish) — persis seperti disclaimer resmi Telonics bahwa model mereka tidak memprediksi arah.
- **Tidak menjanjikan replikasi persis 1:1** terhadap model Telonics (fitur asli mereka tidak publik).
- **Tidak dipakai sebagai sinyal entry otomatis** tanpa risk management terpisah.

## 4. Definisi Pasar & Sesi

PAXGUSDT adalah token crypto _gold-pegged_ yang trading 24/7 di exchange (**Binance**), berbeda dari NQ futures yang punya RTH (_Regular Trading Hours_) jelas. Definisi sesi ditetapkan mengikuti **konvensi jam forex/emas spot** (tetap divalidasi profil volume & volatilitas 24 jamnya secara empiris di Fase 1):

| Sesi     | Jam UTC     | Catatan                                                                            |
| :------- | :---------- | :--------------------------------------------------------------------------------- |
| Asia     | 00:00–08:00 | Volume order book biasanya lebih tipis di forex; perlu dicek apakah sama di crypto |
| London   | 07:00–16:00 | Overlap kecil dengan Asia (`07:00–08:00`), wajar                                   |
| New York | 12:00–21:00 | Overlap dengan London (`12:00–16:00`), volume tertinggi di forex                   |

Keputusan model diambil sebelum _open_ sesi target, hanya memakai data yang sudah selesai hingga titik waktu tersebut (untuk sesi yang overlap seperti London `07:00` dan NY `12:00`, _cutoff_ fitur berhenti tepat sebelum jam _open_ sesi target agar bebas _lookahead_).

## 5. Target Variable (Label)

Ditetapkan menggunakan **3 kelas** (mengikuti Telonics):

- **Model A — Efficiency Classification (3 kelas):** `Inefficient` / `Neutral` / `Efficient`, berdasarkan Efficiency Ratio sesi berikutnya dibandingkan dua threshold (persentil ke-33 dan ke-67) yang dihitung dari 252 sesi sebelum titik prediksi (_rolling, walk-forward_).
- **Model B — Volatility Classification (3 kelas):** `Rendah` / `Sedang` / `Tinggi`, berdasarkan _realized volatility_ sesi berikutnya dibandingkan threshold rolling yang sama.

> **Catatan penting** (sesuai disclaimer Telonics sendiri): volatilitas cenderung persisten (hari volatil diikuti hari volatil lagi), jadi akurasi tinggi pada Model B belum tentu berarti modelnya pintar — harus dibandingkan ke baseline naif (lihat §9).

## 6. Feature Set (minimum 15 fitur)

Fitur dikelompokkan ke 4 kategori: Efisiensi/Tren, Disorder/Noise, Volatilitas, dan Konteks.

|  #  | Fitur                                 | Kategori              | Deskripsi / Formula                                                            |
| :-: | :------------------------------------ | :-------------------- | :----------------------------------------------------------------------------- |
|  1  | Efficiency Ratio (ER)                 | Efisiensi             | `\|close_akhir - close_awal\| / Σ\|Δclose\|` sesi berjalan                     |
|  2  | Monotonicity count                    | Efisiensi             | Porsi bar yang closenya searah _net direction_ dominan sesi                    |
|  3  | R² linear trend                       | Efisiensi             | R² dari fit regresi linear harga vs index waktu dalam sesi                     |
|  4  | Autokorelasi lag-1 return             | Efisiensi/Persistence | Korelasi antara return bar ke-t dan ke-(t+1)                                   |
|  5  | Autokorelasi lag-2 return             | Efisiensi/Persistence | Sama seperti di atas, lag 2 bar                                                |
|  6  | Hurst exponent                        | Efisiensi/Persistence | `> 0.5` = trending/persistent, `< 0.5` = mean-reverting                        |
|  7  | Fractal dimension                     | Disorder              | Komplemen Hurst, ukur "kekasaran" lintasan harga                               |
|  8  | Shannon entropy return                | Disorder              | Entropy dari distribusi return (dibinning) sesi berjalan                       |
|  9  | Realized volatility                   | Volatilitas           | Std dev log-return sesi berjalan                                               |
| 10  | ATR ternormalisasi                    | Volatilitas           | ATR sesi dibagi harga rata-rata, agar skalanya sebanding antar level harga     |
| 11  | Session range %                       | Volatilitas           | `(high sesi − low sesi) / open sesi`                                           |
| 12  | Volume sum sesi                       | Konteks               | Total volume sesi berjalan                                                     |
| 13  | Volume z-score                        | Konteks               | Volume sesi dibanding rata-rata & std volume historis sesi sejenis             |
| 14  | Overnight/antar-sesi gap              | Konteks               | `(open sesi − close sesi sebelumnya) / close sesi sebelumnya`                  |
| 15  | Hari dalam minggu (cyclical encode)   | Konteks               | `sin`/`cos` dari hari (Senin–Minggu)                                           |
| 16  | Identitas sesi (one-hot)              | Konteks               | Asia / London / NY — relevan karena model dilatih gabungan 3 sesi              |
| 17  | ER sesi sejenis kemarin (lag feature) | Efisiensi             | ER sesi Asia kemarin, kalau prediksi buat sesi Asia hari ini, dst              |
| 18  | Rolling mean ER N-sesi terakhir       | Efisiensi             | Rata-rata ER 5–10 sesi terakhir — menangkap "rezim sedang trending atau tidak" |

_(18 fitur ditawarkan agar ada buffer — feature selection di §9 akan menentukan subset final.)_

## 7. Arsitektur Model

- **Baseline:** Logistic Regression (multinomial, 3 kelas), fitur distandarisasi (z-score), regularisasi L2 wajib mengingat jumlah fitur relatif banyak vs jumlah sesi per tahun (~1.095 sesi/tahun untuk 3 sesi/hari).
- **Pembanding:** Gradient Boosted Trees (LightGBM/XGBoost) dan Random Forest, untuk mengecek apakah ada interaksi non-linear antar fitur yang terlewat oleh logistic regression.
- **Model volatilitas (Model B):** bisa dimulai sebagai klasifikasi 3 kelas seperti di atas, atau regresi kuantil kalau nanti ingin estimasi interval bukan cuma kelas.

## 8. Pipeline Teknis

1. **Ingestion:** OHLCV M1/M5 `PAXGUSDT` dari **Binance**, minimal ~2 tahun histori supaya rolling 252-sesi dan walk-forward test punya sampel cukup.
2. **Feature engineering:** pakai/extend script `paxg_regime_features.py` yang sudah disusun sebelumnya — tinggal ditambah fungsi Hurst exponent, fractal dimension, ATR, volume z-score, dan lag features.
3. **Labeling:** _walk-forward_, threshold dari 252 sesi sebelumnya saja.
4. **Split:** _time-based_ (bukan random shuffle) — split 3 bagian (Train ≈ 60%, Validation ≈ 20%, Test/OOS ≈ 20%) dengan _walk-forward_ di dalam Train+Validation serta purging & embargo (lihat `§14`).
5. **Training & evaluasi:** lihat §9.
6. **(Opsional) Inference harian:** job yang jalan sebelum _open_ tiap sesi, hitung fitur dari data yang sudah selesai, keluarkan probabilitas + skor (mirip tampilan gauge di web Telonics) buat dashboard pribadi. Forecast yang terlambat (_miss the open_) **dibuang** dan tidak dihitung sebagai prediksi salah.

## 9. Metodologi Validasi

- **Walk-forward only:** tidak boleh fit scaler/model di seluruh dataset sekaligus lalu diuji di masa lalu.
- **Baseline wajib dikalahkan** sebelum model dianggap berguna:
  - _Persistence baseline:_ label sesi besok = label sesi hari ini (relevan terutama untuk Model B volatilitas).
  - _Class-prior baseline:_ selalu tebak kelas mayoritas.
- **Metrik:** accuracy, F1 per kelas (karena kemungkinan ada ketidakseimbangan kelas), kalibrasi probabilitas (_reliability curve_), dan **metrik ranking** (mis. korelasi Spearman antara probabilitas prediksi dan ER realisasi) — bukan cuma accuracy mentah.
- **Robustness check:** Monte Carlo shuffle sesi (acak urutan sesi, lihat apakah performa runtuh — kalau tidak, ada risiko model cuma menangkap autokorelasi trivial bukan pola regime beneran).
- **Cross-check sesi:** apakah model yang dilatih di satu sesi (mis. Asia) general ke sesi lain, atau memang beda karakteristik tiap sesi (ini juga menjawab pertanyaan awal soal CRT per sesi).

## 10. Risiko & Keterbatasan

- Fitur 15 asli Telonics tidak diketahui — daftar di §6 adalah rekonstruksi, bukan jaminan identik.
- Sampel per tahun terbatas (~1.095 sesi untuk 3 sesi/hari) — rawan overfit kalau fitur terlalu banyak tanpa regularisasi/seleksi fitur.
- PAXGUSDT 24/7 berarti konsep "sesi sepi vs rame" ala forex mungkin tidak berlaku sama persis — perlu dicek empiris di awal (lihat Open Questions).
- Akurasi tinggi di Model Volatilitas bisa menipu kalau cuma menangkap persistence volatilitas biasa, bukan sinyal baru.

## 11. Milestone

1. **Fase 1** — Lengkapi feature engine (tambah Hurst, fractal dimension, ATR, volume z-score, lag features) di atas script yang sudah ada.
2. **Fase 2** — Labeling walk-forward + baseline logistic regression, bandingkan ke dua baseline di §9.
3. **Fase 3** — Feature importance / trimming ke subset paling berkontribusi.
4. **Fase 4** — Benchmark ke GBT/Random Forest.
5. **Fase 5 (opsional)** — Dashboard/inference harian.

## 12. Keputusan Desain (Resolved Open Questions)

1. **Definisi sesi:** Memakai **konvensi sesi forex/emas spot** di `§4` (Asia `00:00–08:00`, London `07:00–16:00`, NY `12:00–21:00 UTC`), dengan _cutoff_ fitur sebelum _open_ sesi target agar bebas _lookahead_, dan sudah tervalidasi profil volume/volatilitas 24 jamnya secara empiris di Fase 1.
2. **Sumber data:** **Binance** (`PAXGUSDT`, `XAUUSDT`, `XAUTUSDT`, `BTCUSDT`, `ETHUSDT` OHLCV M1 → resample M5) ditambah **Dukascopy** (`XAUUSD` M1 2021–2026) untuk pengayaan histori klaster emas.
3. **Jumlah kelas:** **3 kelas** (`Inefficient` / `Neutral` / `Efficient` untuk Model A; `Rendah` / `Sedang` / `Tinggi` untuk Model B).
4. **Arsitektur final terkunci untuk Emas (`PAXGUSDT`) — Model Hybrid:**
   - **Model A (Efficiency):** `PAXGUSDT` **Standalone** (`logreg_l2_trimmed`, 9 fitur; OOS Spearman $\rho = +0.1301$, $p = 0.0205$, ECE `0.0221`) — tidak dicampur dengan *tick volume* Dukascopy agar sinyal mikrostruktur Binance tidak terencerkan.
   - **Model B (Volatility):** **Pooled Gold Cluster** (`XAUUSD` 2021–2026 + `PAXGUSDT` + `XAUUSDT` + `XAUTUSDT`, `gbt` dengan normalisasi per-pair `PerPairNormalizer`; OOS Spearman $\rho = +0.7154$, $p = 5.53 \times 10^{-51}$, ECE membaik dari `0.1400` → `0.0886`).
   - Ditetapkan sebagai default produksi di `src/inference.py` (`--mode auto` → `gold_hybrid` untuk `PAXGUSDT`) dan tercatat di `outputs/artifacts/gold_hybrid_manifest.json`.

## 13. Gap Analysis — Kesesuaian vs Halaman Resmi Telonics

Dicek ulang langsung ke `telonicstrading.com/regime-models.html` (bukan cuma dari screenshot video):

| Aspek                   | Telonics asli                                                                                                                                                                          | PRD ini                                                                      | Status                                                                                               |
| :---------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------- |
| **Tujuan**              | Prediksi karakter sesi (efficiency & volatility), eksplisit bukan arah                                                                                                                 | Sama                                                                         | Match                                                                                                |
| **Cakupan sesi**        | Hanya 9:30am–4pm ET (RTH NQ), overnight diabaikan sepenuhnya                                                                                                                           | 3 sesi/hari (Asia/London/NY) karena PAXGUSDT 24/7 tanpa RTH tunggal          | Deviasi disengaja, perlu — bukan kesalahan                                                           |
| **Timing keputusan**    | Diputuskan di close 4pm ET sesi sebelumnya, dipublikasikan sebelum open berikutnya                                                                                                     | Diputuskan di close tiap sesi yang baru selesai                              | Prinsip sama, disesuaikan ke multi-sesi                                                              |
| **Threshold**           | Rolling 252 sesi sebelumnya, dikunci sore sebelumnya, sebelum hasil diketahui                                                                                                          | Sama persis                                                                  | Match                                                                                                |
| **Integritas forecast** | Forecast yang _miss the open_ DIBUANG, tidak dihitung sebagai salah                                                                                                                    | Sudah ditambahkan ke `§8`                                                                 | Match                                                                                                |
| **Model & fitur**       | Logistic regression, 15 fitur — sumber: screenshot video IG, TIDAK disebut di halaman resmi                                                                                            | Logistic regression, 18 fitur kandidat                                                    | Rekonstruksi dari bukti tidak langsung, bukan dari sumber resmi                                      |
| **Filosofi evaluasi**   | Efficiency model = ranking tool, dinilai dari separasi & konsistensi lintas banyak hari, bukan akurasi per hari; volatility model harus dikalahkan dari baseline "sama kayak hari ini" | `§9` sudah sebut baseline persistence + metrik ranking (Spearman)                         | Match                                                                                                |

**Kesimpulan:** Kerangka besar (apa yang diprediksi, kapan diputuskan, cara threshold dikunci, filosofi "baseline harus dikalahkan") sudah align dengan metodologi resmi Telonics. Beda paling signifikan adalah struktur sesi (1 sesi/hari vs 3 sesi/hari — konsekuensi wajar PAXGUSDT 24/7), dan dua hal yang masih perlu ditambahkan: aturan buang-forecast-kalau-miss-open, dan metrik evaluasi berbasis ranking, bukan cuma klasifikasi. Detail fitur 15/18 itu sendiri tidak bisa divalidasi 1:1 karena Telonics tidak mempublikasikan fitur aslinya di web resmi — itu tetap rekonstruksi terbaik dari bukti tidak langsung (screenshot + literatur umum efficiency/regime indicators), bukan replikasi terverifikasi.

## 14. Rencana Pengujian Out-of-Sample (OOS)

Karena ini data _time-series_, OOS testing tidak pakai _random k-fold_ biasa — itu bisa membocorkan informasi masa depan ke training. Rencana konkret:

1. **Split 3 bagian, bukan 2:**
   - **Train (≈ 60% data paling awal):** buat _fit_ model.
   - **Validation (≈ 20% berikutnya):** buat tuning hyperparameter & feature selection, boleh dilihat berkali-kali.
   - **Test / true OOS (≈ 20% terakhir, paling baru):** dikunci, dibuka hanya **SEKALI** di akhir setelah model & fitur final sudah _fix_. Begitu dipakai buat mengubah apapun, dia kehilangan status OOS.
2. **Walk-forward evaluation di dalam Train+Validation:** daripada 1 split statis, pakai _expanding/rolling window_ — train sampai titik $T$, uji di $T+1 \dots T+k$, geser maju, ulangi. Ini menghasilkan banyak "mini-OOS fold" buat estimasi performa yang lebih stabil, dan otomatis mencakup berbagai kondisi market.
3. **Purging & embargo:** karena ada fitur rolling (rolling mean ER, threshold 252-sesi), sampel training yang window-nya overlap dengan awal periode test harus dibuang (_purging_), dan beberapa sampel tepat setelah batas test di-skip sementara dari training berikutnya (_embargo_) — mencegah kebocoran via autokorelasi.
4. **Benchmark dihitung ulang khusus di OOS:** _persistence baseline_ & _class-prior baseline_ dihitung ulang di periode OOS test, bukan cuma dilaporkan dari _in-sample_. Model baru dianggap berguna kalau mengalahkan baseline di periode yang belum pernah dilihat.
5. **OOS harus mencakup rezim market yang beda-beda:** breakdown hasil OOS per sub-periode (mis. per kuartal) — cek apakah performa konsisten atau cuma bagus di satu fase market tertentu. Performa yang cuma bagus di satu rezim adalah tanda overfit, bukan _edge_ generik.
6. **Uji signifikansi statistik:** _binomial test_ / _bootstrap confidence interval_ untuk accuracy & F1 di OOS, supaya jelas apakah selisih vs baseline itu signifikan atau cuma noise sampel kecil.
7. **Shuffle test di OOS:** acak label OOS, ukur ulang akurasi — kalau masih "bagus" padahal label diacak, itu tanda ada kebocoran data (_leakage_) di pipeline, bukan model yang pintar.
8. **Forward test (live) sebagai validasi final:** setelah lolos OOS historis, jalankan model secara real-time beberapa minggu/bulan sebelum dipakai serius — proteksi terakhir terhadap bug pipeline yang tidak terdeteksi oleh OOS historis manapun.

> **Disiplin paling penting:** begitu test set OOS dibuka untuk mengecek performa, jangan kembali mengubah fitur/model lalu menguji ulang di set yang sama — itu diam-diam menjadikannya validation set kedua, bukan OOS yang sebenarnya.

## 15. Uji Generalisasi Lintas Pair (Cross-Pair Testing)

**Tujuan:** menguji apakah regime model yang dibangun untuk `PAXGUSDT` adalah _edge_ struktural (berlaku umum) atau cuma overfit ke kuirk spesifik `PAXGUSDT`. Ini sekaligus validasi empiris dari hipotesis "beda pair beda karakteristik" yang sudah dipegang sebelumnya — bukan ditebak lagi, tapi diukur.

**Kandidat pair pembanding:**

- **`BTCUSDT`** — paling likuid, histori data jauh lebih panjang, karakter "risk asset" murni tanpa korelasi ke emas. Kontras yang bagus terhadap `PAXGUSDT`.
- **`ETHUSDT` (opsional)** — pembanding crypto lain dengan profil likuiditas/volatilitas beda dari BTC.
- **`XAUUSD`/`XAUTUSDT`** — buat membandingkan balik ke instrumen emas "aslinya" (forex/futures) vs versi tokenized `PAXGUSDT`.

**Protokol 2 tahap:**

1. **Zero-shot transfer:** pakai model yang sudah dikunci dari proses OOS `PAXGUSDT` (fitur & bobot beku, tidak dilatih ulang), jalankan langsung ke data `BTCUSDT`. Kalau masih mengalahkan baseline di `BTCUSDT` tanpa diubah sama sekali, itu indikasi kuat _regime persistence_ ini fenomena pasar yang luas, bukan kuirk `PAXGUSDT`. Kalau tidak — wajar, lanjut ke tahap 2 (ini bukan tanda gagal, cuma tanda butuh penyesuaian).
2. **Retrain per pair:** ulangi pipeline penuh (_feature engineering → labeling walk-forward → training → OOS testing_ di `§14`) dari nol khusus untuk `BTCUSDT`, sebagai proyek paralel yang pakai kerangka sama.

**Analisis perbandingan fitur** (menjawab soal "kurang/tambah fitur"):

- Bandingkan _feature importance_ antar pair (koefisien logistic regression, atau SHAP kalau pakai model pohon). Fitur yang signifikan di satu pair tapi tidak menyumbang di pair lain adalah bukti struktural tentang karakter pair tersebut.
- Fitur yang konsisten di-nol-kan oleh regularisasi L1 di satu pair sebaiknya di-_drop_ untuk pair itu — jangan dipaksa dipertahankan hanya karena berguna di pair lain.
- Fitur tambahan yang relevan khusus kalau masuk ke kontrak futures/perpetual BTC (bukan spot): _funding rate_ dan perubahan _open interest_ — fitur yang tidak ada analognya langsung di `PAXGUSDT` spot, tapi bisa menangkap tekanan positioning yang relevan untuk regime volatilitas.

**Keuntungan praktis:** `BTCUSDT` biasanya punya histori data jauh lebih panjang & volume lebih tinggi daripada `PAXGUSDT`, jadi bisa dipakai duluan untuk memvalidasi metodologi (proses OOS `§14`) dengan sampel lebih besar sebelum hasil dan pelajarannya ditransfer balik ke `PAXGUSDT` yang datanya lebih terbatas.
f
