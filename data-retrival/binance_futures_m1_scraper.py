"""
Binance Vision — Futures UM Monthly Klines Scraper (M1 Only)
==============================================================
Source: https://data.binance.vision/?prefix=data/futures/um/monthly/klines/

Fitur:
- Hanya interval M1 (1m) sesuai request
- Support multi-symbol (spesifik pair) via --symbols BTCUSDT,ETHUSDT,...
- List semua pair yang tersedia via --list
- Filter rentang bulan via --start YYYY-MM --end YYYY-MM
- Download paralel + retry + verifikasi SHA256 (file .CHECKSUM)
- Auto-extract .zip ke folder data/{SYMBOL}/ -> *.csv, lalu OTOMATIS HAPUS .zip
- Otomatis convert gabungan CSV -> Parquet di data/processed/{symbol}_m1.parquet
- Skip file yang sudah ada (checksum + size) kecuali --force
 - Output default ke: <project_root>/data  (D:/Project/Python/Bot/dyadix-gold-2/data)
 - Parquet output: D:/Project/Python/Bot/dyadix-gold-2/data/processed

Contoh penggunaan:
    # 1. Lihat semua pair yang tersedia (futures UM)
    python binance_futures_m1_scraper.py --list

    # 2. Download BTCUSDT M1 dari 2020-01 sampai 2026-08 (auto parquet)
    python binance_futures_m1_scraper.py --symbols BTCUSDT --start 2020-01 --end 2026-08

    # 3. Download beberapa pair sekaligus
    python binance_futures_m1_scraper.py --symbols BTCUSDT,ETHUSDT,SOLUSDT --workers 6

    # 4. Download semua bulan yang tersedia untuk satu pair
    python binance_futures_m1_scraper.py --symbols BTCUSDT

    # 5. Dry-run (lihat file apa yang akan didownload tanpa download)
    python binance_futures_m1_scraper.py --symbols BTCUSDT --dry-run

    # 6. Force re-download (hapus & download ulang lalu parquet ulang)
    python binance_futures_m1_scraper.py --symbols BTCUSDT --force

    # 7. Keep zip jika mau (default sekarang hapus zip setelah extract)
    python binance_futures_m1_scraper.py --symbols BTCUSDT --keep-zip

    # 8. Skip parquet jika hanya mau CSV
    python binance_futures_m1_scraper.py --symbols BTCUSDT --no-parquet

Struktur data di server:
    data/futures/um/monthly/klines/{SYMBOL}/1m/{SYMBOL}-1m-YYYY-MM.zip
    + file .CHECKSUM berisi SHA256

Format CSV Binance (12 kolom, tanpa header):
    0 open_time, 1 open, 2 high, 3 low, 4 close, 5 volume,
    6 close_time, 7 quote_volume, 8 trades, 9 taker_buy_base, 10 taker_buy_quote, 11 ignore
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Dict, Optional

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False
    import urllib.request

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------
S3_BUCKET_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
VISION_BASE = "https://data.binance.vision"
S3_PREFIX_ROOT = "data/futures/um/monthly/klines/"
INTERVAL = "1m"  # HARDCODED M1 only sesuai request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_PROCESSED_DIR = DEFAULT_DATA_DIR / "processed"

# S3 XML namespace
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

HEADERS = {"User-Agent": "Mozilla/5.0 (Binance-M1-Scraper/1.0)"}

# ---------------------------------------------------------------------------
# Helper: HTTP GET
# ---------------------------------------------------------------------------
def http_get(url: str, timeout: int = 30) -> bytes:
    if HAS_REQUESTS:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        return resp.content
    else:
        import urllib.request
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()


def http_download_stream(url: str, dest: Path, expected_size: Optional[int] = None, retries: int = 3) -> bool:
    """Download dengan streaming + retry. Return True jika sukses."""
    for attempt in range(1, retries + 1):
        try:
            if HAS_REQUESTS:
                with requests.get(url, headers=HEADERS, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    total = int(r.headers.get("content-length", 0))
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    # pakai tqdm jika ada
                    if HAS_TQDM and total:
                        pbar = tqdm(total=total, unit="B", unit_scale=True, desc=dest.name, leave=False)
                    else:
                        pbar = None
                    with open(dest, "wb") as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                                if pbar:
                                    pbar.update(len(chunk))
                    if pbar:
                        pbar.close()
            else:
                import urllib.request
                dest.parent.mkdir(parents=True, exist_ok=True)
                req = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as out:
                    while True:
                        chunk = r.read(8192)
                        if not chunk:
                            break
                        out.write(chunk)
            return True
        except Exception as e:
            print(f"  [retry {attempt}/{retries}] gagal download {url}: {e}")
            if dest.exists():
                try:
                    dest.unlink()
                except:
                    pass
            if attempt == retries:
                return False
            time.sleep(2 * attempt)
    return False


# ---------------------------------------------------------------------------
# S3 Listing (XML)
# ---------------------------------------------------------------------------
def s3_list(prefix: str, delimiter: str = "/") -> Dict:
    """
    List S3 dengan prefix + delimiter.
    Menangani pagination via NextMarker.
    Return: {"CommonPrefixes": [...], "Contents": [...], "IsTruncated": bool}
    """
    common_prefixes: List[str] = []
    contents: List[Dict] = []
    marker = ""

    while True:
        url = f"{S3_BUCKET_URL}?delimiter={delimiter}&prefix={prefix}"
        if marker:
            url += f"&marker={marker}"
        xml_bytes = http_get(url)
        root = ET.fromstring(xml_bytes)

        # IsTruncated
        is_truncated_node = root.find("s3:IsTruncated", S3_NS)
        is_truncated = is_truncated_node.text == "true" if is_truncated_node is not None else False

        # CommonPrefixes -> daftar symbol / interval
        for cp in root.findall("s3:CommonPrefixes", S3_NS):
            p = cp.find("s3:Prefix", S3_NS)
            if p is not None and p.text:
                common_prefixes.append(p.text)

        # Contents -> daftar file (zip, checksum)
        for c in root.findall("s3:Contents", S3_NS):
            key_node = c.find("s3:Key", S3_NS)
            size_node = c.find("s3:Size", S3_NS)
            lm_node = c.find("s3:LastModified", S3_NS)
            if key_node is not None:
                contents.append({
                    "Key": key_node.text,
                    "Size": int(size_node.text) if size_node is not None else 0,
                    "LastModified": lm_node.text if lm_node is not None else "",
                })

        if not is_truncated:
            break
        # NextMarker
        next_marker_node = root.find("s3:NextMarker", S3_NS)
        if next_marker_node is not None and next_marker_node.text:
            marker = next_marker_node.text
        else:
            # fallback: last key
            if contents:
                marker = contents[-1]["Key"]
            elif common_prefixes:
                marker = common_prefixes[-1]
            else:
                break

    return {"CommonPrefixes": common_prefixes, "Contents": contents}


def list_available_symbols() -> List[str]:
    """Ambil semua symbol FUTURES UM yang ada di S3."""
    print(f"[INFO] Fetch daftar symbol dari {S3_PREFIX_ROOT} ...")
    result = s3_list(S3_PREFIX_ROOT, delimiter="/")
    symbols = []
    for p in result["CommonPrefixes"]:
        # p = data/futures/um/monthly/klines/BTCUSDT/
        sym = p.replace(S3_PREFIX_ROOT, "").strip("/")
        if sym:
            symbols.append(sym)
    symbols.sort()
    return symbols


def list_1m_files(symbol: str) -> List[Dict]:
    """List semua file 1m monthly untuk symbol tertentu."""
    prefix = f"{S3_PREFIX_ROOT}{symbol}/{INTERVAL}/"
    result = s3_list(prefix, delimiter="/")
    # filter hanya .zip (bukan .CHECKSUM) dan pola YYYY-MM
    files = [c for c in result["Contents"] if c["Key"].endswith(".zip")]
    files.sort(key=lambda x: x["Key"])
    return files


def parse_ym_from_key(key: str) -> Optional[str]:
    """Extract YYYY-MM dari Key: BTCUSDT-1m-2020-01.zip -> 2020-01"""
    m = re.search(r"(\d{4}-\d{2})\.zip$", key)
    return m.group(1) if m else None


def filter_by_date(files: List[Dict], start: Optional[str], end: Optional[str]) -> List[Dict]:
    if not start and not end:
        return files
    filtered = []
    for f in files:
        ym = parse_ym_from_key(f["Key"])
        if not ym:
            continue
        if start and ym < start:
            continue
        if end and ym > end:
            continue
        filtered.append(f)
    return filtered


# ---------------------------------------------------------------------------
# Checksum & Extract
# ---------------------------------------------------------------------------
def fetch_expected_sha256(zip_key: str) -> Optional[str]:
    """Ambil SHA256 dari file .CHECKSUM di server."""
    checksum_key = zip_key + ".CHECKSUM"
    url = f"{VISION_BASE}/{checksum_key}"
    try:
        data = http_get(url, timeout=15).decode("utf-8", errors="ignore").strip()
        # format: "<sha256>  <filename>"
        sha = data.split()[0].strip() if data else None
        if sha and len(sha) == 64:
            return sha.lower()
    except Exception:
        pass
    return None


def calc_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: Path, expected_sha: Optional[str]) -> bool:
    if expected_sha is None:
        return True  # tidak ada checksum, anggap ok
    actual = calc_sha256(path)
    return actual.lower() == expected_sha.lower()


def extract_zip(zip_path: Path, dest_dir: Path, delete_zip: bool = True) -> Optional[Path]:
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.namelist()
            zf.extractall(dest_dir)
            # kembalikan path csv hasil extract
            extracted_path: Optional[Path] = None
            for m in members:
                extracted = dest_dir / m
                if extracted.exists():
                    extracted_path = extracted
                    break
        # auto delete zip setelah sukses extract (default True, sesuai request update)
        if extracted_path and delete_zip:
            try:
                zip_path.unlink()
                print(f"  [CLEAN] hapus zip {zip_path.name}")
            except Exception as e:
                print(f"  [WARN] gagal hapus zip {zip_path.name}: {e}")
        return extracted_path
    except Exception as e:
        print(f"  [ERROR] gagal extract {zip_path.name}: {e}")
        return None


def convert_symbol_to_parquet(symbol: str, data_dir: Path, processed_dir: Optional[Path] = None) -> Optional[Path]:
    """
    Gabungkan semua CSV bulanan di data/{SYMBOL}/ menjadi satu parquet di
    data/processed/{symbol}_m1.parquet. Dipanggil otomatis setelah download selesai.
    """
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from dyadix.binance_m1 import convert_binance_m1_csvs

    symbol = symbol.upper()
    src_dir = data_dir / symbol
    out_dir = processed_dir or (data_dir / "processed")
    out_parquet = out_dir / f"{symbol.lower()}_m1.parquet"

    csv_files = sorted(src_dir.glob(f"{symbol}-1m-*.csv"))
    if not csv_files:
        csv_files = sorted(src_dir.glob("*.csv"))
    if not csv_files:
        print(f"[WARN] tidak ada CSV untuk {symbol} di {src_dir} -> skip parquet")
        return None

    print(f"\n[PARQUET] Convert {symbol}: {len(csv_files)} CSV -> {out_parquet}")
    print(f"  Range file: {csv_files[0].name} -> {csv_files[-1].name}")

    t0 = time.time()
    try:
        convert_binance_m1_csvs(csv_files, out_parquet)
    except Exception as e:
        print(f"[ERROR] gagal konversi parquet {out_parquet}: {e}")
        return None

    dt = time.time() - t0
    size_mb = out_parquet.stat().st_size / (1024 * 1024) if out_parquet.exists() else 0
    print(f"[OK] {symbol} parquet in {dt:.1f}s, {size_mb:.1f} MB")
    print(f"     -> {out_parquet}")
    return out_parquet


# ---------------------------------------------------------------------------
# Core download logic per file
# ---------------------------------------------------------------------------
def download_one(entry: Dict, data_dir: Path, force: bool = False, do_extract: bool = True, symbol_hint: Optional[str] = None, keep_zip: bool = False) -> Dict:
    key = entry["Key"]  # data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2020-01.zip
    filename = Path(key).name
    # symbol dari path: data/futures/um/monthly/klines/{SYMBOL}/1m/...
    parts = key.split("/")
    if symbol_hint:
        symbol = symbol_hint
    elif len(parts) >= 6:
        symbol = parts[5]  # index 5 = BTCUSDT
    else:
        symbol = parts[4] if len(parts) >= 5 else "UNKNOWN"

    symbol_dir = data_dir / symbol
    symbol_dir.mkdir(parents=True, exist_ok=True)

    zip_dest = symbol_dir / filename
    csv_name = filename.replace(".zip", ".csv")
    csv_dest = symbol_dir / csv_name

    delete_zip_after = not keep_zip  # default sekarang HAPUS zip setelah extract

    # skip jika csv sudah ada dan tidak force -> cek juga zip size?
    if not force and csv_dest.exists() and csv_dest.stat().st_size > 0:
        # jika zip masih nyangkut (dari run lama yang keep-zip), hapus sekarang jika delete mode
        if zip_dest.exists() and delete_zip_after:
            try:
                zip_dest.unlink()
                print(f"  [CLEAN] hapus sisa zip {filename} (csv sudah ada)")
            except:
                pass
        return {"status": "skipped", "symbol": symbol, "file": filename, "reason": "csv exists"}

    if not force and zip_dest.exists():
        # cek size sesuai S3
        expected_size = entry["Size"]
        if expected_size and zip_dest.stat().st_size == expected_size:
            # verifikasi checksum jika ada
            sha = fetch_expected_sha256(key)
            if sha and verify_file(zip_dest, sha):
                if do_extract and not csv_dest.exists():
                    extract_zip(zip_dest, symbol_dir, delete_zip=delete_zip_after)
                elif zip_dest.exists() and delete_zip_after and csv_dest.exists():
                    # zip sudah terverifikasi tapi csv sudah ada -> hapus zip
                    try:
                        zip_dest.unlink()
                        print(f"  [CLEAN] hapus zip {filename} (sudah terverifikasi & csv ada)")
                    except:
                        pass
                return {"status": "skipped", "symbol": symbol, "file": filename, "reason": "zip exists + verified"}
            elif not sha:
                if do_extract and not csv_dest.exists():
                    extract_zip(zip_dest, symbol_dir, delete_zip=delete_zip_after)
                return {"status": "skipped", "symbol": symbol, "file": filename, "reason": "zip exists (no checksum to verify)"}

    # download
    url = f"{VISION_BASE}/{key}"
    print(f"  [DL] {symbol} {filename} ({entry['Size']/1024:.1f} KB) -> {zip_dest}")

    ok = http_download_stream(url, zip_dest)
    if not ok:
        return {"status": "failed", "symbol": symbol, "file": filename, "reason": "download failed"}

    # verifikasi checksum
    expected_sha = fetch_expected_sha256(key)
    if expected_sha:
        if not verify_file(zip_dest, expected_sha):
            print(f"  [WARN] checksum mismatch {filename}: expected {expected_sha[:8]}... got {calc_sha256(zip_dest)[:8]}...")
            # tetap lanjut extract, tapi tandai failed_checksum
            if do_extract:
                extract_zip(zip_dest, symbol_dir, delete_zip=delete_zip_after)
            return {"status": "checksum_mismatch", "symbol": symbol, "file": filename, "reason": "sha mismatch"}
        else:
            print(f"  [OK] checksum verified {filename}")

    # extract -> auto delete zip jika delete_zip_after True
    if do_extract:
        out = extract_zip(zip_dest, symbol_dir, delete_zip=delete_zip_after)
        if out:
            print(f"  [OK] extracted -> {out.name} ({out.stat().st_size/1024:.1f} KB)")
        else:
            print(f"  [WARN] extract tidak menghasilkan file untuk {filename}")

    return {"status": "downloaded", "symbol": symbol, "file": filename}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Binance Futures UM Monthly Klines Scraper — M1 ONLY",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--symbols", "-s", type=str, default=None,
                   help="Comma-separated pair, mis: BTCUSDT,ETHUSDT,SOLUSDT\n(jika kosong dan tidak --list, akan error)")
    p.add_argument("--list", action="store_true",
                   help="Tampilkan semua pair yang tersedia di futures UM lalu exit")
    p.add_argument("--search", type=str, default=None,
                   help="Filter saat --list, mis: --list --search BTC")
    p.add_argument("--interval", type=str, default="1m",
                   help="Interval (default: 1m). Saat ini hanya 1m yang didukung.")
    p.add_argument("--start", type=str, default=None,
                   help="Filter mulai bulan YYYY-MM, mis: 2020-01")
    p.add_argument("--end", type=str, default=None,
                   help="Filter sampai bulan YYYY-MM, mis: 2026-08")
    p.add_argument("--workers", type=int, default=4,
                   help="Jumlah thread paralel download (default: 4)")
    p.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR),
                   help=f"Folder output (default: {DEFAULT_DATA_DIR})")
    p.add_argument("--force", action="store_true",
                   help="Force re-download meski file sudah ada")
    p.add_argument("--no-extract", action="store_true",
                   help="Hanya download .zip, jangan extract ke .csv")
    p.add_argument("--dry-run", action="store_true",
                   help="Hanya tampilkan daftar file yang akan didownload tanpa download")
    p.add_argument("--keep-zip", action="store_true",
                   help="Simpan file .zip setelah extract (default: HAPUS zip otomatis setelah extract)")
    p.add_argument("--no-parquet", action="store_true",
                   help="Jangan auto-convert ke parquet (default: auto convert ke data/processed/{symbol}_m1.parquet)")
    p.add_argument("--processed-dir", type=str, default=None,
                   help=f"Folder parquet output (default: {DEFAULT_PROCESSED_DIR})")
    return p.parse_args()


def main():
    # fix Windows console encoding untuk simbol unicode (CN)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = parse_args()

    if args.interval != "1m":
        print(f"[WARN] Interval diminta '{args.interval}' tapi script ini M1 only -> pakai 1m.")

    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output dir: {data_dir}")
    print(f"[INFO] Interval: 1m (M1 only) | Workers: {args.workers}")

    # --list
    if args.list:
        symbols = list_available_symbols()
        if args.search:
            q = args.search.upper()
            symbols = [s for s in symbols if q in s]
            print(f"[INFO] Filter search='{args.search}' -> {len(symbols)} symbol")
        print(f"\n=== {len(symbols)} Symbols tersedia (Futures UM) ===")
        # simpan ke file dulu sebelum print (agar tidak gagal karena encoding console)
        out_txt = Path(__file__).parent / "available_symbols.txt"
        try:
            out_txt.write_text("\n".join(symbols), encoding="utf-8")
            print(f"[INFO] Daftar disimpan ke {out_txt}")
        except Exception as e:
            print(f"[WARN] gagal simpan daftar: {e}")
        for s in symbols:
            try:
                print(s)
            except UnicodeEncodeError:
                # fallback untuk console Windows cp1252
                print(s.encode("ascii", "replace").decode())
        return

    if not args.symbols:
        print("[ERROR] --symbols wajib diisi kecuali pakai --list")
        print("Contoh: python binance_futures_m1_scraper.py --symbols BTCUSDT")
        print("        python binance_futures_m1_scraper.py --symbols BTCUSDT,ETHUSDT --start 2020-01 --end 2026-08")
        sys.exit(1)

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    print(f"[INFO] Target symbols ({len(symbols)}): {', '.join(symbols)}")

    # validasi format start/end
    ym_re = re.compile(r"^\d{4}-\d{2}$")
    if args.start and not ym_re.match(args.start):
        print(f"[ERROR] --start format harus YYYY-MM, got: {args.start}")
        sys.exit(1)
    if args.end and not ym_re.match(args.end):
        print(f"[ERROR] --end format harus YYYY-MM, got: {args.end}")
        sys.exit(1)

    # optional: validasi symbol exists
    # (skip validasi berat jika banyak symbol; cukup warning saat listing 0 file)
    total_files_all = 0
    summary = {"downloaded": 0, "skipped": 0, "failed": 0, "checksum_mismatch": 0}

    for symbol in symbols:
        print(f"\n{'='*60}")
        print(f"[SYMBOL] {symbol} — listing 1m monthly files...")
        try:
            files = list_1m_files(symbol)
        except Exception as e:
            print(f"[ERROR] gagal listing {symbol}: {e}")
            continue

        if not files:
            print(f"[WARN] Tidak ada file 1m untuk {symbol}. Pastikan symbol benar (cek --list).")
            continue

        files = filter_by_date(files, args.start, args.end)
        print(f"[INFO] {symbol}: {len(files)} file 1m ditemukan", end="")
        if args.start or args.end:
            print(f" (filter {args.start or 'awal'} -> {args.end or 'akhir'})")
        else:
            print(" (semua bulan)")

        if not files:
            print(f"[WARN] Setelah filter tanggal, 0 file untuk {symbol}")
            continue

        # preview 3 pertama & terakhir
        if len(files) <= 6:
            for f in files:
                ym = parse_ym_from_key(f["Key"])
                print(f"  - {Path(f['Key']).name}  {f['Size']/1024:.1f} KB  ({ym})")
        else:
            for f in files[:3]:
                ym = parse_ym_from_key(f["Key"])
                print(f"  - {Path(f['Key']).name}  {f['Size']/1024:.1f} KB  ({ym})")
            print(f"  ... ({len(files)-6} file lain)")
            for f in files[-3:]:
                ym = parse_ym_from_key(f["Key"])
                print(f"  - {Path(f['Key']).name}  {f['Size']/1024:.1f} KB  ({ym})")

        if args.dry_run:
            print(f"[DRY-RUN] skip download untuk {symbol}")
            total_files_all += len(files)
            continue

        # download paralel per symbol
        print(f"[DL] Mulai download {len(files)} file untuk {symbol} dengan {args.workers} workers...")
        print(f"     [INFO] Auto-delete zip: {'TIDAK (keep-zip)' if args.keep_zip else 'YA (hapus setelah extract)'} | Auto-parquet: {'TIDAK' if args.no_parquet else 'YA -> data/processed/'}")
        t0 = time.time()
        results = []

        do_extract = not args.no_extract
        keep_zip = args.keep_zip  # default False = auto hapus zip setelah extract

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            fut_to_key = {ex.submit(download_one, entry, data_dir, args.force, do_extract, symbol, keep_zip): entry for entry in files}
            for fut in as_completed(fut_to_key):
                try:
                    res = fut.result()
                    results.append(res)
                    # update summary
                    st = res.get("status")
                    if st in summary:
                        summary[st] += 1
                    elif st == "skipped":
                        summary["skipped"] += 1
                except Exception as e:
                    print(f"  [ERROR] exception download: {e}")
                    summary["failed"] += 1

        elapsed = time.time() - t0
        total_files_all += len(files)

        # ringkasan per symbol
        sym_dir = data_dir / symbol
        csv_count = len(list(sym_dir.glob("*.csv"))) if sym_dir.exists() else 0
        zip_count = len(list(sym_dir.glob("*.zip"))) if sym_dir.exists() else 0
        total_csv_size = sum(p.stat().st_size for p in sym_dir.glob("*.csv")) / (1024*1024) if sym_dir.exists() else 0

        print(f"[DONE] {symbol}: {len(results)} file diproses dalam {elapsed:.1f}s")
        print(f"       CSV: {csv_count} file | ZIP: {zip_count} file (auto-delete: {not keep_zip}) | Total CSV: {total_csv_size:.1f} MB")
        print(f"       Folder: {sym_dir}")

        # cleanup sisa zip jika auto-delete mode (untuk zip lama yang mungkin masih ada)
        if not keep_zip and zip_count > 0:
            print(f"  [CLEAN] menghapus {zip_count} sisa zip lama di {sym_dir}...")
            for zp in sym_dir.glob("*.zip"):
                try:
                    zp.unlink()
                except Exception as e:
                    print(f"    [WARN] gagal hapus {zp.name}: {e}")
            zip_count = 0

        # auto convert ke parquet di D:\Project\Python\Bot\dyadix-gold-2\data\processed
        if not args.dry_run and not args.no_parquet and not args.no_extract:
            processed_dir = Path(args.processed_dir).resolve() if args.processed_dir else (data_dir / "processed")
            parquet_path = convert_symbol_to_parquet(symbol, data_dir, processed_dir)
            if parquet_path:
                print(f"  [PARQUET] {symbol} -> {parquet_path} ({parquet_path.stat().st_size/(1024*1024):.1f} MB)")
            else:
                print(f"  [WARN] convert parquet gagal untuk {symbol}")
        elif args.no_parquet:
            print(f"  [INFO] skip parquet (--no-parquet)")
        elif args.no_extract:
            print(f"  [INFO] skip parquet karena --no-extract")

    print(f"\n{'='*60}")
    print(f"[SUMMARY] Total file terdaftar: {total_files_all}")
    print(f"  Downloaded        : {summary['downloaded']}")
    print(f"  Skipped (exists)  : {summary['skipped']}")
    print(f"  Failed            : {summary['failed']}")
    print(f"  Checksum mismatch : {summary['checksum_mismatch']}")
    print(f"  Output root       : {data_dir}")
    if not args.no_parquet:
        processed_dir = Path(args.processed_dir).resolve() if args.processed_dir else (data_dir / "processed")
        print(f"  Parquet dir       : {processed_dir}")
    for sym in symbols:
        print(f"    - {sym}: {data_dir / sym}")
        if not args.no_parquet and not args.dry_run:
            pq = (Path(args.processed_dir).resolve() if args.processed_dir else (data_dir / "processed")) / f"{sym.lower()}_m1.parquet"
            if pq.exists():
                print(f"      parquet: {pq} ({pq.stat().st_size/(1024*1024):.1f} MB)")
    print(f"{'='*60}")
    if args.no_parquet:
        print("[SELESAI] Parquet skip (--no-parquet). CSV tersimpan di data/{SYMBOL}/")
    else:
        print("[SELESAI] CSV di data/{SYMBOL}/ (zip auto-hapus) + Parquet di data/processed/{symbol}_m1.parquet")


if __name__ == "__main__":
    main()
