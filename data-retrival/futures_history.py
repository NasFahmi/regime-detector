"""Download checksum-verified Binance USD-M funding, mark klines and OI metrics."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import uuid
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, timedelta, datetime, timezone
from pathlib import Path

import requests

BASE = "https://data.binance.vision/data/futures/um"
ROOT = Path(__file__).resolve().parent.parent
SYMBOLS = "BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT,TRXUSDT,HYPEUSDT,ZECUSDT"
REQUIRED = {
    "fundingRate": {"calc_time", "funding_interval_hours", "last_funding_rate"},
    "markPriceKlines": {"open_time", "open", "high", "low", "close", "close_time"},
    "metrics": {"create_time", "symbol", "sum_open_interest", "sum_open_interest_value"},
}


@dataclass(frozen=True)
class Job:
    kind: str
    symbol: str
    period: str
    url: str
    destination: Path


def jobs(symbols, start, end, output):
    """Daily metrics and monthly funding/mark archives; dates inclusive."""
    day = start
    days = []
    while day <= end:
        days.append(day)
        day += timedelta(days=1)
    months = sorted({d.strftime("%Y-%m") for d in days})
    for symbol in symbols:
        for kind in ("fundingRate", "markPriceKlines"):
            for month in months:
                prefix = f"{BASE}/monthly/{kind}/{symbol}"
                if kind == "markPriceKlines":
                    prefix += "/5m"
                    filename = f"{symbol}-5m-{month}"
                else:
                    filename = f"{symbol}-fundingRate-{month}"
                yield Job(kind, symbol, month, f"{prefix}/{filename}.zip",
                          output / kind / symbol / f"{filename}.zip")
        for d in days:
            daystr = d.isoformat()
            filename = f"{symbol}-metrics-{daystr}"
            yield Job("metrics", symbol, daystr,
                      f"{BASE}/daily/metrics/{symbol}/{filename}.zip",
                      output / "metrics" / symbol / f"{filename}.zip")


def validate_archive(payload, expected_csv, kind):
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        if names != [expected_csv]:
            raise ValueError(f"Unexpected archive members: {names!r}")
        info = z.getinfo(names[0])
        if info.file_size > 50_000_000:
            raise ValueError("CSV exceeds 50 MB safety limit")
        content = z.read(names[0])
    text = content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if not REQUIRED[kind].issubset(reader.fieldnames or []):
        raise ValueError(f"Unexpected {kind} CSV schema: {reader.fieldnames}")
    count = sum(1 for _ in reader)
    if not count:
        raise ValueError("CSV has no rows")
    return count


def fetch(job, get=requests.get):
    """Preserve existing files, fail closed if checksum or schema is invalid."""
    result = {"kind": job.kind, "symbol": job.symbol, "period": job.period,
              "url": job.url, "path": str(job.destination)}
    try:
        if job.destination.exists():
            checksum = get(job.url + ".CHECKSUM", timeout=30)
            checksum.raise_for_status()
            parts = checksum.text.split()
            if not parts or not re.fullmatch(r"[a-fA-F0-9]{64}", parts[0]):
                raise ValueError("Invalid checksum response")
            payload = job.destination.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != parts[0].lower():
                raise ValueError("Existing archive checksum mismatch; file preserved")
            rows = validate_archive(payload, job.destination.stem + ".csv", job.kind)
            return {**result, "status": "existing_verified", "sha256": digest,
                    "rows": rows, "bytes": len(payload)}
        response = get(job.url, timeout=30)
        if response.status_code == 404:
            return {**result, "status": "missing_404"}
        response.raise_for_status()
        checksum = get(job.url + ".CHECKSUM", timeout=30)
        checksum.raise_for_status()
        parts = checksum.text.split()
        if not parts or not re.fullmatch(r"[a-fA-F0-9]{64}", parts[0]):
            raise ValueError("Invalid checksum response")
        digest = hashlib.sha256(response.content).hexdigest()
        if digest != parts[0].lower():
            raise ValueError("Checksum mismatch")
        rows = validate_archive(response.content, job.destination.stem + ".csv", job.kind)
        job.destination.parent.mkdir(parents=True, exist_ok=True)
        # Publish atomically without replacing user data or another downloader.
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(dir=job.destination.parent, delete=False) as out:
                temp_name = out.name
                out.write(response.content)
                out.flush()
                os.fsync(out.fileno())
            os.link(temp_name, job.destination)
        except FileExistsError:
            return {**result, "status": "existing_unverified"}
        finally:
            if temp_name is not None:
                os.unlink(temp_name)
        return {**result, "status": "downloaded_verified", "sha256": digest,
                "rows": rows, "bytes": len(response.content)}
    except (requests.RequestException, ValueError, OSError, UnicodeError, zipfile.BadZipFile) as exc:
        return {**result, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbols", default=SYMBOLS)
    p.add_argument("--start", required=True, type=date.fromisoformat)
    p.add_argument("--end", required=True, type=date.fromisoformat, help="Inclusive date")
    p.add_argument("--output", type=Path, default=ROOT / "data" / "futures-history")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    symbols = [s.strip().upper() for s in a.symbols.split(",")]
    if a.end < a.start or not 1 <= a.workers <= 8 or not symbols or len(set(symbols)) != len(symbols):
        p.error("Invalid range, workers (1-8), or symbols")
    if not all(re.fullmatch(r"[A-Z0-9]{2,30}", s) for s in symbols):
        p.error("Invalid symbol")
    planned = list(jobs(symbols, a.start, a.end, a.output))
    if a.dry_run:
        print(json.dumps({"jobs": len(planned), "by_kind": dict(Counter(j.kind for j in planned)),
                          "first_url": planned[0].url}, indent=2))
        return 0
    records = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(fetch, j) for j in planned]
        for future in as_completed(futures):
            records.append(future.result())
            if len(records) % 100 == 0:
                print(f"Processed {len(records)}/{len(planned)} archives", flush=True)
    records.sort(key=lambda x: (x["symbol"], x["kind"], x["period"]))
    counts = dict(Counter(r["status"] for r in records))
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = a.output / f"manifest-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}.json"
    report = {"source": BASE, "start": str(a.start), "end_inclusive": str(a.end),
              "symbols": symbols, "summary": counts, "records": records,
              "note": "Monthly files cover whole months. Existing files are verified but not overwritten. "
                      "Row counts do not prove interval completeness; metrics are OI snapshots, not trades."}
    with manifest.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"summary": counts, "manifest": str(manifest)}, indent=2))
    return 1 if counts.get("error", 0) else (2 if counts.get("missing_404", 0) else 0)


if __name__ == "__main__":
    sys.exit(main())
