# Binance USD-M historical inputs

Downloader for monthly funding-rate ZIPs, monthly 5m mark-price ZIPs, and
daily metrics ZIPs containing open interest. Raw archives are kept under
`data/futures-history/{fundingRate,markPriceKlines,metrics}/{symbol}/`.
Existing data elsewhere, including `data/funding/`, is never overwritten.

```sh
.venv/bin/python data-retrival/futures_history.py \
  --start 2025-05-31 --end 2026-08-31 --dry-run

.venv/bin/python data-retrival/futures_history.py \
  --start 2025-05-31 --end 2026-08-31
```

The date range is inclusive. Monthly archives include their entire month;
consumers must filter rows to the desired range. `--symbols` accepts a
comma-separated list and `--workers` defaults to 4, maximum 8. The public
archive does not require trading credentials.

Every archive is checked against Binance's SHA-256 `.CHECKSUM`, then its CSV
member name, required header and non-empty row count are checked before
atomic publication. Existing destination archives are checksum-verified but
never replaced. Each run writes a unique JSON manifest containing each URL,
status and available checksums. An HTTP 404 is explicitly reported as
`missing_404` (exit 2); other errors yield exit 1. Re-running requests missing
or failed files again. No automatic retry is performed.

**Checksums and headers do not establish historical coverage or valid data.**
Monthly funding and daily metrics can have expected cadence changes or gaps;
the manifest row count is not a completeness audit. Inspect timestamps,
duplicates, missing periods and listing dates before using for backtesting.
The ZIPs are not yet ingested by the backtest runner, and do not provide
historical order books, contract filters or Binance liquidation rules.
