"""Save current Binance USD-M contract metadata; not historical delisting evidence."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

URL = "https://fapi.binance.com/fapi/v1/exchangeInfo"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; existing files are never overwritten")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    response = requests.get(URL, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("symbols"), list):
        raise ValueError("Unexpected Binance exchangeInfo response")
    rows = [
        {key: item.get(key) for key in ("symbol", "status", "contractType", "quoteAsset",
                                         "onboardDate", "deliveryDate")}
        for item in payload["symbols"]
        if item.get("quoteAsset") == "USDT" and item.get("contractType") == "PERPETUAL"
    ]
    if not rows:
        raise ValueError("No USDT perpetual contracts in exchangeInfo")
    output = {"source": URL, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
              "coverage": "Current exchangeInfo snapshot only; not a complete historical listing/delisting registry",
              "symbols": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(output, f, indent=2)
    print(f"Saved {len(rows)} current contracts to {args.output}")


if __name__ == "__main__":
    main()
