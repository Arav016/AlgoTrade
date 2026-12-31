from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtesting.run_paths import default_market_cache_db
from data.sqlite_cache import SQLiteCache
from data.yfinance_fetcher import fetch_earnings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch yfinance earnings history and write it to the SQLite earnings cache.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--symbol",
        action="append",
        default=None,
        help="Ticker(s) to fetch. Use comma-separated values or repeat --symbol.",
    )
    parser.add_argument("--db", type=Path, default=default_market_cache_db(), help="SQLite market-data cache.")
    args = parser.parse_args()

    symbols = _parse_symbols(args.symbol or ["AAPL"])
    cache = SQLiteCache(args.db)
    total_rows = 0
    print("Fetching earnings history")
    print(f"  DB: {Path(args.db)}")
    print(f"  Symbols: {', '.join(symbols)}")
    print()
    for symbol in symbols:
        frame = fetch_earnings(symbol)
        if frame.empty:
            print(f"{symbol}: 0 rows fetched")
            continue
        rows = cache.upsert_earnings(symbol, frame)
        total_rows += rows
        first_date = frame.index.min().date().isoformat()
        last_date = frame.index.max().date().isoformat()
        print(f"{symbol}: cached {rows} rows ({first_date} to {last_date})")
    print()
    print(f"Total cached earnings rows written: {total_rows}")


def _parse_symbols(values: list[str]) -> list[str]:
    symbols: list[str] = []
    for value in values:
        for part in str(value).split(","):
            symbol = part.strip().upper()
            if symbol:
                symbols.append(symbol)
    if not symbols:
        raise ValueError("At least one symbol is required.")
    return list(dict.fromkeys(symbols))


if __name__ == "__main__":
    main()
