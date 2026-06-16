"""Fetch OHLCV bars from Yahoo Finance."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd
import yfinance as yf

try:
    from data.sqlite_cache import DEFAULT_DB_PATH, SQLiteCache
except ModuleNotFoundError:
    from sqlite_cache import DEFAULT_DB_PATH, SQLiteCache


def fetch_ohlcv(
    symbol: str,
    start: str,
    end: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch OHLCV data for one symbol and normalize column names."""
    frame = yf.download(
        symbol,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if frame.empty:
        return frame

    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)

    frame = frame.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )
    frame.index = pd.to_datetime(frame.index).tz_localize(None)
    frame = frame[["open", "high", "low", "close", "adj_close", "volume"]]
    return frame.apply(pd.to_numeric, errors="coerce")


def fetch_many(
    symbols: Iterable[str],
    start: str,
    end: str | None = None,
    interval: str = "1d",
) -> dict[str, pd.DataFrame]:
    return {
        symbol.upper(): fetch_ohlcv(symbol, start=start, end=end, interval=interval)
        for symbol in symbols
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch OHLCV bars with yfinance.")
    parser.add_argument("symbols", nargs="+", help="Ticker symbols, e.g. AAPL MSFT SPY.")
    parser.add_argument("--start", required=True, help="Start date, YYYY-MM-DD.")
    parser.add_argument("--end", help="End date, YYYY-MM-DD. Yahoo treats this as exclusive.")
    parser.add_argument("--interval", default="1d", help="Bar interval, e.g. 1d, 1h, 5m.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Print row counts without saving to SQLite.",
    )
    parser.add_argument(
        "--csv-dir",
        help="Optional directory to also write CSV files.",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    cache = None if args.no_cache else SQLiteCache(args.db)
    csv_dir = Path(args.csv_dir) if args.csv_dir else None

    if csv_dir:
        csv_dir.mkdir(parents=True, exist_ok=True)

    for symbol, frame in fetch_many(
        args.symbols,
        start=args.start,
        end=args.end,
        interval=args.interval,
    ).items():
        row_count = len(frame)
        if cache:
            row_count = cache.upsert_ohlcv(symbol, frame, interval=args.interval)
        if csv_dir:
            frame.to_csv(csv_dir / f"{symbol}_{args.interval}.csv")
        print(f"{symbol}: {row_count} rows")


if __name__ == "__main__":
    main()
