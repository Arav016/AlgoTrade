"""Fetch macroeconomic series from FRED."""

from __future__ import annotations

import argparse
import os
from typing import Iterable

import pandas as pd
from dotenv import load_dotenv
from fredapi import Fred

try:
    from data.sqlite_cache import DEFAULT_DB_PATH, SQLiteCache
except ModuleNotFoundError:
    from sqlite_cache import DEFAULT_DB_PATH, SQLiteCache


def build_fred_client(api_key: str | None = None) -> Fred:
    load_dotenv()
    resolved_key = api_key or os.getenv("FRED_API_KEY")
    if not resolved_key:
        raise RuntimeError("Set FRED_API_KEY in .env or pass --api-key.")
    return Fred(api_key=resolved_key)


def fetch_macro_series(
    series_id: str,
    start: str | None = None,
    end: str | None = None,
    fred: Fred | None = None,
    api_key: str | None = None,
) -> pd.Series:
    client = fred or build_fred_client(api_key)
    series = client.get_series(
        series_id.upper(),
        observation_start=start,
        observation_end=end,
    )
    series.index = pd.to_datetime(series.index)
    return series.rename(series_id.upper())


def fetch_many_macro_series(
    series_ids: Iterable[str],
    start: str | None = None,
    end: str | None = None,
    api_key: str | None = None,
) -> dict[str, pd.Series]:
    client = build_fred_client(api_key)
    return {
        series_id.upper(): fetch_macro_series(
            series_id,
            start=start,
            end=end,
            fred=client,
        )
        for series_id in series_ids
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch macro series from FRED.")
    parser.add_argument(
        "series_ids",
        nargs="+",
        help="FRED series IDs, e.g. FEDFUNDS CPIAUCSL UNRATE DGS10.",
    )
    parser.add_argument("--start", help="Start date, YYYY-MM-DD.")
    parser.add_argument("--end", help="End date, YYYY-MM-DD.")
    parser.add_argument("--api-key", help="FRED API key. Defaults to FRED_API_KEY in .env.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Print row counts without saving to SQLite.",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    cache = None if args.no_cache else SQLiteCache(args.db)

    for series_id, series in fetch_many_macro_series(
        args.series_ids,
        start=args.start,
        end=args.end,
        api_key=args.api_key,
    ).items():
        row_count = len(series.dropna())
        if cache:
            row_count = cache.upsert_macro_series(series_id, series)
        print(f"{series_id}: {row_count} rows")


if __name__ == "__main__":
    main()
