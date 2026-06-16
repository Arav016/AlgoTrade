"""Local SQLite cache for market and macro data."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_DB_PATH = Path("data/cache/algotrade.db")


class SQLiteCache:
    """Small SQLite cache for OHLCV bars and FRED macro series."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ohlcv (
                    symbol TEXT NOT NULL,
                    date TEXT NOT NULL,
                    interval TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    adj_close REAL,
                    volume REAL,
                    source TEXT NOT NULL DEFAULT 'yfinance',
                    fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (symbol, date, interval, source)
                );

                CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_date
                    ON ohlcv (symbol, date);

                CREATE TABLE IF NOT EXISTS macro_series (
                    series_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    value REAL,
                    source TEXT NOT NULL DEFAULT 'fred',
                    fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (series_id, date, source)
                );

                CREATE INDEX IF NOT EXISTS idx_macro_series_date
                    ON macro_series (series_id, date);
                """
            )

    def upsert_ohlcv(
        self,
        symbol: str,
        frame: pd.DataFrame,
        interval: str = "1d",
        source: str = "yfinance",
    ) -> int:
        if frame.empty:
            return 0

        rows = []
        normalized = frame.copy()
        normalized.index = pd.to_datetime(normalized.index)

        for date, row in normalized.iterrows():
            rows.append(
                (
                    symbol.upper(),
                    date.date().isoformat(),
                    interval,
                    _nullable_float(row.get("open")),
                    _nullable_float(row.get("high")),
                    _nullable_float(row.get("low")),
                    _nullable_float(row.get("close")),
                    _nullable_float(row.get("adj_close")),
                    _nullable_float(row.get("volume")),
                    source,
                )
            )

        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO ohlcv (
                    symbol, date, interval, open, high, low, close, adj_close,
                    volume, source
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, date, interval, source) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    adj_close = excluded.adj_close,
                    volume = excluded.volume,
                    fetched_at = CURRENT_TIMESTAMP
                """,
                rows,
            )

        return len(rows)

    def load_ohlcv(
        self,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
        interval: str = "1d",
        source: str = "yfinance",
    ) -> pd.DataFrame:
        query = [
            "SELECT date, open, high, low, close, adj_close, volume",
            "FROM ohlcv",
            "WHERE symbol = ? AND interval = ? AND source = ?",
        ]
        params: list[str] = [symbol.upper(), interval, source]

        if start:
            query.append("AND date >= ?")
            params.append(start)
        if end:
            query.append("AND date <= ?")
            params.append(end)

        query.append("ORDER BY date")

        with self.connect() as conn:
            frame = pd.read_sql_query(" ".join(query), conn, params=params)

        if frame.empty:
            return frame

        frame["date"] = pd.to_datetime(frame["date"])
        return frame.set_index("date")

    def upsert_macro_series(
        self,
        series_id: str,
        series: pd.Series,
        source: str = "fred",
    ) -> int:
        cleaned = series.dropna()
        if cleaned.empty:
            return 0

        rows = [
            (
                series_id.upper(),
                pd.Timestamp(date).date().isoformat(),
                _nullable_float(value),
                source,
            )
            for date, value in cleaned.items()
        ]

        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO macro_series (series_id, date, value, source)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(series_id, date, source) DO UPDATE SET
                    value = excluded.value,
                    fetched_at = CURRENT_TIMESTAMP
                """,
                rows,
            )

        return len(rows)

    def load_macro_series(
        self,
        series_id: str,
        start: str | None = None,
        end: str | None = None,
        source: str = "fred",
    ) -> pd.Series:
        query = [
            "SELECT date, value",
            "FROM macro_series",
            "WHERE series_id = ? AND source = ?",
        ]
        params: list[str] = [series_id.upper(), source]

        if start:
            query.append("AND date >= ?")
            params.append(start)
        if end:
            query.append("AND date <= ?")
            params.append(end)

        query.append("ORDER BY date")

        with self.connect() as conn:
            frame = pd.read_sql_query(" ".join(query), conn, params=params)

        if frame.empty:
            return pd.Series(dtype="float64", name=series_id.upper())

        frame["date"] = pd.to_datetime(frame["date"])
        return frame.set_index("date")["value"].rename(series_id.upper())

    def list_symbols(self) -> list[str]:
        return self._list_distinct("SELECT DISTINCT symbol FROM ohlcv ORDER BY symbol")

    def list_macro_series(self) -> list[str]:
        return self._list_distinct(
            "SELECT DISTINCT series_id FROM macro_series ORDER BY series_id"
        )

    def _list_distinct(self, query: str) -> list[str]:
        with self.connect() as conn:
            return [row[0] for row in conn.execute(query).fetchall()]


def _nullable_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect the local AlgoTrade SQLite cache.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")
    parser.add_argument(
        "--list",
        choices=["symbols", "macro"],
        required=True,
        help="List cached OHLCV symbols or FRED macro series.",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    cache = SQLiteCache(args.db)
    values = cache.list_symbols() if args.list == "symbols" else cache.list_macro_series()
    for value in values:
        print(value)


if __name__ == "__main__":
    main()
