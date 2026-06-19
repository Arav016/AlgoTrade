from __future__ import annotations

import argparse
import sqlite3
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "cache" / "algotrade.db"
SCHEMA_VERSION = 2
_DAILY_INTERVALS = {"1d", "1wk", "1mo", "3mo"}


class SQLiteCache:
    """SQLite-backed cache for the project data fetchers."""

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
            self._migrate_macro_series(conn)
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
                    vintage_date TEXT NOT NULL DEFAULT '',
                    value REAL,
                    source TEXT NOT NULL DEFAULT 'fred',
                    fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (series_id, date, vintage_date, source)
                );

                CREATE INDEX IF NOT EXISTS idx_macro_series_date
                    ON macro_series (series_id, date);

                CREATE TABLE IF NOT EXISTS earnings (
                    symbol TEXT NOT NULL,
                    date TEXT NOT NULL,
                    eps_estimate REAL,
                    eps_actual REAL,
                    eps_surprise REAL,
                    surprise_pct REAL,
                    source TEXT NOT NULL DEFAULT 'yfinance',
                    fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (symbol, date, source)
                );

                CREATE INDEX IF NOT EXISTS idx_earnings_symbol_date
                    ON earnings (symbol, date);

                CREATE TABLE IF NOT EXISTS fundamentals (
                    symbol TEXT NOT NULL,
                    as_of_date TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    value REAL,
                    source TEXT NOT NULL DEFAULT 'yfinance',
                    fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (symbol, as_of_date, metric, source)
                );

                CREATE INDEX IF NOT EXISTS idx_fundamentals_symbol_metric
                    ON fundamentals (symbol, metric, as_of_date);

                CREATE TABLE IF NOT EXISTS cache_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                INSERT INTO cache_meta (key, value)
                VALUES ('schema_version', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (str(SCHEMA_VERSION),),
            )

    def _migrate_macro_series(self, conn: sqlite3.Connection) -> None:
        if not _table_exists(conn, "macro_series"):
            return

        columns = _table_columns(conn, "macro_series")
        if "vintage_date" in columns:
            return

        conn.executescript(
            """
            ALTER TABLE macro_series RENAME TO macro_series_legacy;

            CREATE TABLE macro_series (
                series_id TEXT NOT NULL,
                date TEXT NOT NULL,
                vintage_date TEXT NOT NULL DEFAULT '',
                value REAL,
                source TEXT NOT NULL DEFAULT 'fred',
                fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (series_id, date, vintage_date, source)
            );

            INSERT INTO macro_series (
                series_id, date, vintage_date, value, source, fetched_at
            )
            SELECT series_id, date, '', value, source, fetched_at
            FROM macro_series_legacy;

            DROP TABLE macro_series_legacy;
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

        symbol_key = _normalize_symbol(symbol)
        normalized = _canonicalize_frame(
            frame,
            {
                "open": ("open", "Open"),
                "high": ("high", "High"),
                "low": ("low", "Low"),
                "close": ("close", "Close"),
                "adj_close": ("adj_close", "Adj Close", "Adj_Close", "adjclose"),
                "volume": ("volume", "Volume"),
            },
        )

        rows = [
            (
                symbol_key,
                _bar_key(index_value, interval),
                interval,
                _nullable_float(row.get("open")),
                _nullable_float(row.get("high")),
                _nullable_float(row.get("low")),
                _nullable_float(row.get("close")),
                _nullable_float(row.get("adj_close")),
                _nullable_float(row.get("volume")),
                source,
            )
            for index_value, row in normalized.iterrows()
        ]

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
        params: list[str] = [_normalize_symbol(symbol), interval, source]

        _append_date_bounds(query, params, start, end)
        query.append("ORDER BY date")

        with self.connect() as conn:
            frame = pd.read_sql_query(" ".join(query), conn, params=params)

        return _frame_with_datetime_index(frame)

    def has_ohlcv(
        self,
        symbol: str,
        start: str,
        end: str,
        interval: str = "1d",
        source: str = "yfinance",
    ) -> bool:
        """Return True when cached OHLCV spans the requested date range."""
        start_key = _date_key(start) if interval in _DAILY_INTERVALS else _range_start_key(start)
        end_key = _date_key(end) if interval in _DAILY_INTERVALS else _range_end_key(end)
        return self._has_date_range(
            table="ohlcv",
            id_column="symbol",
            id_value=_normalize_symbol(symbol),
            start_key=start_key,
            end_key=end_key,
            extra_where="AND interval = ? AND source = ?",
            extra_params=[interval, source],
        )

    def upsert_macro_series(
        self,
        series_id: str,
        series: pd.Series,
        source: str = "fred",
        vintage_date: str | None = None,
    ) -> int:
        cleaned = pd.to_numeric(series, errors="coerce").dropna()
        if cleaned.empty:
            return 0

        series_key = _normalize_key(series_id)
        vintage_key = _date_key(vintage_date) if vintage_date else ""
        rows = [
            (series_key, _date_key(index_value), vintage_key, _nullable_float(value), source)
            for index_value, value in cleaned.items()
        ]

        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO macro_series (
                    series_id, date, vintage_date, value, source
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(series_id, date, vintage_date, source) DO UPDATE SET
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
        vintage_date: str | None = None,
    ) -> pd.Series:
        query = [
            "SELECT date, value",
            "FROM macro_series",
            "WHERE series_id = ? AND source = ? AND vintage_date = ?",
        ]
        params: list[str] = [
            _normalize_key(series_id),
            source,
            _date_key(vintage_date) if vintage_date else "",
        ]

        _append_date_bounds(query, params, start, end, date_only=True)
        query.append("ORDER BY date")

        with self.connect() as conn:
            frame = pd.read_sql_query(" ".join(query), conn, params=params)

        if frame.empty:
            return pd.Series(dtype="float64", name=_normalize_key(series_id))

        frame["date"] = pd.to_datetime(frame["date"])
        return frame.set_index("date")["value"].rename(_normalize_key(series_id))

    def has_macro_series(
        self,
        series_id: str,
        start: str,
        end: str,
        source: str = "fred",
        vintage_date: str | None = None,
    ) -> bool:
        """Return True when cached FRED data spans the requested date range."""
        return self._has_date_range(
            table="macro_series",
            id_column="series_id",
            id_value=_normalize_key(series_id),
            start_key=_date_key(start),
            end_key=_date_key(end),
            extra_where="AND source = ? AND vintage_date = ?",
            extra_params=[
                source,
                _date_key(vintage_date) if vintage_date else "",
            ],
        )

    def upsert_earnings(
        self,
        symbol: str,
        frame: pd.DataFrame,
        source: str = "yfinance",
    ) -> int:
        if frame.empty:
            return 0

        symbol_key = _normalize_symbol(symbol)
        normalized = _canonicalize_frame(
            frame,
            {
                "eps_estimate": ("eps_estimate", "epsEstimate", "EPS Estimate"),
                "eps_actual": ("eps_actual", "epsActual", "Reported EPS"),
                "eps_surprise": ("eps_surprise", "epsDifference", "Surprise"),
                "surprise_pct": ("surprise_pct", "surprisePercent", "Surprise(%)"),
            },
        )

        rows = [
            (
                symbol_key,
                _date_key(index_value),
                _nullable_float(row.get("eps_estimate")),
                _nullable_float(row.get("eps_actual")),
                _nullable_float(row.get("eps_surprise")),
                _nullable_float(row.get("surprise_pct")),
                source,
            )
            for index_value, row in normalized.iterrows()
        ]

        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO earnings (
                    symbol, date, eps_estimate, eps_actual, eps_surprise,
                    surprise_pct, source
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, date, source) DO UPDATE SET
                    eps_estimate = excluded.eps_estimate,
                    eps_actual = excluded.eps_actual,
                    eps_surprise = excluded.eps_surprise,
                    surprise_pct = excluded.surprise_pct,
                    fetched_at = CURRENT_TIMESTAMP
                """,
                rows,
            )

        return len(rows)

    def load_earnings(
        self,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
        source: str = "yfinance",
    ) -> pd.DataFrame:
        query = [
            "SELECT date, eps_estimate, eps_actual, eps_surprise, surprise_pct",
            "FROM earnings",
            "WHERE symbol = ? AND source = ?",
        ]
        params: list[str] = [_normalize_symbol(symbol), source]

        _append_date_bounds(query, params, start, end, date_only=True)
        query.append("ORDER BY date")

        with self.connect() as conn:
            frame = pd.read_sql_query(" ".join(query), conn, params=params)

        return _frame_with_datetime_index(frame)

    def upsert_fundamentals(
        self,
        symbol: str,
        values: Mapping[str, Any],
        source: str = "yfinance",
        as_of_date: str | None = None,
    ) -> int:
        if not values:
            return 0

        symbol_key = _normalize_symbol(symbol)
        as_of_key = _date_key(as_of_date or pd.Timestamp.utcnow())
        rows = [
            (symbol_key, as_of_key, str(metric), _nullable_float(value), source)
            for metric, value in values.items()
            if str(metric).strip()
        ]

        if not rows:
            return 0

        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO fundamentals (
                    symbol, as_of_date, metric, value, source
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(symbol, as_of_date, metric, source) DO UPDATE SET
                    value = excluded.value,
                    fetched_at = CURRENT_TIMESTAMP
                """,
                rows,
            )

        return len(rows)

    def load_latest_fundamentals(
        self,
        symbol: str,
        source: str = "yfinance",
    ) -> dict[str, float | None]:
        query = """
            SELECT metric, value
            FROM fundamentals
            WHERE symbol = ?
              AND source = ?
              AND as_of_date = (
                  SELECT MAX(as_of_date)
                  FROM fundamentals
                  WHERE symbol = ? AND source = ?
              )
            ORDER BY metric
        """
        params = [_normalize_symbol(symbol), source, _normalize_symbol(symbol), source]

        with self.connect() as conn:
            return {metric: value for metric, value in conn.execute(query, params)}

    def load_fundamentals(
        self,
        symbol: str,
        source: str = "yfinance",
    ) -> pd.DataFrame:
        query = """
            SELECT as_of_date, metric, value
            FROM fundamentals
            WHERE symbol = ? AND source = ?
            ORDER BY as_of_date, metric
        """
        with self.connect() as conn:
            frame = pd.read_sql_query(
                query,
                conn,
                params=[_normalize_symbol(symbol), source],
            )

        if frame.empty:
            return pd.DataFrame()

        pivoted = frame.pivot(index="as_of_date", columns="metric", values="value")
        pivoted.index = pd.to_datetime(pivoted.index)
        pivoted.index.name = "as_of_date"
        return pivoted.sort_index()

    def list_symbols(self) -> list[str]:
        return self._list_distinct("SELECT DISTINCT symbol FROM ohlcv ORDER BY symbol")

    def list_macro_series(self) -> list[str]:
        return self._list_distinct(
            "SELECT DISTINCT series_id FROM macro_series ORDER BY series_id"
        )

    def list_earnings_symbols(self) -> list[str]:
        return self._list_distinct(
            "SELECT DISTINCT symbol FROM earnings ORDER BY symbol"
        )

    def list_fundamental_symbols(self) -> list[str]:
        return self._list_distinct(
            "SELECT DISTINCT symbol FROM fundamentals ORDER BY symbol"
        )

    def ohlcv_coverage(self) -> pd.DataFrame:
        return self._coverage(
            """
            SELECT symbol, interval, source, MIN(date) AS start, MAX(date) AS end,
                   COUNT(*) AS rows
            FROM ohlcv
            GROUP BY symbol, interval, source
            ORDER BY symbol, interval, source
            """
        )

    def macro_coverage(self) -> pd.DataFrame:
        return self._coverage(
            """
            SELECT series_id, source,
                   NULLIF(vintage_date, '') AS vintage_date,
                   MIN(date) AS start, MAX(date) AS end, COUNT(*) AS rows
            FROM macro_series
            GROUP BY series_id, source, vintage_date
            ORDER BY series_id, source, vintage_date
            """
        )

    def earnings_coverage(self) -> pd.DataFrame:
        return self._coverage(
            """
            SELECT symbol, source, MIN(date) AS start, MAX(date) AS end,
                   COUNT(*) AS rows
            FROM earnings
            GROUP BY symbol, source
            ORDER BY symbol, source
            """
        )

    def fundamentals_coverage(self) -> pd.DataFrame:
        return self._coverage(
            """
            SELECT symbol, source, MIN(as_of_date) AS start, MAX(as_of_date) AS end,
                   COUNT(DISTINCT metric) AS metrics,
                   COUNT(*) AS rows
            FROM fundamentals
            GROUP BY symbol, source
            ORDER BY symbol, source
            """
        )

    def _coverage(self, query: str) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(query, conn)

    def _list_distinct(self, query: str) -> list[str]:
        with self.connect() as conn:
            return [row[0] for row in conn.execute(query).fetchall()]

    def _has_date_range(
        self,
        *,
        table: str,
        id_column: str,
        id_value: str,
        start_key: str,
        end_key: str,
        extra_where: str,
        extra_params: list[str],
    ) -> bool:
        if pd.Timestamp(start_key) > pd.Timestamp(end_key):
            raise ValueError("start must be on or before end.")

        query = f"""
            SELECT MIN(date), MAX(date), COUNT(*)
            FROM {table}
            WHERE {id_column} = ?
              AND date >= ?
              AND date <= ?
              {extra_where}
        """
        params = [id_value, start_key, end_key, *extra_params]

        with self.connect() as conn:
            row = conn.execute(query, params).fetchone()

        if row is None or row[2] == 0 or row[0] is None or row[1] is None:
            return False

        return pd.Timestamp(row[0]) <= pd.Timestamp(start_key) and pd.Timestamp(
            row[1]
        ) >= pd.Timestamp(end_key)


def _append_date_bounds(
    query: list[str],
    params: list[str],
    start: str | None,
    end: str | None,
    *,
    date_only: bool = False,
) -> None:
    if start:
        query.append("AND date >= ?")
        params.append(_date_key(start) if date_only else _range_start_key(start))
    if end:
        query.append("AND date <= ?")
        params.append(_date_key(end) if date_only else _range_end_key(end))


def _canonicalize_frame(
    frame: pd.DataFrame,
    aliases: Mapping[str, tuple[str, ...]],
) -> pd.DataFrame:
    normalized = frame.copy()
    normalized.index = pd.to_datetime(normalized.index)
    if normalized.index.tz is not None:
        normalized.index = normalized.index.tz_convert("UTC").tz_localize(None)

    selected: dict[str, pd.Series] = {}
    lower_columns = {str(column).lower(): column for column in normalized.columns}
    for canonical, candidates in aliases.items():
        for candidate in candidates:
            column = lower_columns.get(candidate.lower())
            if column is not None:
                selected[canonical] = normalized[column]
                break
        if canonical not in selected:
            selected[canonical] = pd.Series(index=normalized.index, dtype="float64")

    return pd.DataFrame(selected, index=normalized.index).apply(
        pd.to_numeric,
        errors="coerce",
    )


def _frame_with_datetime_index(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame

    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.set_index("date")
    frame.index.name = "date"
    return frame


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        is not None
    )


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table_name})")}


def _nullable_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_symbol(symbol: str) -> str:
    normalized = str(symbol).strip().upper()
    if not normalized:
        raise ValueError("symbol cannot be empty.")
    return normalized


def _normalize_key(value: str) -> str:
    normalized = str(value).strip().upper()
    if not normalized:
        raise ValueError("identifier cannot be empty.")
    return normalized


def _timestamp(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError(f"Invalid timestamp: {value!r}.")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def _date_key(value: object) -> str:
    return _timestamp(value).date().isoformat()


def _bar_key(value: object, interval: str) -> str:
    timestamp = _timestamp(value)
    if interval in _DAILY_INTERVALS and timestamp == timestamp.normalize():
        return timestamp.date().isoformat()
    return timestamp.isoformat()


def _range_start_key(value: str) -> str:
    timestamp = _timestamp(value)
    if timestamp == timestamp.normalize():
        return timestamp.date().isoformat()
    return timestamp.isoformat()


def _range_end_key(value: str) -> str:
    timestamp = _timestamp(value)
    if timestamp == timestamp.normalize():
        return timestamp.replace(
            hour=23,
            minute=59,
            second=59,
            microsecond=999999,
        ).isoformat()
    return timestamp.isoformat()


def _print_frame(frame: pd.DataFrame) -> None:
    if frame.empty:
        print("(empty)")
        return
    print(frame.to_string(index=False))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect the local AlgoTrade SQLite cache."
    )
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")

    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--list",
        choices=["symbols", "macro", "earnings", "fundamentals"],
        help="List cached identifiers.",
    )
    action.add_argument(
        "--coverage",
        choices=["ohlcv", "macro", "earnings", "fundamentals"],
        help="Print cached date coverage by data type.",
    )

    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    cache = SQLiteCache(args.db)

    if args.list:
        lists = {
            "symbols": cache.list_symbols,
            "macro": cache.list_macro_series,
            "earnings": cache.list_earnings_symbols,
            "fundamentals": cache.list_fundamental_symbols,
        }
        for value in lists[args.list]():
            print(value)
        return

    coverages = {
        "ohlcv": cache.ohlcv_coverage,
        "macro": cache.macro_coverage,
        "earnings": cache.earnings_coverage,
        "fundamentals": cache.fundamentals_coverage,
    }
    _print_frame(coverages[args.coverage]())


if __name__ == "__main__":
    main()
