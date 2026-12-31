from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtesting.run_paths import default_market_cache_db
from data.sqlite_cache import SQLiteCache


@dataclass(frozen=True)
class EarningsCoverage:
    symbol: str
    earnings_records: int
    first_earnings_date: str | None
    last_earnings_date: str | None
    replay_bars: int
    bars_with_next_earnings: int
    blackout_bars: int
    execution_urgent_bars: int
    min_earnings_in_days: int | None
    median_earnings_in_days: float | None
    max_earnings_in_days: int | None

    @property
    def coverage_pct(self) -> float:
        return _pct(self.bars_with_next_earnings, self.replay_bars)

    @property
    def blackout_pct(self) -> float:
        return _pct(self.blackout_bars, self.replay_bars)

    @property
    def urgent_pct(self) -> float:
        return _pct(self.execution_urgent_bars, self.replay_bars)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit cached point-in-time earnings-date coverage before running "
            "historical replay or ablation. No APIs or LLMs are called."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--symbol",
        action="append",
        default=None,
        help="Ticker(s) to audit. Use comma-separated values or repeat --symbol.",
    )
    parser.add_argument("--start", required=True, help="Replay start date, YYYY-MM-DD.")
    parser.add_argument("--end", required=True, help="Replay end date, YYYY-MM-DD.")
    parser.add_argument("--db", type=Path, default=default_market_cache_db(), help="SQLite market-data cache.")
    parser.add_argument("--minimum-history", type=int, default=50, help="Warm-up bars skipped before agents run.")
    parser.add_argument("--blackout-days", type=int, default=5, help="Risk Manager earnings blackout window.")
    parser.add_argument("--urgent-days", type=int, default=2, help="Execution urgency window.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    symbols = _parse_symbols(args.symbol or ["AAPL"])
    cache = SQLiteCache(args.db)
    rows = [
        audit_symbol(
            cache,
            symbol,
            args.start,
            args.end,
            minimum_history=args.minimum_history,
            blackout_days=args.blackout_days,
            urgent_days=args.urgent_days,
        )
        for symbol in symbols
    ]
    frame = pd.DataFrame([_row_payload(row) for row in rows])

    print("Earnings coverage audit")
    print(f"  DB: {Path(args.db)}")
    print(f"  Window: {args.start} to {args.end}")
    print(f"  Symbols: {', '.join(symbols)}")
    print()
    if frame.empty:
        print("No symbols to audit.")
        return
    print(frame.to_string(index=False))
    print()
    total_bars = int(frame["replay_bars"].sum())
    total_non_null = int(frame["bars_with_next_earnings"].sum())
    total_blackout = int(frame["blackout_bars"].sum())
    total_urgent = int(frame["execution_urgent_bars"].sum())
    print(
        "Totals: "
        f"earnings_in_days non-null {total_non_null}/{total_bars} "
        f"({_pct(total_non_null, total_bars):.1f}%), "
        f"blackout {total_blackout}/{total_bars} "
        f"({_pct(total_blackout, total_bars):.1f}%), "
        f"execution urgent {total_urgent}/{total_bars} "
        f"({_pct(total_urgent, total_bars):.1f}%)."
    )
    if total_non_null == 0:
        print(
            "Note: earnings timing is safe but starved. The blackout and "
            "execution urgency checks will not fire without cached future "
            "earnings calendar records."
        )

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.csv, index=False)
        print(f"Wrote CSV: {args.csv}")


def audit_symbol(
    cache: SQLiteCache,
    symbol: str,
    start: str,
    end: str,
    minimum_history: int,
    blackout_days: int,
    urgent_days: int,
) -> EarningsCoverage:
    symbol_key = symbol.strip().upper()
    replay_dates = _replay_dates(cache, symbol_key, start, end, minimum_history)
    earnings_dates = _earnings_dates(cache, symbol_key, start, end)
    values = [_next_earnings_in_days(bar_date, earnings_dates) for bar_date in replay_dates]
    non_null = [value for value in values if value is not None]
    blackout = [value for value in non_null if 0 <= value <= blackout_days]
    urgent = [value for value in non_null if 0 <= value <= urgent_days]
    return EarningsCoverage(
        symbol=symbol_key,
        earnings_records=len(earnings_dates),
        first_earnings_date=_date_text(earnings_dates[0]) if earnings_dates else None,
        last_earnings_date=_date_text(earnings_dates[-1]) if earnings_dates else None,
        replay_bars=len(replay_dates),
        bars_with_next_earnings=len(non_null),
        blackout_bars=len(blackout),
        execution_urgent_bars=len(urgent),
        min_earnings_in_days=min(non_null) if non_null else None,
        median_earnings_in_days=float(pd.Series(non_null).median()) if non_null else None,
        max_earnings_in_days=max(non_null) if non_null else None,
    )


def _replay_dates(
    cache: SQLiteCache,
    symbol: str,
    start: str,
    end: str,
    minimum_history: int,
) -> list[pd.Timestamp]:
    with cache.connect() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT date
            FROM ohlcv
            WHERE symbol = ? AND interval = '1d'
              AND date >= ? AND date <= ?
            ORDER BY date
            """,
            (symbol, start, end),
        ).fetchall()
    dates = [pd.Timestamp(row[0]).normalize() for row in rows]
    warm_start = max(0, int(minimum_history) - 1)
    return dates[warm_start:-1] if len(dates) > warm_start else []


def _earnings_dates(
    cache: SQLiteCache,
    symbol: str,
    start: str,
    end: str,
) -> list[pd.Timestamp]:
    with cache.connect() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT date
            FROM earnings
            WHERE symbol = ? AND date >= ? AND date <= ?
            ORDER BY date
            """,
            (symbol, start, end),
        ).fetchall()
    return [pd.Timestamp(row[0]).normalize() for row in rows]


def _next_earnings_in_days(
    bar_date: pd.Timestamp,
    earnings_dates: Iterable[pd.Timestamp],
) -> int | None:
    future_dates = [date for date in earnings_dates if date >= bar_date]
    if not future_dates:
        return None
    return int((min(future_dates) - bar_date).days)


def _row_payload(row: EarningsCoverage) -> dict[str, object]:
    return {
        "symbol": row.symbol,
        "earnings_records": row.earnings_records,
        "first_earnings_date": row.first_earnings_date,
        "last_earnings_date": row.last_earnings_date,
        "replay_bars": row.replay_bars,
        "bars_with_next_earnings": row.bars_with_next_earnings,
        "coverage_pct": round(row.coverage_pct, 2),
        "blackout_bars": row.blackout_bars,
        "blackout_pct": round(row.blackout_pct, 2),
        "execution_urgent_bars": row.execution_urgent_bars,
        "execution_urgent_pct": round(row.urgent_pct, 2),
        "min_earnings_in_days": row.min_earnings_in_days,
        "median_earnings_in_days": row.median_earnings_in_days,
        "max_earnings_in_days": row.max_earnings_in_days,
    }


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


def _date_text(value: pd.Timestamp) -> str:
    return value.date().isoformat()


def _pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return 100.0 * float(numerator) / float(denominator)


if __name__ == "__main__":
    main()
