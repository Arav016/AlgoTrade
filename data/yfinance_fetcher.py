from __future__ import annotations
import argparse
import logging
import time
from pathlib import Path
from typing import Iterable
import pandas as pd
import yfinance as yf

try:
    from data.sqlite_cache import DEFAULT_DB_PATH, SQLiteCache
except ModuleNotFoundError:
    from sqlite_cache import DEFAULT_DB_PATH, SQLiteCache

log = logging.getLogger(__name__)

_OHLCV_RENAME: dict[str, str] = {
    "Open":      "open",
    "High":      "high",
    "Low":       "low",
    "Close":     "close",
    "Adj Close": "adj_close",
    "Volume":    "volume",
}
_OHLCV_COLS = ["open", "high", "low", "close", "adj_close", "volume"]
_DAILY_INTERVALS = {"1d", "1wk", "1mo", "3mo"}
_FUNDAMENTAL_KEYS = (
    "pe_ratio",
    "forward_pe",
    "pb_ratio",
    "revenue_growth",
    "earnings_growth",
    "profit_margin",
    "debt_to_equity",
    "free_cashflow",
    "market_cap",
    "week_52_high",
    "week_52_low",
    "analyst_target",
    "short_float_pct",
    "next_earnings_date",
    "earnings_in_days",
)
DEFAULT_FUNDAMENTAL_RETRIES = 2
DEFAULT_FUNDAMENTAL_RETRY_DELAY_SECONDS = 2.0

def _normalize_frame(raw: pd.DataFrame) -> pd.DataFrame:

    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.copy()
        raw.columns = raw.columns.get_level_values(0)

    # fix names
    raw = raw.rename(columns=_OHLCV_RENAME)

    # 3. Keep only canonical columns that are actually present
    present = [c for c in _OHLCV_COLS if c in raw.columns]
    missing = set(_OHLCV_COLS) - set(present)
    if missing:
        log.warning("Columns missing after rename: %s", missing)
    raw = raw[present]

    # 4. Normalize index to tz-naive (stored as UTC-equivalent, no offset)
    raw.index = pd.to_datetime(raw.index)
    if raw.index.tz is not None:
        raw.index = raw.index.tz_localize(None)   

    
    return raw.apply(pd.to_numeric, errors="coerce")


def _download(
    symbols: list[str],
    start: str,
    end: str | None,
    interval: str,
) -> pd.DataFrame:
    """Download one or more symbols through the single Yahoo request path."""
    try:
        return yf.download(
            symbols,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception as exc:
        log.error("yf.download failed for %s: %s", ", ".join(symbols), exc)
        return pd.DataFrame()


def _extract_symbol(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Extract a symbol from Yahoo's single- or multi-symbol column layout."""
    if not isinstance(raw.columns, pd.MultiIndex):
        return raw.copy()

    for level in range(raw.columns.nlevels):
        if symbol in raw.columns.get_level_values(level):
            return raw.xs(symbol, axis=1, level=level)

    log.warning("Symbol %s not found in download result.", symbol)
    return pd.DataFrame()


def fetch_many(
    symbols: Iterable[str],
    start: str,
    end: str | None = None,
    interval: str = "1d",
) -> dict[str, pd.DataFrame]:
    """Fetch and normalize one or more OHLCV symbols in a single request."""
    symbol_list = list(dict.fromkeys(str(symbol).strip().upper() for symbol in symbols))
    symbol_list = [symbol for symbol in symbol_list if symbol]
    if not symbol_list:
        return {}

    raw = _download(symbol_list, start, end, interval)
    if raw.empty:
        log.warning("No OHLCV data returned for: %s", ", ".join(symbol_list))
        return {}

    result: dict[str, pd.DataFrame] = {}
    for symbol in symbol_list:
        frame = _extract_symbol(raw, symbol)
        if frame.empty:
            continue
        normalized = _normalize_frame(frame)
        if not normalized.empty:
            result[symbol] = normalized
    return result


def fetch_ohlcv(
    symbol: str,
    start: str,
    end: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch one symbol through the shared multi-symbol download path."""
    symbol_key = str(symbol).strip().upper()
    return fetch_many([symbol_key], start, end, interval).get(
        symbol_key,
        pd.DataFrame(),
    )


def get_ohlcv_cached(
    symbol: str,
    start: str,
    end: str,
    interval: str = "1d",
    cache: SQLiteCache | None = None,
    null_threshold: float = 0.05,
) -> pd.DataFrame:
    """Return validated OHLCV from cache or Yahoo, caching fresh data."""
    symbol = symbol.upper()
    cache_end = _cache_end_for_yahoo_end(end, interval)
    if cache is not None and cache.has_ohlcv(symbol, start, cache_end, interval):
        cached = cache.load_ohlcv(symbol, start, cache_end, interval)
        return validate_ohlcv(symbol, cached, null_threshold=null_threshold).dropna()

    frame = fetch_ohlcv(symbol, start, end, interval)
    if frame.empty:
        return frame

    clean = validate_ohlcv(symbol, frame, null_threshold=null_threshold).dropna()
    if cache is not None:
        cache.upsert_ohlcv(symbol, clean, interval=interval)
    return clean


def _cache_end_for_yahoo_end(end: str, interval: str) -> str:
    """Convert Yahoo's exclusive end date into an inclusive cache end key."""
    timestamp = pd.Timestamp(end)
    if pd.isna(timestamp):
        raise ValueError(f"Invalid end date: {end!r}.")

    if interval in _DAILY_INTERVALS and timestamp == timestamp.normalize():
        return (timestamp - pd.Timedelta(days=1)).date().isoformat()
    if timestamp == timestamp.normalize():
        return (timestamp - pd.Timedelta(microseconds=1)).isoformat()
    return timestamp.isoformat()


def fetch_earnings(symbol: str) -> pd.DataFrame:
    """
    Fetch historical earnings surprises for a symbol.

    Columns returned: eps_estimate, eps_actual, eps_surprise, surprise_pct
    Returns an empty DataFrame if no data is available.
    """
    symbol = symbol.upper()
    try:
        ticker = yf.Ticker(symbol)
        earnings = ticker.earnings_history
    except Exception as exc:
        log.error("fetch_earnings failed for %s: %s", symbol, exc)
        return pd.DataFrame()

    if earnings is None or earnings.empty:
        log.warning("No earnings history found for %s.", symbol)
        return pd.DataFrame()

    earnings = earnings.copy()
    earnings.index = pd.to_datetime(earnings.index)
    if earnings.index.tz is not None:
        earnings.index = earnings.index.tz_localize(None)

    return earnings.rename(columns={
        "epsEstimate":    "eps_estimate",
        "epsActual":      "eps_actual",
        "epsDifference":  "eps_surprise",
        "surprisePercent":"surprise_pct",
    })


def fetch_fundamentals(
    symbol: str,
    retries: int = DEFAULT_FUNDAMENTAL_RETRIES,
    retry_delay_seconds: float = DEFAULT_FUNDAMENTAL_RETRY_DELAY_SECONDS,
) -> dict:
    """
    Fetch point-in-time fundamental ratios for a symbol.

    All values are sourced from yfinance Ticker.info. Missing fields are returned
    as None. A transient Yahoo timeout is retried because the fundamentals
    endpoint is noticeably less reliable than historical OHLCV downloads.
    """
    symbol = symbol.upper()
    info = _fetch_ticker_info_with_retries(symbol, retries, retry_delay_seconds)
    if not info:
        return {}
    return _fundamentals_from_info(info)


def get_fundamentals_cached(
    symbol: str,
    cache: SQLiteCache | None = None,
    retries: int = DEFAULT_FUNDAMENTAL_RETRIES,
    retry_delay_seconds: float = DEFAULT_FUNDAMENTAL_RETRY_DELAY_SECONDS,
    refresh: bool = False,
) -> dict:
    """Return cache-first fundamentals, refreshing from Yahoo when needed."""
    symbol = symbol.upper()
    if cache is not None and not refresh:
        cached = cache.load_latest_fundamentals(symbol)
        if cached:
            return _complete_fundamentals(cached)

    fundamentals = fetch_fundamentals(
        symbol,
        retries=retries,
        retry_delay_seconds=retry_delay_seconds,
    )
    if fundamentals:
        if cache is not None:
            cache.upsert_fundamentals(symbol, fundamentals)
        return fundamentals

    if cache is None:
        return {}

    cached = cache.load_latest_fundamentals(symbol)
    if cached:
        log.warning("Using cached fundamentals for %s after live fetch failed.", symbol)
        return _complete_fundamentals(cached)
    return {}

def _fetch_ticker_info_with_retries(
    symbol: str,
    retries: int,
    retry_delay_seconds: float,
) -> dict:
    attempts = max(1, int(retries) + 1)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            info = yf.Ticker(symbol).get_info()
            if info:
                return info
            log.warning(
                "fetch_fundamentals returned empty info for %s on attempt %s/%s.",
                symbol,
                attempt,
                attempts,
            )
        except Exception as exc:
            last_error = exc
            log.warning(
                "fetch_fundamentals failed for %s on attempt %s/%s: %s",
                symbol,
                attempt,
                attempts,
                exc,
            )
        if attempt < attempts and retry_delay_seconds > 0:
            time.sleep(retry_delay_seconds)

    if last_error is not None:
        log.error(
            "fetch_fundamentals failed for %s after %s attempt(s): %s",
            symbol,
            attempts,
            last_error,
        )
    else:
        log.error(
            "fetch_fundamentals returned no usable info for %s after %s attempt(s).",
            symbol,
            attempts,
        )
    return {}


def _fundamentals_from_info(info: dict) -> dict:
    earnings_timestamp = info.get("earningsTimestamp")
    earnings_date = (
        pd.to_datetime(earnings_timestamp, unit="s", utc=True)
        if earnings_timestamp
        else None
    )
    earnings_in_days = (
        (earnings_date.normalize() - pd.Timestamp.now(tz="UTC").normalize()).days
        if earnings_date is not None
        else None
    )

    return {
        "pe_ratio":        info.get("trailingPE"),
        "forward_pe":      info.get("forwardPE"),
        "pb_ratio":        info.get("priceToBook"),
        "revenue_growth":  info.get("revenueGrowth"),
        "earnings_growth": info.get("earningsGrowth"),
        "profit_margin":   info.get("profitMargins"),
        "debt_to_equity":  info.get("debtToEquity"),
        "free_cashflow":   info.get("freeCashflow"),
        "market_cap":      info.get("marketCap"),
        "week_52_high":    info.get("fiftyTwoWeekHigh"),
        "week_52_low":     info.get("fiftyTwoWeekLow"),
        "analyst_target":  info.get("targetMeanPrice"),
        "short_float_pct": info.get("shortPercentOfFloat"),
        "next_earnings_date": earnings_timestamp,
        "earnings_in_days": earnings_in_days,
    }


def _complete_fundamentals(values: dict) -> dict:
    return {key: values.get(key) for key in _FUNDAMENTAL_KEYS}

def validate_ohlcv(symbol: str,frame: pd.DataFrame,null_threshold: float = 0.05,) -> pd.DataFrame:
    
    if frame.empty:
        raise ValueError(f"{symbol}: empty DataFrame — nothing to validate.")


    required = {"open", "high", "low", "close", "volume"}
    missing_cols = required - set(frame.columns)
    if missing_cols:
        raise ValueError(f"{symbol}: missing required columns {sorted(missing_cols)}.")

    
    null_frac = frame[list(required)].isnull().mean()
    bad = null_frac[null_frac > null_threshold]
    if not bad.empty:
        details = ", ".join(f"{col}={frac:.1%}" for col, frac in bad.items())
        raise ValueError(
            f"{symbol}: null fraction exceeds {null_threshold:.0%} threshold "
            f"in [{details}]. Possible data gap or delisted ticker."
        )

    
    nonpos = (frame["close"] <= 0) & frame["close"].notna()
    if nonpos.any():
        count = int(nonpos.sum())
        raise ValueError(
            f"{symbol}: {count} bar(s) with non-positive close price. "
            "Check for reverse splits or bad data."
        )

    
    inverted = (frame["high"] < frame["low"]) & frame[["high", "low"]].notna().all(axis=1)
    if inverted.any():
        first_bad = frame.index[inverted][0]
        raise ValueError(
            f"{symbol}: high < low on {first_bad.date()} — corrupt OHLC bar."
        )


    close_above_high = (frame["close"] > frame["high"]) & frame[["close", "high"]].notna().all(axis=1)
    close_below_low  = (frame["close"] < frame["low"])  & frame[["close", "low"]].notna().all(axis=1)
    oob = close_above_high | close_below_low
    if oob.any():
        count = int(oob.sum())
        raise ValueError(
            f"{symbol}: {count} bar(s) where close is outside [low, high]. "
            "Likely a split adjustment mismatch."
        )

    
    zero_vol = (frame["volume"].fillna(0) < 1e-6)
    zero_frac = zero_vol.mean()
    if zero_frac > 0.10:
        raise ValueError(
            f"{symbol}: {zero_frac:.1%} of bars have zero volume "
            "(threshold 10%). Possible illiquid or halted ticker."
        )

    return frame


def detect_gaps(frame: pd.DataFrame,interval: str = "1d") -> list[tuple[pd.Timestamp, pd.Timestamp]]: 
    if interval != "1d" or frame.empty:
        return []

    # bdate_range produces Mon-Fri dates — drop tz info to match tz-naive index
    index_dates = frame.index.normalize()   # zero out any time component
    expected = pd.bdate_range(index_dates[0], index_dates[-1]).normalize()

    missing = expected.difference(index_dates)
    if missing.empty:
        return []

    gaps: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    
    series = missing.to_series().reset_index(drop=True)
    group_id = (series.diff() > pd.Timedelta("1D")).cumsum()
    for _, group in series.groupby(group_id):
        gaps.append((group.iloc[0], group.iloc[-1]))

    return gaps

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fetch, validate, and cache OHLCV bars via yfinance.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("symbols", nargs="+", metavar="SYMBOL",
                   help="One or more ticker symbols, e.g. AAPL MSFT SPY.")
    p.add_argument("--start", required=True, metavar="YYYY-MM-DD",
                   help="Inclusive start date.")
    p.add_argument("--end", metavar="YYYY-MM-DD",
                   help="Exclusive end date (Yahoo convention). Defaults to today.")
    p.add_argument("--interval", default="1d",
                   help="Bar interval: 1d, 1h, 5m, etc.")
    p.add_argument("--db", default=str(DEFAULT_DB_PATH), metavar="PATH",
                   help="SQLite database path for caching.")
    p.add_argument("--no-cache", action="store_true",
                   help="Skip writing to SQLite; just print row counts.")
    p.add_argument("--csv-dir", metavar="DIR",
                   help="Also write per-symbol CSV files to this directory.")
    p.add_argument("--null-threshold", type=float, default=0.05, metavar="FRAC",
                   help="Max allowed null fraction per column (0–1).")
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cache = None if args.no_cache else SQLiteCache(args.db)
    csv_dir = Path(args.csv_dir) if args.csv_dir else None
    if csv_dir:
        csv_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, pd.DataFrame] = {}
    missing_symbols = [symbol.upper() for symbol in args.symbols]
    if cache is not None and args.end is not None:
        cache_end = _cache_end_for_yahoo_end(args.end, args.interval)
        missing_symbols = []
        for symbol in args.symbols:
            symbol_key = symbol.upper()
            if cache.has_ohlcv(symbol_key, args.start, cache_end, args.interval):
                results[symbol_key] = cache.load_ohlcv(
                    symbol_key,
                    args.start,
                    cache_end,
                    args.interval,
                )
            else:
                missing_symbols.append(symbol_key)

    if missing_symbols:
        results.update(
            fetch_many(
                missing_symbols,
                start=args.start,
                end=args.end,
                interval=args.interval,
            )
        )

    for symbol, frame in results.items():
        try:
            
            clean = validate_ohlcv(symbol, frame, null_threshold=args.null_threshold)
            
            clean = clean.dropna()

            gaps = detect_gaps(clean, args.interval)

            row_count = len(clean)
            if cache:
                row_count = cache.upsert_ohlcv(symbol, clean, interval=args.interval)
            if csv_dir:
                clean.to_csv(csv_dir / f"{symbol}_{args.interval}.csv")

            gap_msg = f"  ⚠ {len(gaps)} gap(s) detected" if gaps else ""
            print(f"  {symbol}: {row_count} rows{gap_msg}")

        except ValueError as exc:
            # Log and continue — one bad symbol should not abort the whole run
            print(f"  {symbol}: FAILED — {exc}")


if __name__ == "__main__":
    main()
