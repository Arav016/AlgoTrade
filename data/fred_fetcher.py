from __future__ import annotations

import argparse
import logging
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import pandas as pd
from dotenv import load_dotenv
from fredapi import Fred

try:
    from data.sqlite_cache import DEFAULT_DB_PATH, SQLiteCache
except ModuleNotFoundError:
    from sqlite_cache import DEFAULT_DB_PATH, SQLiteCache


log = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MACRO_SERIES",
    "DEFAULT_MAX_MACRO_GAP_DAYS",
    "DEFAULT_CACHE_STALENESS_DAYS",
    "MIN_MACRO_SERIES",
    "DEFAULT_SERIES_DESCRIPTIONS",
    "FredFetchError",
    "FredFetchOptions",
    "build_fred_client",
    "cache_macro_series",
    "fetch_macro_series",
    "fetch_many_macro_series",
    "get_macro_series_cached",
    "get_many_macro_series_cached",
    "macro_series_to_frame",
    "resample_to_daily",
    "validate_macro_series",
]

MIN_MACRO_SERIES = 5
DEFAULT_MAX_MACRO_GAP_DAYS = 370
DEFAULT_CACHE_STALENESS_DAYS = 7
_SERIES_CACHE_STALENESS_DAYS = {
    "FEDFUNDS": 45,
    "CPIAUCSL": 45,
    "UNRATE": 45,
    "GDPC1": 125,
    "T10Y2Y": 7,
    "VIXCLS": 7,
}
DEFAULT_MACRO_SERIES: tuple[str, ...] = (
    "FEDFUNDS",
    "CPIAUCSL",
    "UNRATE",
    "T10Y2Y",
    "VIXCLS",
    "GDPC1",
)

DEFAULT_SERIES_DESCRIPTIONS: Mapping[str, str] = {
    "FEDFUNDS": "Effective Federal Funds Rate",
    "CPIAUCSL": "Consumer Price Index for All Urban Consumers",
    "UNRATE": "Civilian Unemployment Rate",
    "T10Y2Y": "10-Year minus 2-Year Treasury spread",
    "VIXCLS": "CBOE Volatility Index",
    "GDPC1": "Real Gross Domestic Product",
}

_SERIES_ID_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9._-]*$")

class FredFetchError(RuntimeError):
    """Raised when FRED returns no usable data or a request fails."""


@dataclass(frozen=True)
class FredFetchOptions:
    """Normalized options shared by single-series and batch fetches."""

    start: str | None = None
    end: str | None = None
    as_of_date: str | None = None
    drop_missing: bool = True

    def request_kwargs(self) -> dict[str, str]:
        if self.as_of_date is None:
            return {}
        return {"vintage_dates": self.as_of_date}

    @classmethod
    def from_inputs(
        cls,
        start: str | None,
        end: str | None,
        as_of_date: str | None,
        drop_missing: bool,
    ) -> FredFetchOptions:
        normalized_start = _normalize_date(start, "start")
        normalized_end = _normalize_date(end, "end")
        normalized_as_of = _normalize_date(as_of_date, "as_of_date")

        if (
            normalized_start is not None
            and normalized_end is not None
            and normalized_start > normalized_end
        ):
            raise ValueError("start must be on or before end.")

        return cls(
            start=normalized_start,
            end=normalized_end,
            as_of_date=normalized_as_of,
            drop_missing=drop_missing,
        )

def build_fred_client(api_key: str | None = None) -> Fred:
    """Build a FRED client using an explicit key or ``FRED_API_KEY``."""
    load_dotenv(override=False)
    resolved_key = (api_key or os.getenv("FRED_API_KEY") or "").strip()
    if not resolved_key:
        raise RuntimeError(
            "FRED API key missing. Set FRED_API_KEY in .env or pass --api-key."
        )
    return Fred(api_key=resolved_key)


def fetch_macro_series(
    series_id: str,
    start: str | None = None,
    end: str | None = None,
    fred: Fred | None = None,
    api_key: str | None = None,
    as_of_date: str | None = None,
    drop_missing: bool = True,
) -> pd.Series:
    """Fetch and clean one FRED series."""
    normalized_id = _normalize_series_id(series_id)
    options = FredFetchOptions.from_inputs(
        start=start,
        end=end,
        as_of_date=as_of_date,
        drop_missing=drop_missing,
    )
    client = fred or build_fred_client(api_key)
    return _fetch_one_series(client, normalized_id, options)


def fetch_many_macro_series(
    series_ids: Iterable[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    api_key: str | None = None,
    fred: Fred | None = None,
    as_of_date: str | None = None,
    drop_missing: bool = True,
    skip_errors: bool = False,
    minimum_series: int = MIN_MACRO_SERIES,
) -> dict[str, pd.Series]:
    """Fetch a validated basket of macro series with one shared FRED client."""
    normalized_ids = _normalize_series_ids(series_ids)
    _require_minimum_count(
        actual=len(normalized_ids),
        minimum=minimum_series,
        item_name="unique macro series",
    )
    options = FredFetchOptions.from_inputs(
        start=start,
        end=end,
        as_of_date=as_of_date,
        drop_missing=drop_missing,
    )
    fetched, failures = _fetch_normalized_macro_series(
        normalized_ids,
        options=options,
        fred=fred,
        api_key=api_key,
        skip_errors=skip_errors,
    )
    _require_minimum_count(
        actual=len(fetched),
        minimum=minimum_series,
        item_name="successfully fetched macro series",
        failures=failures,
    )
    return fetched


def macro_series_to_frame(series_by_id: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Outer-join mixed-frequency macro series without filling missing values."""
    if not series_by_id:
        raise ValueError("series_by_id cannot be empty.")

    frame = pd.DataFrame(
        {_normalize_series_id(series_id): series for series_id, series in series_by_id.items()}
    ).sort_index()
    frame.index.name = "date"
    return frame


def resample_to_daily(
    frame: pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
    freq: str = "B",
) -> pd.DataFrame:
    """Forward-fill mixed-frequency FRED data onto a daily calendar.

    This preserves point-in-time behavior: values are carried forward only after
    their publication/observation date, and dates before the first observation
    remain missing.
    """
    if frame.empty:
        return frame.copy()

    raw_frame = frame.copy()
    raw_frame.index = pd.to_datetime(raw_frame.index)
    if raw_frame.index.tz is not None:
        raw_frame.index = raw_frame.index.tz_localize(None)
    raw_frame = raw_frame.sort_index()

    daily = raw_frame.copy()

    start_date = pd.Timestamp(start) if start is not None else daily.index.min()
    end_date = pd.Timestamp(end) if end is not None else daily.index.max()
    if pd.isna(start_date) or pd.isna(end_date):
        raise ValueError("start and end must be valid dates.")
    if start_date > end_date:
        raise ValueError("start must be on or before end.")

    calendar = pd.date_range(start_date.normalize(), end_date.normalize(), freq=freq)
    daily = daily.reindex(daily.index.union(calendar)).sort_index().ffill()
    daily = daily.reindex(calendar)
    daily.index.name = "date"
    daily.attrs["raw_macro_frame"] = raw_frame
    return daily


def validate_macro_series(
    series_id: str,
    series: pd.Series,
    min_observations: int = 2,
    null_threshold: float = 0.20,
    max_gap_days: int = DEFAULT_MAX_MACRO_GAP_DAYS,
) -> pd.Series:
    """Validate FRED observations before the Macro Watcher consumes them.

    Catches FRED-specific failures: non-numeric/missing payloads, duplicate or
    invalid observation dates, and stale/discontinued series with large gaps.
    """
    normalized_id = _normalize_series_id(series_id)
    if series is None or len(series) == 0:
        raise FredFetchError(f"{normalized_id}: FRED returned no observations.")
    if min_observations < 1:
        raise ValueError("min_observations must be at least 1.")
    if not 0 <= null_threshold <= 1:
        raise ValueError("null_threshold must be between 0 and 1.")
    if max_gap_days < 1:
        raise ValueError("max_gap_days must be positive.")

    index = pd.to_datetime(series.index, errors="coerce")
    if index.isna().any():
        raise FredFetchError(f"{normalized_id}: contains invalid observation dates.")
    if index.duplicated().any():
        raise FredFetchError(f"{normalized_id}: contains duplicate observation dates.")

    values = pd.to_numeric(pd.Series(series).to_numpy(), errors="coerce")
    null_fraction = float(pd.isna(values).mean())
    if null_fraction > null_threshold:
        raise FredFetchError(
            f"{normalized_id}: missing/non-numeric observations exceed "
            f"{null_threshold:.0%} threshold ({null_fraction:.1%})."
        )

    cleaned = pd.Series(values, index=index, name=normalized_id, dtype="float64")
    cleaned = cleaned.dropna().sort_index()
    if len(cleaned) < min_observations:
        raise FredFetchError(
            f"{normalized_id}: only {len(cleaned)} usable observation(s); "
            f"need at least {min_observations}."
        )

    gaps = cleaned.index.to_series().diff().dropna()
    if not gaps.empty and gaps.max() > pd.Timedelta(days=max_gap_days):
        raise FredFetchError(
            f"{normalized_id}: largest observation gap is {gaps.max().days} days; "
            f"threshold is {max_gap_days} days."
        )

    return cleaned


def cache_macro_series(
    cache: SQLiteCache,
    series_by_id: Mapping[str, pd.Series],
    vintage_date: str | None = None,
) -> dict[str, int]:
    """Persist fetched FRED series and return row counts by series ID."""
    normalized_vintage = _normalize_date(vintage_date, "vintage_date")
    return {
        _normalize_series_id(series_id): cache.upsert_macro_series(
            series_id,
            series,
            vintage_date=normalized_vintage,
        )
        for series_id, series in series_by_id.items()
    }


def get_macro_series_cached(
    series_id: str,
    start: str,
    end: str,
    cache: SQLiteCache | None = None,
    fred: Fred | None = None,
    api_key: str | None = None,
    as_of_date: str | None = None,
    drop_missing: bool = True,
    max_staleness_days: int | None = None,
) -> pd.Series:
    """Load one FRED series from cache when coverage exists, otherwise fetch it."""
    normalized_id = _normalize_series_id(series_id)
    options = FredFetchOptions.from_inputs(
        start=start,
        end=end,
        as_of_date=as_of_date,
        drop_missing=drop_missing,
    )
    if cache is not None:
        cached = _load_recent_cached_series(
            cache,
            normalized_id,
            options,
            max_staleness_days=max_staleness_days,
        )
        if cached is not None:
            return cached

    client = fred or build_fred_client(api_key)
    try:
        series = _fetch_one_series(client, normalized_id, options)
    except FredFetchError:
        if cache is not None:
            cached = _load_recent_cached_series(
                cache,
                normalized_id,
                options,
                max_staleness_days=max_staleness_days,
            )
            if cached is not None:
                log.warning(
                    "%s: FRED fetch failed; using recent cached data through %s.",
                    normalized_id,
                    cached.index.max().date(),
                )
                return cached
        raise
    if cache is not None:
        cache.upsert_macro_series(
            normalized_id,
            series,
            vintage_date=options.as_of_date,
        )
    return series


def get_many_macro_series_cached(
    series_ids: Iterable[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    cache: SQLiteCache | None = None,
    fred: Fred | None = None,
    api_key: str | None = None,
    as_of_date: str | None = None,
    drop_missing: bool = True,
    skip_errors: bool = False,
    minimum_series: int = MIN_MACRO_SERIES,
    max_staleness_days: int | None = None,
) -> dict[str, pd.Series]:
    """Cache-first batch FRED fetch with partial cache-hit support."""
    normalized_ids = _normalize_series_ids(series_ids)
    _require_minimum_count(
        actual=len(normalized_ids),
        minimum=minimum_series,
        item_name="unique macro series",
    )
    options = FredFetchOptions.from_inputs(
        start=start,
        end=end,
        as_of_date=as_of_date,
        drop_missing=drop_missing,
    )

    if cache is None or options.start is None or options.end is None:
        fetched, fetch_failures = _fetch_normalized_macro_series(
            normalized_ids,
            options=options,
            api_key=api_key,
            fred=fred,
            skip_errors=skip_errors,
        )
        _require_minimum_count(
            actual=len(fetched),
            minimum=minimum_series,
            item_name="successfully fetched macro series",
            failures=fetch_failures,
        )
        return fetched

    fetched: dict[str, pd.Series] = {}
    missing_ids: list[str] = []
    for series_id in normalized_ids:
        cached = _load_recent_cached_series(
            cache,
            series_id,
            options,
            max_staleness_days=max_staleness_days,
        )
        if cached is not None:
            fetched[series_id] = cached
        else:
            missing_ids.append(series_id)

    fetch_failures: dict[str, str] = {}
    if missing_ids:
        fresh, fetch_failures = _fetch_normalized_macro_series(
            missing_ids,
            options=options,
            api_key=api_key,
            fred=fred,
            skip_errors=True,
        )
        cache_macro_series(cache, fresh, vintage_date=options.as_of_date)
        fetched.update(fresh)
        for series_id, reason in list(fetch_failures.items()):
            cached = _load_recent_cached_series(
                cache,
                series_id,
                options,
                max_staleness_days=max_staleness_days,
            )
            if cached is not None:
                log.warning(
                    "%s: FRED fetch failed (%s); using recent cached data through %s.",
                    series_id,
                    reason,
                    cached.index.max().date(),
                )
                fetched[series_id] = cached
                del fetch_failures[series_id]
        if fetch_failures and not skip_errors:
            _require_minimum_count(
                actual=len(fetched),
                minimum=minimum_series,
                item_name="available macro series",
                failures=fetch_failures,
            )

    _require_minimum_count(
        actual=len(fetched),
        minimum=minimum_series,
        item_name="available macro series",
        failures=fetch_failures,
    )
    return {
        series_id: fetched[series_id]
        for series_id in normalized_ids
        if series_id in fetched
    }

def _load_recent_cached_series(
    cache: SQLiteCache,
    series_id: str,
    options: FredFetchOptions,
    max_staleness_days: int | None = None,
) -> pd.Series | None:
    if options.start is None or options.end is None:
        return None

    cached = cache.load_macro_series(
        series_id,
        options.start,
        options.end,
        vintage_date=options.as_of_date,
    )
    if cached.empty:
        return None

    requested_start = pd.Timestamp(options.start)
    requested_end = pd.Timestamp(options.end)
    cached_start = pd.Timestamp(cached.index.min())
    cached_end = pd.Timestamp(cached.index.max())
    allowed_staleness = _cache_staleness_days(series_id, max_staleness_days)

    starts_close_enough = (
        cached_start <= requested_start
        or (cached_start - requested_start).days <= allowed_staleness
    )
    ends_close_enough = (
        cached_end >= requested_end
        or (requested_end - cached_end).days <= allowed_staleness
    )
    if starts_close_enough and ends_close_enough:
        return cached
    return None


def _cache_staleness_days(series_id: str, override: int | None = None) -> int:
    if override is not None:
        if override < 0:
            raise ValueError("max_staleness_days cannot be negative.")
        return int(override)
    return _SERIES_CACHE_STALENESS_DAYS.get(
        _normalize_series_id(series_id),
        DEFAULT_CACHE_STALENESS_DAYS,
    )

def _fetch_normalized_macro_series(
    series_ids: tuple[str, ...] | list[str],
    options: FredFetchOptions,
    api_key: str | None = None,
    fred: Fred | None = None,
    skip_errors: bool = False,
) -> tuple[dict[str, pd.Series], dict[str, str]]:
    """Fetch already-normalized IDs without applying batch policy checks."""
    client = fred or build_fred_client(api_key)
    fetched: dict[str, pd.Series] = {}
    failures: dict[str, str] = {}

    for series_id in series_ids:
        try:
            fetched[series_id] = _fetch_one_series(client, series_id, options)
        except FredFetchError as exc:
            if not skip_errors:
                raise
            failures[series_id] = str(exc)
            log.error("%s", exc)

    return fetched, failures


def _fetch_one_series(
    client: Fred,
    series_id: str,
    options: FredFetchOptions,
) -> pd.Series:
    try:
        raw = client.get_series(
            series_id,
            observation_start=options.start,
            observation_end=options.end,
            **options.request_kwargs(),
        )
    except Exception as exc:
        mode = f" as of {options.as_of_date}" if options.as_of_date else ""
        raise FredFetchError(
            f"{series_id}: failed to fetch FRED observations{mode}: {exc}"
        ) from exc

    cleaned = _clean_series(series_id, raw, options)
    log.info(
        "Fetched %s (%d observations, %s to %s%s)",
        series_id,
        len(cleaned),
        cleaned.index.min().date(),
        cleaned.index.max().date(),
        f", vintage {options.as_of_date}" if options.as_of_date else "",
    )
    return cleaned


def _clean_series(
    series_id: str,
    raw: pd.Series,
    options: FredFetchOptions,
) -> pd.Series:
    if raw is None or len(raw) == 0:
        raise FredFetchError(f"{series_id}: FRED returned no observations.")

    index = pd.to_datetime(raw.index, errors="coerce")
    values = pd.to_numeric(pd.Series(raw).to_numpy(), errors="coerce")
    cleaned = pd.Series(values, index=index, name=series_id, dtype="float64")
    if options.start is not None:
        cleaned = cleaned.loc[cleaned.index >= pd.Timestamp(options.start)]
    if options.end is not None:
        cleaned = cleaned.loc[cleaned.index <= pd.Timestamp(options.end)]

    validated = validate_macro_series(series_id, cleaned)
    if options.drop_missing:
        return validated

    return cleaned.loc[validated.index.min() : validated.index.max()].sort_index()

def _normalize_series_ids(series_ids: Iterable[str] | None) -> tuple[str, ...]:
    selected = DEFAULT_MACRO_SERIES if series_ids is None else tuple(series_ids)
    normalized = tuple(dict.fromkeys(_normalize_series_id(item) for item in selected))
    if not normalized:
        raise ValueError("At least one FRED series ID is required.")
    return normalized


def _normalize_series_id(series_id: str) -> str:
    normalized = str(series_id).strip().upper()
    if not normalized:
        raise ValueError("FRED series ID cannot be empty.")
    if not _SERIES_ID_PATTERN.fullmatch(normalized):
        raise ValueError(f"Invalid FRED series ID: {series_id!r}.")
    return normalized


def _normalize_date(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None

    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a valid date, got {value!r}.") from exc

    if pd.isna(timestamp):
        raise ValueError(f"{field_name} must be a valid date, got {value!r}.")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)

    return timestamp.strftime("%Y-%m-%d")


def _require_minimum_count(
    actual: int,
    minimum: int,
    item_name: str,
    failures: Mapping[str, str] | None = None,
) -> None:
    if minimum < 1:
        raise ValueError("minimum_series must be at least 1.")
    if actual >= minimum:
        return

    if failures is None:
        raise ValueError(
            f"At least {minimum} {item_name} are required; received {actual}."
        )

    failed_ids = ", ".join(failures) or "none"
    raise FredFetchError(
        f"Only {actual} {item_name} were available; "
        f"at least {minimum} are required. Failed: {failed_ids}."
    )


# CLI

def _build_parser() -> argparse.ArgumentParser:
    defaults = " ".join(DEFAULT_MACRO_SERIES)
    parser = argparse.ArgumentParser(
        description="Fetch at least five validated macro series from FRED."
    )
    parser.add_argument(
        "series_ids",
        nargs="*",
        metavar="SERIES_ID",
        help=f"FRED IDs. Omit to use defaults: {defaults}",
    )
    parser.add_argument("--start", help="Observation start date, YYYY-MM-DD.")
    parser.add_argument("--end", help="Observation end date, YYYY-MM-DD.")
    parser.add_argument(
        "--as-of",
        dest="as_of_date",
        help="Fetch and cache the historical vintage known on this date.",
    )
    parser.add_argument(
        "--minimum-series",
        type=int,
        default=MIN_MACRO_SERIES,
        help="Minimum successful series required for the batch.",
    )
    parser.add_argument(
        "--api-key",
        help="FRED API key. Defaults to FRED_API_KEY in .env.",
    )
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite path.")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Fetch and print results without saving to SQLite.",
    )
    parser.add_argument(
        "--skip-errors",
        action="store_true",
        help="Continue after individual failures if the minimum still succeeds.",
    )
    parser.add_argument(
        "--keep-missing",
        action="store_true",
        help="Keep NaN observations instead of dropping them.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable informational logging.",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        cache = None if args.no_cache else SQLiteCache(args.db)
        fetched = get_many_macro_series_cached(
            args.series_ids or None,
            start=args.start,
            end=args.end,
            cache=cache,
            api_key=args.api_key,
            as_of_date=args.as_of_date,
            drop_missing=not args.keep_missing,
            skip_errors=args.skip_errors,
            minimum_series=args.minimum_series,
        )
    except (ValueError, RuntimeError) as exc:
        parser.exit(status=1, message=f"error: {exc}\n")

    row_counts = {
        series_id: len(series.dropna()) for series_id, series in fetched.items()
    }
    action = "fetched"
    if not args.no_cache:
        action = "available in cache"

    for series_id, series in fetched.items():
        first_date = series.index.min().date()
        last_date = series.index.max().date()
        description = DEFAULT_SERIES_DESCRIPTIONS.get(series_id, "Custom FRED series")
        print(
            f"{series_id} ({description}): {row_counts[series_id]} rows {action} "
            f"({first_date} to {last_date})"
        )


if __name__ == "__main__":
    main()
