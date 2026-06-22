from __future__ import annotations

import pandas as pd

from agent_schema import MarketSnapshot, TechnicalIndicators


REQUIRED_HISTORY = 50
_COLUMN_ALIASES = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "adj close": "adj_close",
    "adj_close": "adj_close",
    "adjclose": "adj_close",
    "volume": "volume",
}
_REQUIRED_COLUMNS = {"open", "high", "low", "close", "volume"}
_INDICATOR_COLUMNS = (
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_histogram",
    "bollinger_middle",
    "bollinger_upper",
    "bollinger_lower",
    "bollinger_width",
    "bb_pct",
    "ema_20",
    "ema_50",
    "atr_14",
    "obv",
    "volume_sma_20",
    "volume_ratio",
)
_SNAPSHOT_VALUE_COLUMNS = ("return_1d", "return_5d", *_INDICATOR_COLUMNS)


def compute_market_snapshots(
    symbol: str,
    ohlcv: pd.DataFrame,
    minimum_history: int = REQUIRED_HISTORY,
) -> list[MarketSnapshot]:
    """Compute indicators once and return every fully warmed market snapshot."""
    frame = _prepare_ohlcv(symbol, ohlcv, minimum_history)
    enriched = _compute_enriched_frame(frame)
    ready = enriched.iloc[minimum_history - 1 :]
    if ready.empty:
        raise ValueError(f"{symbol}: no rows have a complete indicator history.")

    incomplete = ready.loc[:, list(_SNAPSHOT_VALUE_COLUMNS)].isna().any(axis=1)
    if incomplete.any():
        first_bad = pd.Timestamp(ready.index[incomplete][0]).isoformat()
        raise ValueError(
            f"{symbol}: incomplete derived indicators after warm-up at {first_bad}."
        )

    symbol_key = _normalize_symbol(symbol)
    return [
        _row_to_snapshot(symbol_key, timestamp, row)
        for timestamp, row in ready.iterrows()
    ]


def compute_market_snapshot(
    symbol: str,
    ohlcv: pd.DataFrame,
    minimum_history: int = REQUIRED_HISTORY,
) -> MarketSnapshot:
    """Return the latest snapshot from the shared per-bar computation path."""
    return compute_market_snapshots(symbol, ohlcv, minimum_history)[-1]


def _compute_enriched_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive all agent-readable price and volume signals in one vectorized pass."""
    enriched = frame.copy()
    close = enriched["close"]
    high = enriched["high"]
    low = enriched["low"]
    volume = enriched["volume"]

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    enriched["macd"] = ema_12 - ema_26
    enriched["macd_signal"] = enriched["macd"].ewm(
        span=9,
        adjust=False,
    ).mean()
    enriched["macd_histogram"] = enriched["macd"] - enriched["macd_signal"]

    enriched["bollinger_middle"] = close.rolling(20, min_periods=20).mean()
    bollinger_std = close.rolling(20, min_periods=20).std(ddof=0)
    enriched["bollinger_upper"] = enriched["bollinger_middle"] + 2 * bollinger_std
    enriched["bollinger_lower"] = enriched["bollinger_middle"] - 2 * bollinger_std
    band_range = enriched["bollinger_upper"] - enriched["bollinger_lower"]
    enriched["bollinger_width"] = band_range / enriched["bollinger_middle"]
    enriched["bb_pct"] = (close - enriched["bollinger_lower"]) / band_range
    enriched.loc[band_range.eq(0), "bb_pct"] = 0.5

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    enriched["atr_14"] = true_range.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()

    delta = close.diff()
    average_gain = delta.clip(lower=0).ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()
    average_loss = (-delta.clip(upper=0)).ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()
    relative_strength = average_gain / average_loss
    enriched["rsi_14"] = 100 - (100 / (1 + relative_strength))
    enriched.loc[average_loss.eq(0), "rsi_14"] = 100.0
    enriched.loc[average_gain.eq(0) & average_loss.eq(0), "rsi_14"] = 50.0

    enriched["ema_20"] = close.ewm(span=20, adjust=False).mean()
    enriched["ema_50"] = close.ewm(span=50, adjust=False).mean()
    enriched["obv"] = (delta.apply(_direction) * volume).cumsum()
    enriched["volume_sma_20"] = volume.rolling(20, min_periods=20).mean()
    enriched["volume_ratio"] = volume / enriched["volume_sma_20"]
    enriched.loc[enriched["volume_sma_20"].eq(0), "volume_ratio"] = 0.0
    enriched["return_1d"] = close.pct_change(1, fill_method=None)
    enriched["return_5d"] = close.pct_change(5, fill_method=None)

    values = enriched.loc[:, list(_SNAPSHOT_VALUE_COLUMNS)]
    enriched.loc[:, list(_SNAPSHOT_VALUE_COLUMNS)] = values.where(
        values.ne(float("inf")) & values.ne(float("-inf"))
    )
    return enriched


def _row_to_snapshot(
    symbol: str,
    timestamp: object,
    row: pd.Series,
) -> MarketSnapshot:
    return MarketSnapshot(
        symbol=symbol,
        timestamp=pd.Timestamp(timestamp).to_pydatetime(),
        open=float(row["open"]),
        high=float(row["high"]),
        low=float(row["low"]),
        close=float(row["close"]),
        adj_close=_optional_float(row.get("adj_close")),
        volume=float(row["volume"]),
        return_1d=float(row["return_1d"]),
        return_5d=float(row["return_5d"]),
        indicators=TechnicalIndicators(
            **{column: float(row[column]) for column in _INDICATOR_COLUMNS}
        ),
    )


def _prepare_ohlcv(
    symbol: str,
    ohlcv: pd.DataFrame,
    minimum_history: int,
) -> pd.DataFrame:
    symbol_key = _normalize_symbol(symbol)
    if minimum_history < REQUIRED_HISTORY:
        raise ValueError(f"minimum_history must be at least {REQUIRED_HISTORY}.")
    if ohlcv.empty:
        raise ValueError(f"{symbol_key}: OHLCV frame is empty.")

    frame = ohlcv.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame = frame.rename(
        columns={
            column: _COLUMN_ALIASES.get(str(column).strip().lower(), column)
            for column in frame.columns
        }
    )
    missing = _REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{symbol_key}: missing OHLCV columns {sorted(missing)}.")

    frame.index = pd.to_datetime(frame.index, errors="coerce")
    frame = frame.loc[~frame.index.isna()]
    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
    numeric_columns = [
        column
        for column in (*sorted(_REQUIRED_COLUMNS), "adj_close")
        if column in frame
    ]
    frame[numeric_columns] = frame[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )
    frame = frame.dropna(subset=sorted(_REQUIRED_COLUMNS))

    if len(frame) < minimum_history:
        raise ValueError(
            f"{symbol_key}: need at least {minimum_history} valid bars; got {len(frame)}."
        )
    latest = frame.iloc[-1]
    if latest["close"] <= 0 or latest["high"] < latest["low"]:
        raise ValueError(f"{symbol_key}: latest OHLCV bar is invalid.")
    return frame


def _direction(value: float) -> float:
    if pd.isna(value) or value == 0:
        return 0.0
    return 1.0 if value > 0 else -1.0


def _normalize_symbol(symbol: str) -> str:
    normalized = str(symbol).strip().upper()
    if not normalized:
        raise ValueError("symbol cannot be empty.")
    return normalized


def _optional_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)
