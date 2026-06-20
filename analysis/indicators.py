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


def compute_market_snapshot(
    symbol: str,
    ohlcv: pd.DataFrame,
    *,
    minimum_history: int = REQUIRED_HISTORY,
) -> MarketSnapshot:
    """Compute technical indicators and return the latest market snapshot."""
    frame = _prepare_ohlcv(symbol, ohlcv, minimum_history)
    close = frame["close"]
    high = frame["high"]
    low = frame["low"]
    volume = frame["volume"]

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()

    bollinger_middle = close.rolling(20, min_periods=20).mean()
    bollinger_std = close.rolling(20, min_periods=20).std(ddof=0)
    bollinger_upper = bollinger_middle + 2 * bollinger_std
    bollinger_lower = bollinger_middle - 2 * bollinger_std

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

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
    rsi_14 = 100 - (100 / (1 + relative_strength))
    rsi_14 = rsi_14.mask(average_loss.eq(0), 100.0)
    rsi_14 = rsi_14.mask(average_gain.eq(0) & average_loss.eq(0), 50.0)

    obv = (close.diff().apply(_direction) * volume).cumsum()
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    volume_sma_20 = volume.rolling(20, min_periods=20).mean()

    values = {
        "rsi_14": rsi_14.iloc[-1],
        "macd": macd.iloc[-1],
        "macd_signal": macd_signal.iloc[-1],
        "macd_histogram": (macd - macd_signal).iloc[-1],
        "bollinger_middle": bollinger_middle.iloc[-1],
        "bollinger_upper": bollinger_upper.iloc[-1],
        "bollinger_lower": bollinger_lower.iloc[-1],
        "bollinger_width": (
            (bollinger_upper.iloc[-1] - bollinger_lower.iloc[-1])
            / bollinger_middle.iloc[-1]
        ),
        "ema_20": ema_20.iloc[-1],
        "ema_50": ema_50.iloc[-1],
        "atr_14": atr_14.iloc[-1],
        "obv": obv.iloc[-1],
        "volume_sma_20": volume_sma_20.iloc[-1],
    }
    if any(pd.isna(value) for value in values.values()):
        raise ValueError(f"{symbol}: insufficient usable history for indicators.")

    latest = frame.iloc[-1]
    return MarketSnapshot(
        symbol=_normalize_symbol(symbol),
        timestamp=pd.Timestamp(frame.index[-1]).to_pydatetime(),
        open=float(latest["open"]),
        high=float(latest["high"]),
        low=float(latest["low"]),
        close=float(latest["close"]),
        adj_close=_optional_float(latest.get("adj_close")),
        volume=float(latest["volume"]),
        return_1d=float(close.pct_change(1).iloc[-1]),
        return_5d=float(close.pct_change(5).iloc[-1]),
        indicators=TechnicalIndicators(
            **{key: float(value) for key, value in values.items()}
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