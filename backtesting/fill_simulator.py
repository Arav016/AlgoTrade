from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from agent_schema import ExecutionOrder


@dataclass(frozen=True)
class BacktestFill:
    """Simulated fill result for one daily backtest bar."""

    filled: bool
    action: str
    quantity: float
    fill_price: float | None
    reason: str


def simulate_order_fill(
    order: ExecutionOrder,
    next_bar: Mapping[str, Any],
    market_slippage_bps: float = 5.0,
) -> BacktestFill:
    """Simulate next-bar daily fill mechanics for the backtest engine."""
    if order.action == "HOLD":
        return BacktestFill(False, order.action, 0.0, None, "No order submitted.")

    open_price = _positive_float(_bar_value(next_bar, "open"), "next_bar.open")
    high_price = _positive_float(_bar_value(next_bar, "high"), "next_bar.high")
    low_price = _positive_float(_bar_value(next_bar, "low"), "next_bar.low")
    slippage = _non_negative_float(market_slippage_bps, "market_slippage_bps") / 10_000.0

    if order.order_type == "market":
        fill_price = (
            open_price * (1.0 + slippage)
            if order.action == "BUY"
            else open_price * (1.0 - slippage)
        )
        return BacktestFill(
            True,
            order.action,
            order.quantity,
            fill_price,
            "Market order filled at next open with configured slippage.",
        )

    limit_price = _positive_float(order.limit_price, "order.limit_price")
    if order.action == "BUY":
        if low_price > limit_price:
            return BacktestFill(
                False,
                order.action,
                order.quantity,
                None,
                "Buy limit was not touched by the next bar low.",
            )
        fill_price = min(open_price * (1.0 + slippage), limit_price)
        return BacktestFill(
            True,
            order.action,
            order.quantity,
            fill_price,
            "Buy limit filled after the next bar traded at or below limit.",
        )

    if high_price < limit_price:
        return BacktestFill(
            False,
            order.action,
            order.quantity,
            None,
            "Sell limit was not touched by the next bar high.",
        )
    fill_price = max(open_price * (1.0 - slippage), limit_price)
    return BacktestFill(
        True,
        order.action,
        order.quantity,
        fill_price,
        "Sell limit filled after the next bar traded at or above limit.",
    )


def _bar_value(bar: Mapping[str, Any], key: str) -> Any:
    for candidate in (key, key.lower(), key.upper(), key.title()):
        if candidate in bar:
            return bar[candidate]
    raise KeyError(f"next_bar is missing {key!r}.")


def _positive_float(value: Any, field_name: str) -> float:
    normalized = float(value)
    if normalized <= 0.0:
        raise ValueError(f"{field_name} must be positive.")
    return normalized


def _non_negative_float(value: Any, field_name: str) -> float:
    normalized = float(value)
    if normalized < 0.0:
        raise ValueError(f"{field_name} cannot be negative.")
    return normalized
