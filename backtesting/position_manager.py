from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

import pandas as pd

from agent_schema import MarketSnapshot


ExitAction = Literal["HOLD", "REDUCE", "EXIT"]
ExitTrigger = Literal["none", "stop_loss", "take_profit", "trailing_stop", "time_stop"]


@dataclass(frozen=True)
class PositionExitConfig:
    """Deterministic per-position exit rules for historical replay."""

    enabled: bool = True
    stop_loss_atr: float = 2.0
    take_profit_atr: float = 2.0
    trailing_stop_pct: float = 0.10
    max_holding_days: int = 30
    take_profit_size_adjustment: Literal[0.3, 0.5, 1.0] = 0.5
    time_stop_size_adjustment: Literal[0.3, 0.5, 1.0] = 0.5


@dataclass(frozen=True)
class PositionExitRecommendation:
    """Mechanical exit recommendation emitted before LLM reasoning."""

    action: ExitAction
    trigger: ExitTrigger
    size_adjustment: Literal[0.0, 0.3, 0.5, 1.0]
    reason: str
    entry_price: float | None = None
    current_price: float | None = None
    peak_price: float | None = None
    days_held: int = 0


@dataclass
class _PositionExitState:
    entry_date: date
    entry_price: float
    entry_atr: float
    peak_price: float
    took_profit: bool = False
    took_time_stop: bool = False

class PositionManager:
    """Fast deterministic position-management layer.

    This handles mechanical risk exits without spending LLM calls. It does not
    decide fresh entries and does not replace thesis-based Analyst exits.
    """

    def __init__(self, config: PositionExitConfig | None = None) -> None:
        self.config = config or PositionExitConfig()
        _validate_config(self.config)
        self._state_by_symbol: dict[str, _PositionExitState] = {}

    def register_entry(
        self,
        symbol: str,
        entry_date: str | date | datetime,
        entry_price: float,
        entry_atr: float,
    ) -> None:
        symbol_key = _normalize_symbol(symbol)
        price = _positive_float(entry_price, "entry_price")
        atr = _positive_float(entry_atr, "entry_atr")
        current = self._state_by_symbol.get(symbol_key)
        if current is None:
            self._state_by_symbol[symbol_key] = _PositionExitState(
                entry_date=_date_value(entry_date),
                entry_price=price,
                entry_atr=atr,
                peak_price=price,
            )
            return
        current.entry_price = price
        current.entry_atr = atr
        current.peak_price = max(current.peak_price, price)

    def confirm_reduction(
        self,
        symbol: str,
        trigger: ExitTrigger,
    ) -> None:
        """Mark a partial mechanical exit as accepted/applied."""
        state = self._state_by_symbol.get(_normalize_symbol(symbol))
        if state is None:
            return
        if trigger == "take_profit":
            state.took_profit = True
        elif trigger == "time_stop":
            state.took_time_stop = True
    def clear_position(self, symbol: str) -> None:
        self._state_by_symbol.pop(_normalize_symbol(symbol), None)

    def evaluate(
        self,
        symbol: str,
        snapshot: MarketSnapshot,
        portfolio: Any,
    ) -> PositionExitRecommendation:
        if not self.config.enabled:
            return _hold("Position Manager disabled.")

        symbol_key = _normalize_symbol(symbol)
        position = _position_for(portfolio, symbol_key)
        if position is None or _position_quantity(position) <= 0.0:
            self.clear_position(symbol_key)
            return _hold("No open position to manage.")

        state = self._state_by_symbol.get(symbol_key)
        if state is None:
            state = _PositionExitState(
                entry_date=_date_value(snapshot.timestamp),
                entry_price=_position_avg_cost(position),
                entry_atr=_positive_float(snapshot.indicators.atr_14, "snapshot ATR"),
                peak_price=max(_position_avg_cost(position), float(snapshot.close)),
            )
            self._state_by_symbol[symbol_key] = state

        current_price = _positive_float(snapshot.close, "snapshot.close")
        state.peak_price = max(state.peak_price, current_price)
        days_held = max(0, (_date_value(snapshot.timestamp) - state.entry_date).days)

        stop_price = state.entry_price - self.config.stop_loss_atr * state.entry_atr
        if current_price <= stop_price:
            return PositionExitRecommendation(
                action="EXIT",
                trigger="stop_loss",
                size_adjustment=1.0,
                reason=(
                    f"Stop loss triggered: close {current_price:.2f} <= "
                    f"entry {state.entry_price:.2f} - {self.config.stop_loss_atr:.2f} ATR."
                ),
                entry_price=state.entry_price,
                current_price=current_price,
                peak_price=state.peak_price,
                days_held=days_held,
            )

        trailing_stop = state.peak_price * (1.0 - self.config.trailing_stop_pct)
        if state.peak_price > state.entry_price and current_price <= trailing_stop:
            return PositionExitRecommendation(
                action="EXIT",
                trigger="trailing_stop",
                size_adjustment=1.0,
                reason=(
                    f"Trailing stop triggered: close {current_price:.2f} <= "
                    f"{self.config.trailing_stop_pct:.1%} below peak {state.peak_price:.2f}."
                ),
                entry_price=state.entry_price,
                current_price=current_price,
                peak_price=state.peak_price,
                days_held=days_held,
            )

        take_profit_price = state.entry_price + self.config.take_profit_atr * state.entry_atr
        if not state.took_profit and current_price >= take_profit_price:
            return PositionExitRecommendation(
                action="REDUCE",
                trigger="take_profit",
                size_adjustment=self.config.take_profit_size_adjustment,
                reason=(
                    f"Take profit triggered: close {current_price:.2f} >= "
                    f"entry {state.entry_price:.2f} + {self.config.take_profit_atr:.2f} ATR."
                ),
                entry_price=state.entry_price,
                current_price=current_price,
                peak_price=state.peak_price,
                days_held=days_held,
            )

        if (
            not state.took_time_stop
            and days_held >= self.config.max_holding_days
            and current_price <= state.entry_price
        ):
            return PositionExitRecommendation(
                action="REDUCE",
                trigger="time_stop",
                size_adjustment=self.config.time_stop_size_adjustment,
                reason=(
                    f"Time stop triggered after {days_held} days without positive progress."
                ),
                entry_price=state.entry_price,
                current_price=current_price,
                peak_price=state.peak_price,
                days_held=days_held,
            )

        return PositionExitRecommendation(
            action="HOLD",
            trigger="none",
            size_adjustment=0.0,
            reason="No mechanical exit trigger fired.",
            entry_price=state.entry_price,
            current_price=current_price,
            peak_price=state.peak_price,
            days_held=days_held,
        )


def _hold(reason: str) -> PositionExitRecommendation:
    return PositionExitRecommendation(
        action="HOLD",
        trigger="none",
        size_adjustment=0.0,
        reason=reason,
    )


def _validate_config(config: PositionExitConfig) -> None:
    _positive_float(config.stop_loss_atr, "stop_loss_atr")
    _positive_float(config.take_profit_atr, "take_profit_atr")
    _positive_float(config.trailing_stop_pct, "trailing_stop_pct")
    if config.trailing_stop_pct >= 1.0:
        raise ValueError("trailing_stop_pct must be less than 1.0.")
    if config.max_holding_days < 1:
        raise ValueError("max_holding_days must be at least 1.")


def _normalize_symbol(symbol: str) -> str:
    normalized = str(symbol).strip().upper()
    if not normalized:
        raise ValueError("symbol cannot be empty.")
    return normalized



def _position_for(portfolio: Any, symbol: str) -> Any:
    positions = getattr(portfolio, "positions", {})
    if isinstance(positions, Mapping):
        return positions.get(symbol)
    return None


def _position_quantity(position: Any) -> float:
    return float(getattr(position, "quantity", 0.0))


def _position_avg_cost(position: Any) -> float:
    return float(getattr(position, "avg_cost", 0.0))

def _positive_float(value: object, field_name: str) -> float:
    normalized = float(value)
    if normalized <= 0.0:
        raise ValueError(f"{field_name} must be positive.")
    return normalized


def _date_value(value: str | date | datetime | pd.Timestamp) -> date:
    return pd.Timestamp(value).date()
