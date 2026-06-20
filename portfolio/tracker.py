from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Mapping

import pandas as pd


@dataclass
class Position:
    """Long position tracked with average-cost accounting."""

    symbol: str
    quantity: float
    avg_cost: float
    last_price: float

    @property
    def market_value(self) -> float:
        return self.quantity * self.last_price

    @property
    def cost_basis(self) -> float:
        return self.quantity * self.avg_cost

    @property
    def unrealized_pnl(self) -> float:
        return self.market_value - self.cost_basis


@dataclass(frozen=True)
class Trade:
    """Executed trade record."""

    timestamp: datetime
    symbol: str
    side: str
    quantity: float
    price: float
    commission: float
    cash_delta: float
    realized_pnl: float
    notes: str = ""


@dataclass
class Portfolio:
    """In-memory long-only portfolio tracker."""

    starting_cash: float
    cash: float = field(init=False)
    realized_pnl: float = 0.0
    peak_equity: float = field(init=False)
    current_drawdown: float = 0.0
    positions: dict[str, Position] = field(default_factory=dict)
    equity_curve: list[dict[str, object]] = field(default_factory=list)
    trade_history: list[Trade] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.starting_cash < 0:
            raise ValueError("starting_cash cannot be negative.")

        self.cash = float(self.starting_cash)
        self.peak_equity = self.cash
        self._record_equity(timestamp=_utc_now())

    @property
    def market_value(self) -> float:
        return sum(position.market_value for position in self.positions.values())

    @property
    def unrealized_pnl(self) -> float:
        return sum(position.unrealized_pnl for position in self.positions.values())

    @property
    def total_equity(self) -> float:
        return self.cash + self.market_value

    def update_market_prices(
        self,
        prices: Mapping[str, float],
        *,
        timestamp: datetime | None = None,
    ) -> float:
        """Mark open positions to latest market prices and return total equity."""
        for symbol, price in prices.items():
            symbol_key = _normalize_symbol(symbol)
            if symbol_key not in self.positions:
                continue
            self.positions[symbol_key].last_price = _positive_float(price, "price")

        self._record_equity(timestamp=timestamp)
        return self.total_equity

    def buy(
        self,
        symbol: str,
        quantity: float,
        price: float,
        *,
        commission: float = 0.0,
        timestamp: datetime | None = None,
        notes: str = "",
    ) -> Trade:
        """Buy shares using available cash."""
        symbol_key = _normalize_symbol(symbol)
        quantity = _positive_float(quantity, "quantity")
        price = _positive_float(price, "price")
        commission = _non_negative_float(commission, "commission")
        gross_cost = quantity * price
        total_cost = gross_cost + commission

        if total_cost > self.cash:
            raise ValueError(
                f"Insufficient cash for {symbol_key} buy: "
                f"need {total_cost:.2f}, have {self.cash:.2f}."
            )

        position = self.positions.get(symbol_key)
        if position is None:
            self.positions[symbol_key] = Position(
                symbol=symbol_key,
                quantity=quantity,
                avg_cost=(gross_cost + commission) / quantity,
                last_price=price,
            )
        else:
            total_basis = position.cost_basis + gross_cost + commission
            position.quantity += quantity
            position.avg_cost = total_basis / position.quantity
            position.last_price = price

        self.cash -= total_cost
        trade = Trade(
            timestamp=timestamp or _utc_now(),
            symbol=symbol_key,
            side="BUY",
            quantity=quantity,
            price=price,
            commission=commission,
            cash_delta=-total_cost,
            realized_pnl=0.0,
            notes=notes,
        )
        self.trade_history.append(trade)
        self._record_equity(timestamp=trade.timestamp)
        return trade

    def sell(
        self,
        symbol: str,
        quantity: float,
        price: float,
        *,
        commission: float = 0.0,
        timestamp: datetime | None = None,
        notes: str = "",
    ) -> Trade:
        """Sell shares from an existing long position."""
        symbol_key = _normalize_symbol(symbol)
        quantity = _positive_float(quantity, "quantity")
        price = _positive_float(price, "price")
        commission = _non_negative_float(commission, "commission")

        position = self.positions.get(symbol_key)
        if position is None:
            raise ValueError(f"No open position for {symbol_key}.")
        if quantity > position.quantity:
            raise ValueError(
                f"Cannot sell {quantity:g} {symbol_key}; "
                f"only {position.quantity:g} available."
            )

        gross_proceeds = quantity * price
        net_proceeds = gross_proceeds - commission
        realized = (price - position.avg_cost) * quantity - commission

        self.cash += net_proceeds
        self.realized_pnl += realized
        position.quantity -= quantity
        position.last_price = price

        if _is_zero(position.quantity):
            del self.positions[symbol_key]

        trade = Trade(
            timestamp=timestamp or _utc_now(),
            symbol=symbol_key,
            side="SELL",
            quantity=quantity,
            price=price,
            commission=commission,
            cash_delta=net_proceeds,
            realized_pnl=realized,
            notes=notes,
        )
        self.trade_history.append(trade)
        self._record_equity(timestamp=trade.timestamp)
        return trade

    def close_position(
        self,
        symbol: str,
        price: float | None = None,
        *,
        commission: float = 0.0,
        timestamp: datetime | None = None,
        notes: str = "",
    ) -> Trade:
        """Close an open position at the supplied price or latest marked price."""
        symbol_key = _normalize_symbol(symbol)
        position = self.positions.get(symbol_key)
        if position is None:
            raise ValueError(f"No open position for {symbol_key}.")

        close_price = position.last_price if price is None else price
        return self.sell(
            symbol_key,
            position.quantity,
            close_price,
            commission=commission,
            timestamp=timestamp,
            notes=notes or "close_position",
        )

    def get_position_pct(self, symbol: str) -> float:
        equity = self.total_equity
        if equity <= 0:
            return 0.0

        position = self.positions.get(_normalize_symbol(symbol))
        if position is None:
            return 0.0
        return position.market_value / equity

    def get_total_value(self) -> float:
        return self.total_equity

    def get_drawdown(self) -> float:
        return self.current_drawdown

    def get_cash(self) -> float:
        return self.cash

    def get_equity_curve(self) -> pd.DataFrame:
        if not self.equity_curve:
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "cash",
                    "market_value",
                    "total_equity",
                    "realized_pnl",
                    "unrealized_pnl",
                    "peak_equity",
                    "current_drawdown",
                ]
            )

        frame = pd.DataFrame(self.equity_curve)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        return frame

    def get_returns_series(self, frequency: str | None = "B") -> pd.Series:
        """Return percentage returns suitable for quantstats.

        Multiple snapshots at the same timestamp are collapsed to the final
        portfolio state. By default, values are aligned to business days and
        carried forward across days without a new snapshot.
        """
        curve = self.get_equity_curve()
        if len(curve) < 2:
            return pd.Series(dtype="float64", name="returns")

        equity = curve.set_index("timestamp")["total_equity"].sort_index()
        equity = equity.groupby(level=0).last()
        if frequency is not None:
            equity = equity.resample(frequency).last().ffill()

        returns = equity.pct_change(fill_method=None)
        returns = returns.replace([float("inf"), float("-inf")], pd.NA).dropna()
        returns.name = "returns"
        return returns.astype("float64")

    def get_trade_stats(self) -> dict[str, int | float | None]:
        """Return realized trade metrics from sell executions."""
        realized_trades = [
            trade.realized_pnl for trade in self.trade_history if trade.side == "SELL"
        ]
        wins = [pnl for pnl in realized_trades if pnl > 0]
        losses = [pnl for pnl in realized_trades if pnl < 0]
        breakeven_count = len(realized_trades) - len(wins) - len(losses)
        trade_count = len(realized_trades)
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))

        return {
            "total_trades": trade_count,
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "breakeven_trades": breakeven_count,
            "win_rate": len(wins) / trade_count if trade_count else 0.0,
            "win_rate_pct": 100.0 * len(wins) / trade_count if trade_count else 0.0,
            "net_realized_pnl": sum(realized_trades),
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "profit_factor": gross_profit / gross_loss if gross_loss else None,
            "average_trade_pnl": (
                sum(realized_trades) / trade_count if trade_count else 0.0
            ),
            "average_win": sum(wins) / len(wins) if wins else 0.0,
            "average_loss": sum(losses) / len(losses) if losses else 0.0,
            "largest_win": max(wins, default=0.0),
            "largest_loss": min(losses, default=0.0),
        }

    def _record_equity(self, timestamp: datetime | None = None) -> None:
        total_equity = self.total_equity
        self.peak_equity = max(self.peak_equity, total_equity)
        self.current_drawdown = (
            0.0
            if self.peak_equity <= 0
            else max(0.0, (self.peak_equity - total_equity) / self.peak_equity)
        )
        self.equity_curve.append(
            {
                "timestamp": timestamp or _utc_now(),
                "cash": self.cash,
                "market_value": self.market_value,
                "total_equity": total_equity,
                "realized_pnl": self.realized_pnl,
                "unrealized_pnl": self.unrealized_pnl,
                "peak_equity": self.peak_equity,
                "current_drawdown": self.current_drawdown,
            }
        )


def _normalize_symbol(symbol: str) -> str:
    normalized = str(symbol).strip().upper()
    if not normalized:
        raise ValueError("symbol cannot be empty.")
    return normalized


def _positive_float(value: float, field_name: str) -> float:
    normalized = float(value)
    if normalized <= 0:
        raise ValueError(f"{field_name} must be positive.")
    return normalized


def _non_negative_float(value: float, field_name: str) -> float:
    normalized = float(value)
    if normalized < 0:
        raise ValueError(f"{field_name} cannot be negative.")
    return normalized


def _is_zero(value: float) -> bool:
    return abs(value) < 1e-12


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)
