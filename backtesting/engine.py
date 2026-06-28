from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from agent_schema import ExecutionOrder
from agents import LangGraphTradingPipeline, PortfolioSnapshot
from analysis import compute_market_snapshots
from portfolio.tracker import Portfolio, Trade

from .fill_simulator import BacktestFill, simulate_order_fill


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for one historical simulation run."""

    starting_cash: float = 100_000.0
    market_slippage_bps: float = 5.0
    commission_per_trade: float = 0.0
    minimum_history: int = 50
    target_position_pct: float | None = None


@dataclass(frozen=True)
class BacktestMetrics:
    """Summary metrics suitable for README ablation tables."""

    sharpe: float
    sortino: float
    max_drawdown: float
    annual_return: float
    win_rate: float
    total_trades: int
    ending_equity: float
    total_return: float


@dataclass(frozen=True)
class BacktestEvent:
    """One bar's decision and next-bar fill result."""

    bar_date: str
    fill_date: str | None
    action: str
    final_action: str
    quantity: float
    filled: bool
    fill_price: float | None
    fill_reason: str
    weighted_score: float
    error: str | None = None


@dataclass(frozen=True)
class BacktestResult:
    """Complete output of one backtest run."""

    symbol: str
    portfolio: Portfolio
    events: list[BacktestEvent]
    metrics: BacktestMetrics
    decisions: pd.DataFrame
    equity_curve: pd.DataFrame


class BacktestEngine:
    """Outer loop that feeds historical bars through a LangGraph pipeline."""

    def __init__(
        self,
        pipeline: LangGraphTradingPipeline,
        config: BacktestConfig | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.config = config or BacktestConfig()
        self._open_entries: dict[str, tuple[str, float]] = {}

    def run(
        self,
        symbol: str,
        ohlcv: pd.DataFrame,
        fundamentals: Mapping[str, Any] | None = None,
        earnings_records: list[Mapping[str, Any]] | None = None,
        symbol_sector: str = "UNKNOWN",
        sector_by_symbol: Mapping[str, str] | None = None,
        atr_30d_average: float | None = None,
        macro_regime: Any = None,
    ) -> BacktestResult:
        """Run a chronological daily-bar backtest for one symbol."""
        clean_ohlcv = _prepare_ohlcv(ohlcv)
        snapshots = compute_market_snapshots(
            symbol,
            clean_ohlcv,
            minimum_history=self.config.minimum_history,
        )
        snapshot_by_date = {pd.Timestamp(s.timestamp).normalize(): s for s in snapshots}
        ohlcv_by_date = clean_ohlcv.copy()
        ohlcv_by_date.index = pd.to_datetime(ohlcv_by_date.index).normalize()
        portfolio = Portfolio(self.config.starting_cash)
        events: list[BacktestEvent] = []
        decisions: list[dict[str, Any]] = []

        snapshot_dates = [pd.Timestamp(s.timestamp).normalize() for s in snapshots]
        for bar_date, next_date in zip(snapshot_dates[:-1], snapshot_dates[1:]):
            snapshot = snapshot_by_date[bar_date]
            next_bar = ohlcv_by_date.loc[next_date]
            portfolio.update_market_prices(
                {snapshot.symbol: snapshot.close},
                timestamp=_utc_timestamp(snapshot.timestamp),
            )
            state = {
                "symbol": snapshot.symbol,
                "bar_date": bar_date.date().isoformat(),
                "market_snapshot": snapshot,
                "fundamentals": dict(fundamentals or {}),
                "earnings_records": list(earnings_records or []),
                "portfolio_snapshot": PortfolioSnapshot.from_portfolio(portfolio),
                "symbol_sector": symbol_sector,
                "sector_by_symbol": dict(sector_by_symbol or {}),
                "atr_30d_average": float(atr_30d_average or snapshot.indicators.atr_14),
                "target_position_pct": self.config.target_position_pct,
            }
            if macro_regime is not None:
                state["macro_regime"] = macro_regime

            final_state = self.pipeline.invoke(state)
            decision = final_state["decision"]
            order = decision.execution_order
            fill = simulate_order_fill(
                order,
                next_bar,
                market_slippage_bps=self.config.market_slippage_bps,
            )
            trade, fill_reason = self._apply_fill(
                portfolio,
                snapshot.symbol,
                fill,
                _utc_timestamp(next_date),
                bar_date.date().isoformat(),
            )
            portfolio.update_market_prices(
                {snapshot.symbol: float(next_bar["close"])},
                timestamp=_utc_timestamp(next_date),
            )

            event = BacktestEvent(
                bar_date=bar_date.date().isoformat(),
                fill_date=next_date.date().isoformat() if fill.filled else None,
                action=order.action,
                final_action=decision.final_action,
                quantity=fill.quantity if fill.filled else 0.0,
                filled=fill.filled and trade is not None,
                fill_price=fill.fill_price if trade is not None else None,
                fill_reason=fill_reason,
                weighted_score=decision.weighted_score,
                error=final_state.get("error"),
            )
            events.append(event)
            decisions.append(
                {
                    "bar_date": event.bar_date,
                    "fill_date": event.fill_date,
                    "final_action": event.final_action,
                    "order_action": event.action,
                    "filled": event.filled,
                    "fill_price": event.fill_price,
                    "weighted_score": event.weighted_score,
                    "error": event.error,
                }
            )

        equity_curve = portfolio.get_equity_curve()
        metrics = compute_backtest_metrics(portfolio)
        return BacktestResult(
            symbol=symbol.strip().upper(),
            portfolio=portfolio,
            events=events,
            metrics=metrics,
            decisions=pd.DataFrame(decisions),
            equity_curve=equity_curve,
        )

    def _apply_fill(
        self,
        portfolio: Portfolio,
        symbol: str,
        fill: BacktestFill,
        timestamp: datetime,
        entry_bar_date: str,
    ) -> tuple[Trade | None, str]:
        if not fill.filled or fill.fill_price is None or fill.quantity <= 0:
            return None, fill.reason

        try:
            if fill.action == "BUY":
                trade = portfolio.buy(
                    symbol,
                    fill.quantity,
                    fill.fill_price,
                    commission=self.config.commission_per_trade,
                    timestamp=timestamp,
                    notes=fill.reason,
                )
                self._open_entries[trade.symbol] = (entry_bar_date, fill.fill_price)
                return trade, fill.reason

            position = portfolio.positions.get(symbol.strip().upper())
            if position is None:
                return None, "Sell fill skipped because no open position exists."
            entry_date, entry_price = self._open_entries.get(
                position.symbol,
                (entry_bar_date, position.avg_cost),
            )
            trade = portfolio.sell(
                symbol,
                min(fill.quantity, position.quantity),
                fill.fill_price,
                commission=self.config.commission_per_trade,
                timestamp=timestamp,
                notes=fill.reason,
            )
            realized_return = (fill.fill_price - entry_price) / entry_price
            self.pipeline.record_trade_outcome(
                symbol,
                entry_date,
                timestamp.date().isoformat(),
                realized_return,
            )
            if symbol.strip().upper() not in portfolio.positions:
                self._open_entries.pop(symbol.strip().upper(), None)
            return trade, fill.reason
        except ValueError as exc:
            return None, f"Fill rejected by portfolio: {exc}"


def compute_backtest_metrics(portfolio: Portfolio) -> BacktestMetrics:
    returns = portfolio.get_returns_series(frequency="B")
    equity_curve = portfolio.get_equity_curve()
    trade_stats = portfolio.get_trade_stats()
    ending_equity = portfolio.get_total_value()
    total_return = (
        ending_equity / portfolio.starting_cash - 1.0
        if portfolio.starting_cash > 0
        else 0.0
    )
    annual_return = _annualized_return(equity_curve, total_return)
    sharpe = _sharpe(returns)
    sortino = _sortino(returns)
    max_drawdown = (
        float(equity_curve["current_drawdown"].max())
        if not equity_curve.empty
        else 0.0
    )
    return BacktestMetrics(
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_drawdown,
        annual_return=annual_return,
        win_rate=float(trade_stats["win_rate"]),
        total_trades=int(trade_stats["total_trades"]),
        ending_equity=ending_equity,
        total_return=total_return,
    )


def _utc_timestamp(value: Any) -> datetime:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(timezone.utc)
    else:
        timestamp = timestamp.tz_convert(timezone.utc)
    return timestamp.to_pydatetime()
def _prepare_ohlcv(ohlcv: pd.DataFrame) -> pd.DataFrame:
    frame = ohlcv.copy()
    frame.index = pd.to_datetime(frame.index).normalize()
    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
    lower = {str(column).lower(): column for column in frame.columns}
    rename = {original: key for key, original in lower.items()}
    frame = frame.rename(columns=rename)
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"OHLCV missing required columns: {sorted(missing)}")
    return frame


def _sharpe(returns: pd.Series) -> float:
    if returns.empty:
        return 0.0
    std = float(returns.std(ddof=0))
    if std == 0.0 or not math.isfinite(std):
        return 0.0
    return float((returns.mean() / std) * math.sqrt(252))


def _sortino(returns: pd.Series) -> float:
    if returns.empty:
        return 0.0
    downside = returns[returns < 0]
    downside_std = float(downside.std(ddof=0)) if not downside.empty else 0.0
    if downside_std == 0.0 or not math.isfinite(downside_std):
        return 0.0
    return float((returns.mean() / downside_std) * math.sqrt(252))


def _annualized_return(equity_curve: pd.DataFrame, total_return: float) -> float:
    if equity_curve.empty or len(equity_curve) < 2:
        return total_return
    timestamps = pd.to_datetime(equity_curve["timestamp"])
    elapsed_days = max(1, int((timestamps.max() - timestamps.min()).days))
    years = elapsed_days / 365.25
    if years <= 0:
        return total_return
    return float((1.0 + total_return) ** (1.0 / years) - 1.0)