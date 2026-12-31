from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time as clock_time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv

from agent_schema import ExecutionOrder
from agents import LangGraphTradingPipeline, PortfolioSnapshot, PositionSnapshot
from analysis import compute_market_snapshot
from data.sqlite_cache import SQLiteCache
from data.yfinance_fetcher import fetch_fundamentals, get_ohlcv_cached
from backtesting import PositionExitConfig, PositionExitRecommendation, PositionManager

from .alpaca_client import AlpacaAPIError, AlpacaPaperClient, PAPER_TRADING_ENV_FLAG


@dataclass(frozen=True)
class PaperTradingConfig:
    """Runtime settings for Alpaca paper trading."""

    tickers: tuple[str, ...]
    sectors: Mapping[str, str] = field(default_factory=dict)
    cache_db: Path = Path("data/cache/market/algotrade.db")
    lookback_days: int = 120
    market_open_hour: int = 9
    market_open_minute: int = 35
    timezone: str = "America/New_York"
    include_fundamentals: bool = False
    atr_30d_average: float | None = None
    target_position_pct: float | None = None
    sleep_check_seconds: int = 60
    position_exit_config: PositionExitConfig = field(default_factory=PositionExitConfig)

    def normalized_tickers(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(ticker.strip().upper() for ticker in self.tickers if ticker.strip()))


@dataclass(frozen=True)
class PaperTradingResult:
    """One ticker's paper-trading decision and optional submitted order."""

    symbol: str
    bar_date: str
    final_action: str
    order_action: str
    submitted_order_id: str | None
    submitted_status: str | None
    error: str | None = None


class PaperTradingRunner:
    """Daily loop that runs the LangGraph pipeline and submits paper orders."""

    def __init__(
        self,
        client: AlpacaPaperClient,
        pipeline: LangGraphTradingPipeline,
        config: PaperTradingConfig,
        fundamentals_loader: Callable[[str], Mapping[str, Any]] | None = None,
    ) -> None:
        tickers = config.normalized_tickers()
        if not tickers:
            raise ValueError("PaperTradingConfig requires at least one ticker.")
        self.client = client
        self.pipeline = pipeline
        self.config = config
        self.position_manager = PositionManager(config.position_exit_config)
        self.fundamentals_loader = fundamentals_loader or _default_fundamentals_loader

    @classmethod
    def from_env(
        cls,
        pipeline: LangGraphTradingPipeline,
        config: PaperTradingConfig,
    ) -> PaperTradingRunner:
        load_dotenv(override=False)
        _require_enabled()
        return cls(AlpacaPaperClient.from_env(require_enabled=True), pipeline, config)

    def run_once(self, as_of_date: date | datetime | None = None) -> list[PaperTradingResult]:
        """Run one paper-trading cycle immediately for every configured ticker."""
        _require_enabled()
        cycle_date = _date_value(as_of_date or datetime.now(ZoneInfo(self.config.timezone)))
        account = self.client.get_account()
        positions = self.client.list_positions()
        portfolio_snapshot = _portfolio_snapshot_from_alpaca(account, positions)
        results: list[PaperTradingResult] = []

        for symbol in self.config.normalized_tickers():
            try:
                ohlcv = self._load_recent_ohlcv(symbol, cycle_date)
                snapshot = compute_market_snapshot(symbol, ohlcv)
                exit_recommendation = self.position_manager.evaluate(
                    symbol,
                    snapshot,
                    portfolio_snapshot,
                )
                if exit_recommendation.action != "HOLD":
                    order = _mechanical_exit_order(symbol, portfolio_snapshot, exit_recommendation)
                    submit = self.client.submit_order(symbol, order)
                    if submit.submitted and order.action == "SELL":
                        self.position_manager.confirm_reduction(
                            symbol,
                            exit_recommendation.trigger,
                        )
                    results.append(
                        PaperTradingResult(
                            symbol=symbol,
                            bar_date=pd.Timestamp(snapshot.timestamp).date().isoformat(),
                            final_action=order.action,
                            order_action=order.action,
                            submitted_order_id=submit.order_id,
                            submitted_status=submit.status,
                            error=None,
                        )
                    )
                    continue

                fundamentals = (
                    dict(self.fundamentals_loader(symbol))
                    if self.config.include_fundamentals
                    else {}
                )
                state = {
                    "symbol": symbol,
                    "bar_date": pd.Timestamp(snapshot.timestamp).date().isoformat(),
                    "market_snapshot": snapshot,
                    "fundamentals": fundamentals,
                    "earnings_records": [],
                    "portfolio_snapshot": portfolio_snapshot,
                    "symbol_sector": self.config.sectors.get(symbol, "UNKNOWN"),
                    "sector_by_symbol": dict(self.config.sectors),
                    "atr_30d_average": float(self.config.atr_30d_average or snapshot.indicators.atr_14),
                    "target_position_pct": self.config.target_position_pct,
                }
                final_state = self.pipeline.invoke(state)
                decision = final_state["decision"]
                submit = self.client.submit_order(symbol, decision.execution_order)
                results.append(
                    PaperTradingResult(
                        symbol=symbol,
                        bar_date=state["bar_date"],
                        final_action=decision.final_action,
                        order_action=decision.execution_order.action,
                        submitted_order_id=submit.order_id,
                        submitted_status=submit.status,
                        error=final_state.get("error"),
                    )
                )
            except Exception as exc:  # noqa: BLE001 - one ticker should not stop the whole cycle.
                results.append(
                    PaperTradingResult(
                        symbol=symbol,
                        bar_date=cycle_date.isoformat(),
                        final_action="HOLD",
                        order_action="HOLD",
                        submitted_order_id=None,
                        submitted_status=None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
        return results

    def run_forever(self) -> None:
        """Run the daily paper loop forever, waking at 9:35 AM ET by default."""
        _require_enabled()
        while True:
            wait_seconds = self.seconds_until_next_run()
            if wait_seconds > 0:
                time.sleep(min(wait_seconds, self.config.sleep_check_seconds))
                continue
            self.run_once()
            time.sleep(max(self.config.sleep_check_seconds, 60))

    def seconds_until_next_run(self, now: datetime | None = None) -> float:
        timezone = ZoneInfo(self.config.timezone)
        current = now.astimezone(timezone) if now else datetime.now(timezone)
        target = datetime.combine(
            current.date(),
            clock_time(self.config.market_open_hour, self.config.market_open_minute),
            tzinfo=timezone,
        )
        if current >= target:
            target = target + timedelta(days=1)
        return max(0.0, (target - current).total_seconds())

    def _load_recent_ohlcv(self, symbol: str, as_of_date: date) -> pd.DataFrame:
        start = (pd.Timestamp(as_of_date) - pd.Timedelta(days=self.config.lookback_days)).date().isoformat()
        end = (pd.Timestamp(as_of_date) + pd.Timedelta(days=1)).date().isoformat()
        cache = SQLiteCache(self.config.cache_db)
        frame = get_ohlcv_cached(symbol, start, end, cache=cache)
        if frame.empty:
            raise ValueError(f"No recent OHLCV data available for {symbol}.")
        return frame



def _mechanical_exit_order(
    symbol: str,
    portfolio_snapshot: PortfolioSnapshot,
    recommendation: PositionExitRecommendation,
) -> ExecutionOrder:
    symbol_key = symbol.strip().upper()
    position = portfolio_snapshot.positions.get(symbol_key)
    quantity = 0.0
    if position is not None:
        quantity = float(position.quantity) * float(recommendation.size_adjustment)
        if recommendation.action == "EXIT":
            quantity = float(position.quantity)
    if quantity <= 0.0:
        return ExecutionOrder(
            action="HOLD",
            quantity=0.0,
            order_type="market",
            limit_price=None,
            sizing_rationale="Mechanical exit triggered but no sellable Alpaca position was available.",
            timing_notes=recommendation.reason,
            simulation_mode=False,
        )
    return ExecutionOrder(
        action="SELL",
        quantity=quantity,
        order_type="market",
        limit_price=None,
        sizing_rationale=(
            f"Paper mechanical {recommendation.trigger} {recommendation.action.lower()} "
            f"uses size_adjustment={recommendation.size_adjustment:.1f}."
        ),
        timing_notes=recommendation.reason,
        simulation_mode=False,
    )

def _require_enabled() -> None:
    load_dotenv(override=False)
    if os.getenv(PAPER_TRADING_ENV_FLAG, "0") != "1":
        raise AlpacaAPIError(
            f"Set {PAPER_TRADING_ENV_FLAG}=1 before running Alpaca paper trading."
        )


def _portfolio_snapshot_from_alpaca(
    account: Mapping[str, Any],
    positions: list[Mapping[str, Any]],
) -> PortfolioSnapshot:
    position_map: dict[str, PositionSnapshot] = {}
    for raw in positions:
        symbol = str(raw.get("symbol", "")).strip().upper()
        if not symbol:
            continue
        quantity = _float_value(raw.get("qty"), 0.0)
        avg_cost = _float_value(raw.get("avg_entry_price"), 0.0)
        last_price = _float_value(
            raw.get("current_price"),
            _safe_divide(_float_value(raw.get("market_value"), 0.0), quantity),
        )
        position_map[symbol] = PositionSnapshot(
            symbol=symbol,
            quantity=quantity,
            avg_cost=avg_cost,
            last_price=last_price,
        )
    total_equity = _float_value(account.get("portfolio_value"), _float_value(account.get("equity"), 0.0))
    return PortfolioSnapshot(
        cash=_float_value(account.get("cash"), 0.0),
        total_equity=total_equity,
        drawdown_pct=0.0,
        positions=position_map,
        trade_stats={
            "total_trades": 0,
            "win_rate": 0.0,
            "average_win": 0.0,
            "average_loss": 0.0,
        },
    )


def _default_fundamentals_loader(symbol: str) -> Mapping[str, Any]:
    return fetch_fundamentals(symbol)


def _date_value(value: date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    return value


def _float_value(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0.0:
        return 0.0
    return numerator / denominator
