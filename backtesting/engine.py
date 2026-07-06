from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from agent_schema import ExecutionOrder
from agents import LangGraphTradingPipeline, OrchestratorDecision, PortfolioSnapshot
from analysis import compute_market_snapshots
from portfolio.tracker import Portfolio, Trade

from .fill_simulator import BacktestFill, simulate_order_fill
from .position_manager import PositionExitConfig, PositionExitRecommendation, PositionManager


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for one historical simulation run."""

    starting_cash: float = 100_000.0
    market_slippage_bps: float = 5.0
    commission_per_trade: float = 0.0
    minimum_history: int = 50
    target_position_pct: float | None = None
    position_exit_config: PositionExitConfig = field(default_factory=PositionExitConfig)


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
        self.position_manager = PositionManager(self.config.position_exit_config)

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
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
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
        snapshot_dates = [pd.Timestamp(s.timestamp).normalize() for s in snapshots]
        portfolio = Portfolio(self.config.starting_cash)
        if snapshot_dates:
            _reset_portfolio_clock(portfolio, snapshot_dates[0])
        events: list[BacktestEvent] = []
        decisions: list[dict[str, Any]] = []

        snapshot_dates = [pd.Timestamp(s.timestamp).normalize() for s in snapshots]
        total_bars = max(0, len(snapshot_dates) - 1)
        _emit_progress(
            progress_callback,
            {
                "event": "backtest_started",
                "symbol": symbol.strip().upper(),
                "bars": total_bars,
                "first_bar": snapshot_dates[0].date().isoformat() if snapshot_dates else None,
                "last_bar": snapshot_dates[-1].date().isoformat() if snapshot_dates else None,
            },
        )
        for index, (bar_date, next_date) in enumerate(zip(snapshot_dates[:-1], snapshot_dates[1:]), start=1):
            snapshot = snapshot_by_date[bar_date] #retrieves all features for current day
            next_bar = ohlcv_by_date.loc[next_date] 
            portfolio.update_market_prices(
                {snapshot.symbol: snapshot.close},
                timestamp=_utc_timestamp(snapshot.timestamp),
            ) #updating portfolio with current day close price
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

            _emit_progress(
                progress_callback,
                {
                    "event": "bar_started",
                    "symbol": snapshot.symbol,
                    "bar_index": index,
                    "total_bars": total_bars,
                    "bar_date": bar_date.date().isoformat(),
                    "next_fill_date": next_date.date().isoformat(),
                    "close": float(snapshot.close),
                    "cash": float(portfolio.get_cash()),
                    "equity": float(portfolio.get_total_value()),
                    "positions": len(portfolio.positions),
                },
            )
            try:
                exit_recommendation = self.position_manager.evaluate(
                    snapshot.symbol,
                    snapshot,
                    portfolio,
                )
                if exit_recommendation.action != "HOLD":
                    decision = _mechanical_exit_decision(
                        snapshot,
                        exit_recommendation,
                        portfolio,
                    )
                    final_state = {"decision": decision, "mechanical_exit": exit_recommendation}
                    _log_engine_decision(
                        self.pipeline,
                        bar_date.date().isoformat(),
                        snapshot.symbol,
                        decision,
                    )
                else:
                    final_state = self.pipeline.invoke(state)
                    decision = final_state["decision"]
                order = decision.execution_order
                fill = simulate_order_fill(
                    order,
                    next_bar,
                    market_slippage_bps=self.config.market_slippage_bps,
                ) #simulates trade based on order and next bar OHLCV data
                trade, fill_reason = self._apply_fill(
                    portfolio,
                    snapshot.symbol,
                    fill,
                    _utc_timestamp(next_date),
                    bar_date.date().isoformat(),
                ) #updates account balance and positions based on simulated fill
                if trade is not None and order.action == "BUY":
                    self.position_manager.register_entry(
                        snapshot.symbol,
                        next_date.date().isoformat(),
                        float(trade.price),
                        float(snapshot.indicators.atr_14),
                    )
                    self.pipeline.register_open_position_context(
                        snapshot.symbol,
                        next_date.date().isoformat(),
                        float(trade.price),
                        decision.analyst_signal,
                    )
                if order.action in {"BUY", "SELL"} and trade is None: #failure to fill the order, discard prediction from pipeline
                    self.pipeline.discard_prediction(
                        snapshot.symbol,
                        bar_date.date().isoformat(),
                        reason=fill_reason,
                    )
                event_error = final_state.get("error")
            except Exception as exc:  # noqa: BLE001 - a bad bar must not abort the backtest.
                final_state = {"error": f"{type(exc).__name__}: {exc}"}
                decision = _pipeline_error_decision(final_state["error"])
                order = decision.execution_order
                fill = BacktestFill(False, "HOLD", 0.0, None, "Pipeline error; no order submitted.")
                trade = None
                fill_reason = fill.reason
                event_error = final_state["error"]
            snapshot_log_date = (
                next_date.date().isoformat()
                if fill.filled and trade is not None
                else bar_date.date().isoformat()
            )
            _log_post_fill_portfolio_snapshot(
                self.pipeline,
                snapshot_log_date,
                portfolio,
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
                error=event_error,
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
            _emit_progress(
                progress_callback,
                {
                    "event": "bar_finished",
                    "symbol": snapshot.symbol,
                    "bar_index": index,
                    "total_bars": total_bars,
                    "bar_date": event.bar_date,
                    "final_action": event.final_action,
                    "order_action": event.action,
                    "filled": event.filled,
                    "fill_price": event.fill_price,
                    "fill_reason": event.fill_reason,
                    "weighted_score": event.weighted_score,
                    "cash": float(portfolio.get_cash()),
                    "equity": float(portfolio.get_total_value()),
                    "positions": len(portfolio.positions),
                    "error": event.error,
                },
            )

        equity_curve = portfolio.get_equity_curve()
        metrics = compute_backtest_metrics(portfolio)
        _emit_progress(
            progress_callback,
            {
                "event": "backtest_finished",
                "symbol": symbol.strip().upper(),
                "bars": total_bars,
                "ending_equity": metrics.ending_equity,
                "total_return": metrics.total_return,
                "sharpe": metrics.sharpe,
                "max_drawdown": metrics.max_drawdown,
                "trades": metrics.total_trades,
            },
        )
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
                ) #reduces cash, creates position, records trade, updates holdings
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
                self.position_manager.clear_position(symbol)
                self.pipeline.clear_open_position_context(symbol)
            return trade, fill.reason
        except ValueError as exc:
            return None, f"Fill rejected by portfolio: {exc}"


def _log_post_fill_portfolio_snapshot(
    pipeline: Any,
    bar_date: str,
    portfolio: Portfolio,
) -> None:
    orchestrator = getattr(pipeline, "orchestrator", None)
    logger = getattr(orchestrator, "logger", None)
    if logger is None:
        return
    logger.log_portfolio(bar_date, portfolio)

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


def _reset_portfolio_clock(portfolio: Portfolio, timestamp: Any) -> None:
    portfolio.equity_curve.clear()
    portfolio.peak_equity = portfolio.get_total_value()
    portfolio.current_drawdown = 0.0
    portfolio.update_market_prices({}, timestamp=_utc_timestamp(timestamp))


def _mechanical_exit_decision(
    snapshot: Any,
    recommendation: PositionExitRecommendation,
    portfolio: Portfolio,
) -> OrchestratorDecision:
    from agent_schema import AnalystEvidence, AnalystSignal, MacroRegime, RiskDecision

    symbol_key = snapshot.symbol.strip().upper()
    position = portfolio.positions.get(symbol_key)
    quantity = 0.0
    if position is not None:
        quantity = float(math.floor(position.quantity * recommendation.size_adjustment))
        if quantity <= 0.0 and recommendation.action == "EXIT":
            quantity = float(position.quantity)
    if quantity <= 0.0:
        order = ExecutionOrder(
            action="HOLD",
            quantity=0.0,
            order_type="market",
            limit_price=None,
            sizing_rationale="Mechanical exit triggered but no sellable quantity was available.",
            timing_notes=recommendation.reason,
            simulation_mode=True,
        )
        approved = False
        veto_reason = "No sellable quantity was available."
        size_adjustment = 0.0
        final_action = "HOLD"
        weighted_score = 0.0
    else:
        order = ExecutionOrder(
            action="SELL",
            quantity=quantity,
            order_type="market",
            limit_price=None,
            sizing_rationale=(
                f"Mechanical {recommendation.trigger} {recommendation.action.lower()} "
                f"uses size_adjustment={recommendation.size_adjustment:.1f}."
            ),
            timing_notes=recommendation.reason,
            simulation_mode=True,
        )
        approved = True
        veto_reason = None
        size_adjustment = recommendation.size_adjustment
        final_action = "SELL"
        weighted_score = -1.0 if recommendation.action == "EXIT" else -0.5

    macro = MacroRegime(
        as_of_date=pd.Timestamp(snapshot.timestamp).date(),
        regime="UNCERTAIN",
        confidence=0.0,
        cycle_stage="contraction",
        fed_stance="neutral",
        analyst_buy_threshold=1.0,
        warning_count=0,
        warning_signals=[],
        supportive_signals=[],
        metrics={},
        reasoning="Mechanical position-management exit bypassed macro classification for this bar.",
        sectors_to_favor=[],
        sectors_to_avoid=[],
    )
    analyst = AnalystSignal(
        signal="SELL" if final_action == "SELL" else "HOLD",
        confidence=1.0 if final_action == "SELL" else 0.0,
        thesis=f"Mechanical position manager triggered {recommendation.trigger}: {recommendation.reason}",
        catalyst=f"Deterministic {recommendation.trigger} rule fired.",
        invalidation_condition="Mechanical exit rules are evaluated before discretionary thesis review.",
        timeframe_days=1,
        supporting_evidence=[
            AnalystEvidence(
                category="technical",
                observation=recommendation.reason,
                implication="Reduce or close the position without an LLM call.",
            )
        ],
    )
    risk = RiskDecision(
        approved=approved,
        size_adjustment=size_adjustment,
        reasoning=(
            "Mechanical exit reduces existing exposure and does not add new risk."
            if approved
            else "Mechanical exit could not be executed."
        ),
        stress_scenario="Opportunity cost if the position rebounds after the mechanical exit.",
        veto_reason=veto_reason,
    )
    return OrchestratorDecision(
        final_action=final_action,
        weighted_score=weighted_score,
        macro_regime=macro,
        analyst_signal=analyst,
        risk_decision=risk,
        execution_order=order,
        agent_weights={},
        signal_values={"position_manager": weighted_score},
        reasoning_chain={
            "mechanical_exit": {
                "action": recommendation.action,
                "trigger": recommendation.trigger,
                "size_adjustment": recommendation.size_adjustment,
                "reason": recommendation.reason,
                "entry_price": recommendation.entry_price,
                "current_price": recommendation.current_price,
                "peak_price": recommendation.peak_price,
                "days_held": recommendation.days_held,
            },
            "pipeline_bypassed": True,
        },
    )


def _log_engine_decision(
    pipeline: Any,
    bar_date: str,
    symbol: str,
    decision: OrchestratorDecision,
) -> None:
    orchestrator = getattr(pipeline, "orchestrator", None)
    if orchestrator is not None and callable(getattr(orchestrator, "_log_decision", None)):
        orchestrator._log_decision(bar_date, symbol, decision)

def _pipeline_error_decision(error: str) -> OrchestratorDecision: #if system fails to produce a usable decision, return a fallback decision with HOLD action and 0 confidence
    from agent_schema import AnalystEvidence, AnalystSignal, MacroRegime, RiskDecision

    macro = MacroRegime(
        as_of_date="1970-01-01",
        regime="UNCERTAIN",
        confidence=0.0,
        cycle_stage="contraction",
        fed_stance="neutral",
        analyst_buy_threshold=1.0,
        warning_count=1,
        warning_signals=[error],
        supportive_signals=[],
        metrics={},
        reasoning=f"Backtest fallback because {error}",
        sectors_to_favor=[],
        sectors_to_avoid=[],
    )
    analyst = AnalystSignal(
        signal="HOLD",
        confidence=0.0,
        thesis=f"Backtest fallback HOLD because {error}",
        catalyst="Pipeline failed before a usable decision was produced.",
        invalidation_condition="Retry once the pipeline error is resolved.",
        timeframe_days=1,
        supporting_evidence=[
            AnalystEvidence(category="macro", observation=error, implication="No trade emitted.")
        ],
    )
    risk = RiskDecision(
        approved=False,
        size_adjustment=0.0,
        reasoning=f"Pipeline error fallback veto: {error}",
        stress_scenario="No new exposure added.",
        veto_reason=error,
    )
    order = ExecutionOrder(
        action="HOLD",
        quantity=0.0,
        order_type="market",
        limit_price=None,
        sizing_rationale="Pipeline error fallback.",
        timing_notes="No order submitted because the pipeline raised.",
        simulation_mode=True,
    )
    return OrchestratorDecision(
        final_action="HOLD",
        weighted_score=0.0,
        macro_regime=macro,
        analyst_signal=analyst,
        risk_decision=risk,
        execution_order=order,
        agent_weights={},
        signal_values={},
        reasoning_chain={"error": error, "failed_node": "backtest_pipeline"},
    )


def _utc_timestamp(value: Any) -> datetime:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(timezone.utc)
    else:
        timestamp = timestamp.tz_convert(timezone.utc)
    return timestamp.to_pydatetime()
def _emit_progress(
    progress_callback: Callable[[Mapping[str, Any]], None] | None,
    payload: Mapping[str, Any],
) -> None:
    if progress_callback is None:
        return
    progress_callback(payload)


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




