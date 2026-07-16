from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from agent_schema import AnalystSignal, ExecutionOrder, MacroRegime, MarketSnapshot, RiskDecision
from portfolio.tracker import Portfolio


@dataclass
class ExecutionConfig:
    """Backtest-first order construction settings."""

    risk_per_trade_pct: float = 0.02
    stop_atr_multiple: float = 1.5
    volatility_target_pct: float = 0.01
    kelly_fraction: float = 0.25
    min_kelly_trades: int = 30
    high_atr_pct: float = 0.03
    max_order_volume_pct: float = 0.01
    cash_buffer_pct: float = 0.02
    limit_atr_fraction: float = 0.25
    market_slippage_bps: float = 5.0
    urgent_timeframe_days: int = 3
    fast_move_return: float = 0.02
    high_volume_ratio: float = 1.5
    risk_off_size_multiplier: float = 0.5
    uncertain_size_multiplier: float = 0.75
    whole_shares: bool = True


class ExecutionAgent:
    """Deterministic execution agent for backtest order emission.

    The agent does not decide whether a trade is good and does not fill orders.
    It converts approved upstream decisions into executable simulated orders.
    """

    def __init__(self, config: ExecutionConfig | None = None) -> None:
        self.config = config or ExecutionConfig()
        _validate_config(self.config)

    def create_order(
        self,
        analyst_signal: AnalystSignal,
        risk_decision: RiskDecision,
        market_snapshot: MarketSnapshot,
        portfolio: Portfolio,
        macro_regime: MacroRegime,
        trade_stats: Mapping[str, int | float | None] | None = None,
        earnings_in_days: int | None = None,
    ) -> ExecutionOrder:
        """Build an order from approved upstream decisions."""
        if not risk_decision.approved or risk_decision.size_adjustment == 0.0:
            return _hold_order(
                "Risk Manager did not approve new executable risk.",
                risk_decision.reasoning,
            )
        if analyst_signal.signal == "HOLD":
            return _hold_order(
                "Analyst signal is HOLD, so there is nothing to execute.",
                "No execution attempted.",
            )
        if analyst_signal.signal == "SELL":
            return self._sell_order(
                risk_decision,
                market_snapshot,
                portfolio,
            )
        return self._buy_order(
            analyst_signal,
            risk_decision,
            market_snapshot,
            portfolio,
            macro_regime,
            trade_stats or portfolio.get_trade_stats(),
            earnings_in_days,
        )

    def estimate_buy_position_pct(
        self,
        analyst_signal: AnalystSignal,
        market_snapshot: MarketSnapshot,
        portfolio: Portfolio,
        macro_regime: MacroRegime,
        trade_stats: Mapping[str, int | float | None] | None = None,
    ) -> float:
        """Estimate post-BUY symbol exposure before Risk Manager adjustments."""
        if analyst_signal.signal != "BUY":
            return _current_position_pct(market_snapshot.symbol, portfolio)
        equity = _positive_float(portfolio.get_total_value(), "portfolio total value")
        price = _positive_float(market_snapshot.close, "market_snapshot.close")
        base_quantity, _, _ = self._select_base_quantity(
            analyst_signal,
            market_snapshot,
            equity,
            trade_stats or portfolio.get_trade_stats(),
            macro_regime,
        )
        macro_multiplier = self._macro_size_multiplier(macro_regime)
        proposed_quantity = base_quantity * macro_multiplier
        cash_cap_quantity = portfolio.get_cash() * (1.0 - self.config.cash_buffer_pct)
        cash_cap_quantity = cash_cap_quantity / price
        liquidity_cap_quantity = market_snapshot.volume * self.config.max_order_volume_pct
        proposed_quantity = min(proposed_quantity, cash_cap_quantity, liquidity_cap_quantity)
        current_position = portfolio.positions.get(market_snapshot.symbol.strip().upper())
        current_notional = current_position.market_value() if current_position is not None else 0.0
        proposed_notional = current_notional + max(0.0, proposed_quantity) * price
        return max(0.0, proposed_notional / equity)

    def estimate_slippage_bps(
        self,
        order_type: str,
        market_snapshot: MarketSnapshot,
    ) -> float:
        """Estimate slippage for order construction without simulating fills."""
        if order_type == "limit":
            return 0.0
        if order_type != "market":
            raise ValueError("order_type must be 'market' or 'limit'.")
        volume_penalty = max(0.0, market_snapshot.indicators.volume_ratio - 1.0)
        volatility_penalty = max(
            0.0,
            market_snapshot.indicators.atr_14 / market_snapshot.close,
        ) * 100.0
        return self.config.market_slippage_bps + volume_penalty + volatility_penalty

    def _buy_order(
        self,
        analyst_signal: AnalystSignal,
        risk_decision: RiskDecision,
        market_snapshot: MarketSnapshot,
        portfolio: Portfolio,
        macro_regime: MacroRegime,
        trade_stats: Mapping[str, int | float | None],
        earnings_in_days: int | None,
    ) -> ExecutionOrder:
        price = _positive_float(market_snapshot.close, "market_snapshot.close")
        atr = _positive_float(
            market_snapshot.indicators.atr_14,
            "market_snapshot.indicators.atr_14",
        )
        equity = _positive_float(portfolio.get_total_value(), "portfolio total value")
        base_quantity, sizing_model, model_note = self._select_base_quantity(
            analyst_signal,
            market_snapshot,
            equity,
            trade_stats,
            macro_regime,
        )
        macro_multiplier = self._macro_size_multiplier(macro_regime)
        adjusted_quantity = (
            base_quantity * float(risk_decision.size_adjustment) * macro_multiplier
        )
        order_type, limit_price, timing_notes = self._select_order_type(
            analyst_signal,
            market_snapshot,
            macro_regime,
            earnings_in_days,
        )
        slippage_bps = self.estimate_slippage_bps(order_type, market_snapshot)
        price_for_cash = limit_price if limit_price is not None else price
        if order_type == "market":
            price_for_cash = price_for_cash * (1.0 + slippage_bps / 10_000.0)
        cash_cap_quantity = portfolio.get_cash() * (1.0 - self.config.cash_buffer_pct)
        cash_cap_quantity = cash_cap_quantity / price_for_cash
        liquidity_cap_quantity = market_snapshot.volume * self.config.max_order_volume_pct
        final_quantity = min(
            adjusted_quantity,
            cash_cap_quantity,
            liquidity_cap_quantity,
        )
        final_quantity = self._normalize_quantity(final_quantity)

        if final_quantity <= 0.0:
            return _hold_order(
                "Computed BUY quantity is zero after cash, liquidity, and risk caps.",
                timing_notes,
            )

        cap_notes = []
        if final_quantity < adjusted_quantity:
            cap_notes.append("cash or liquidity cap reduced the order")
        sizing_rationale = (
            f"{sizing_model} sizing selected: {model_note}. "
            f"Risk Manager multiplier={risk_decision.size_adjustment:.1f}; "
            f"macro multiplier={macro_multiplier:.2f}; "
            f"stop distance={self.config.stop_atr_multiple:.2f} ATR ({atr:.2f})."
        )
        if cap_notes:
            sizing_rationale = f"{sizing_rationale} {'; '.join(cap_notes)}."
        timing_notes = f"{timing_notes} Estimated slippage={slippage_bps:.2f} bps."

        return ExecutionOrder(
            action="BUY",
            quantity=final_quantity,
            order_type=order_type,
            limit_price=limit_price,
            sizing_rationale=sizing_rationale,
            timing_notes=timing_notes,
            simulation_mode=True,
        )

    def _sell_order(
        self,
        risk_decision: RiskDecision,
        market_snapshot: MarketSnapshot,
        portfolio: Portfolio,
    ) -> ExecutionOrder:
        position = portfolio.positions.get(market_snapshot.symbol.strip().upper())
        if position is None:
            return _hold_order(
                f"No open {market_snapshot.symbol} position exists to sell.",
                "No execution attempted.",
            )
        quantity = position.quantity * float(risk_decision.size_adjustment)
        quantity = self._normalize_quantity(quantity)
        if quantity <= 0.0:
            return _hold_order(
                "Computed SELL quantity is zero after Risk Manager adjustment.",
                "No execution attempted.",
            )
        slippage_bps = self.estimate_slippage_bps("market", market_snapshot)
        return ExecutionOrder(
            action="SELL",
            quantity=quantity,
            order_type="market",
            limit_price=None,
            sizing_rationale=(
                "SELL uses existing position quantity multiplied by Risk Manager "
                f"recommendation {risk_decision.size_adjustment:.1f}; no new "
                "directional thesis is generated by execution."
            ),
            timing_notes=(
                "Market sell selected for exit because execution should reduce "
                f"risk rather than wait for price improvement. Estimated slippage={slippage_bps:.2f} bps."
            ),
            simulation_mode=True,
        )

    def _select_base_quantity(
        self,
        analyst_signal: AnalystSignal,
        market_snapshot: MarketSnapshot,
        equity: float,
        trade_stats: Mapping[str, int | float | None],
        macro_regime: MacroRegime,
    ) -> tuple[float, str, str]:
        kelly_quantity = self._kelly_quantity(equity, market_snapshot.close, trade_stats)
        atr_pct = market_snapshot.indicators.atr_14 / market_snapshot.close
        if (
            kelly_quantity is not None
            and analyst_signal.confidence >= 0.80
            and macro_regime.regime != "RISK_OFF"
        ):
            return (
                kelly_quantity,
                "fractional_kelly",
                "historical trade stats are mature enough for fractional Kelly",
            )
        if atr_pct >= self.config.high_atr_pct:
            return (
                self._volatility_scaled_quantity(equity, market_snapshot.indicators.atr_14),
                "volatility_scaled",
                f"ATR is {atr_pct:.2%} of price, so size is scaled by volatility",
            )
        return (
            self._fixed_fraction_quantity(equity, market_snapshot.indicators.atr_14),
            "fixed_fraction",
            "Kelly stats are unavailable or unsuitable, so fixed risk is used",
        )

    def _fixed_fraction_quantity(self, equity: float, atr: float) -> float:
        risk_budget = equity * self.config.risk_per_trade_pct
        stop_distance = atr * self.config.stop_atr_multiple
        return risk_budget / stop_distance

    def _volatility_scaled_quantity(self, equity: float, atr: float) -> float:
        target_daily_risk = equity * self.config.volatility_target_pct
        return target_daily_risk / atr

    def _kelly_quantity(
        self,
        equity: float,
        price: float,
        trade_stats: Mapping[str, int | float | None],
    ) -> float | None:
        total_trades = int(trade_stats.get("total_trades") or 0)
        if total_trades < self.config.min_kelly_trades:
            return None
        win_rate = float(trade_stats.get("win_rate") or 0.0)
        average_win = float(trade_stats.get("average_win") or 0.0)
        average_loss = abs(float(trade_stats.get("average_loss") or 0.0))
        if win_rate <= 0.0 or average_win <= 0.0 or average_loss <= 0.0:
            return None
        payoff_ratio = average_win / average_loss
        loss_rate = 1.0 - win_rate
        kelly_fraction = ((payoff_ratio * win_rate) - loss_rate) / payoff_ratio
        if kelly_fraction <= 0.0:
            return None
        notional = equity * kelly_fraction * self.config.kelly_fraction
        return notional / price

    def _macro_size_multiplier(self, macro_regime: MacroRegime) -> float:
        if macro_regime.regime == "RISK_OFF":
            return self.config.risk_off_size_multiplier
        if macro_regime.regime == "UNCERTAIN":
            return self.config.uncertain_size_multiplier
        return 1.0

    def _select_order_type(
        self,
        analyst_signal: AnalystSignal,
        market_snapshot: MarketSnapshot,
        macro_regime: MacroRegime,
        earnings_in_days: int | None,
    ) -> tuple[str, float | None, str]:
        urgent = analyst_signal.timeframe_days <= self.config.urgent_timeframe_days
        if earnings_in_days is not None and 0 <= earnings_in_days <= 2:
            urgent = True
        if urgent:
            return (
                "market",
                None,
                "Market order selected because catalyst timing is urgent.",
            )

        atr = market_snapshot.indicators.atr_14
        limit_price = max(0.01, market_snapshot.close - self.config.limit_atr_fraction * atr)
        chasing_move = (
            market_snapshot.return_1d >= self.config.fast_move_return
            or (
                market_snapshot.return_1d > 0.0
                and market_snapshot.indicators.volume_ratio >= self.config.high_volume_ratio
            )
        )
        if chasing_move:
            return (
                "limit",
                limit_price,
                "Limit order selected to avoid chasing a fast upward move.",
            )
        if macro_regime.regime == "RISK_OFF":
            return (
                "limit",
                limit_price,
                "Limit order selected for price discipline in a RISK_OFF regime.",
            )
        return (
            "limit",
            limit_price,
            "Limit order selected because the thesis has time and price discipline matters.",
        )

    def _normalize_quantity(self, quantity: float) -> float:
        if not math.isfinite(quantity) or quantity <= 0.0:
            return 0.0
        if self.config.whole_shares:
            return float(math.floor(quantity))
        return float(quantity)



def _current_position_pct(symbol: str, portfolio: Portfolio) -> float:
    equity = portfolio.get_total_value()
    if equity <= 0.0:
        return 0.0
    position = portfolio.positions.get(symbol.strip().upper())
    if position is None:
        return 0.0
    return max(0.0, position.market_value() / equity)


def _hold_order(sizing_rationale: str, timing_notes: str) -> ExecutionOrder:
    return ExecutionOrder(
        action="HOLD",
        quantity=0.0,
        order_type="market",
        limit_price=None,
        sizing_rationale=sizing_rationale,
        timing_notes=timing_notes,
        simulation_mode=True,
    )


def _validate_config(config: ExecutionConfig) -> None:
    _positive_float(config.risk_per_trade_pct, "risk_per_trade_pct")
    _positive_float(config.stop_atr_multiple, "stop_atr_multiple")
    _positive_float(config.volatility_target_pct, "volatility_target_pct")
    _positive_float(config.kelly_fraction, "kelly_fraction")
    _positive_float(config.high_atr_pct, "high_atr_pct")
    _positive_float(config.max_order_volume_pct, "max_order_volume_pct")
    _non_negative_float(config.cash_buffer_pct, "cash_buffer_pct")
    _non_negative_float(config.limit_atr_fraction, "limit_atr_fraction")
    _non_negative_float(config.market_slippage_bps, "market_slippage_bps")
    _positive_float(config.risk_off_size_multiplier, "risk_off_size_multiplier")
    _positive_float(config.uncertain_size_multiplier, "uncertain_size_multiplier")
    if config.min_kelly_trades < 1:
        raise ValueError("min_kelly_trades must be at least 1.")
    if config.urgent_timeframe_days < 1:
        raise ValueError("urgent_timeframe_days must be at least 1.")
    if config.cash_buffer_pct >= 1.0:
        raise ValueError("cash_buffer_pct must be less than 1.0.")


def _positive_float(value: object, field_name: str) -> float:
    normalized = float(value)
    if math.isnan(normalized) or math.isinf(normalized) or normalized <= 0.0:
        raise ValueError(f"{field_name} must be a positive finite number.")
    return normalized


def _non_negative_float(value: object, field_name: str) -> float:
    normalized = float(value)
    if math.isnan(normalized) or math.isinf(normalized) or normalized < 0.0:
        raise ValueError(f"{field_name} must be a non-negative finite number.")
    return normalized
