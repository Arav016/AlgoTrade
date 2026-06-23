from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import pandas as pd
from pydantic import BaseModel

from agent_schema import AnalystSignal, MacroRegime, MarketSnapshot, RiskDecision
from portfolio.tracker import Portfolio

from .base_agent import BaseAgent
from .prompts import RISK_MANAGER_SYSTEM_PROMPT


@dataclass(frozen=True)
class RiskLimits:
    """Non-negotiable risk limits enforced before the LLM is called."""

    max_position_pct: float = 0.15
    max_drawdown_pct: float = 0.08
    max_sector_exposure_pct: float = 0.70
    max_volatility_ratio: float = 1.5
    earnings_blackout_days: int = 5


class RiskManagerAgent(BaseAgent[RiskDecision]):
    """Portfolio-aware risk manager with hard Python vetoes and LLM judgment."""

    def __init__(
        self,
        model: str | None = None,
        client: Any | None = None,
        limits: RiskLimits | None = None,
    ) -> None:
        super().__init__(
            output_model=RiskDecision,
            system_prompt=RISK_MANAGER_SYSTEM_PROMPT,
            model=model,
            client=client,
        )
        self.limits = limits or RiskLimits()
        _validate_limits(self.limits)

    def assess_trade(
        self,
        analyst_signal: AnalystSignal,
        market_snapshot: MarketSnapshot,
        portfolio: Portfolio,
        macro_regime: MacroRegime,
        target_position_pct: float,
        symbol_sector: str,
        sector_by_symbol: Mapping[str, str],
        atr_30d_average: float,
        earnings_in_days: int | None = None,
    ) -> RiskDecision:
        """Return a risk recommendation for a proposed BUY target allocation.

        target_position_pct is the proposed final position weight after the
        trade, expressed as a decimal fraction of portfolio equity. The returned
        size_adjustment is only a recommendation for the Execution Agent.
        """
        if analyst_signal.signal != "BUY":
            return _veto(
                f"Analyst signal is {analyst_signal.signal}; no BUY risk to approve.",
                "No new long exposure is added.",
            )

        hard_veto = self._check_hard_rules(
            market_snapshot,
            portfolio,
            target_position_pct,
            symbol_sector,
            sector_by_symbol,
            atr_30d_average,
            earnings_in_days,
        )
        if hard_veto is not None:
            return hard_veto

        context = self.build_context(
            analyst_signal,
            market_snapshot,
            portfolio,
            macro_regime,
            target_position_pct,
            symbol_sector,
            sector_by_symbol,
            atr_30d_average,
            earnings_in_days,
        )
        decision = self.run(context)
        if decision.approved and decision.veto_reason:
            return decision.model_copy(update={"veto_reason": None})
        return decision

    def build_context(
        self,
        analyst_signal: AnalystSignal,
        market_snapshot: MarketSnapshot,
        portfolio: Portfolio,
        macro_regime: MacroRegime,
        target_position_pct: float,
        symbol_sector: str,
        sector_by_symbol: Mapping[str, str],
        atr_30d_average: float,
        earnings_in_days: int | None = None,
    ) -> str:
        """Build a deterministic JSON context for the LLM judgment layer."""
        portfolio_state = self._portfolio_state(
            market_snapshot,
            portfolio,
            target_position_pct,
            symbol_sector,
            sector_by_symbol,
            atr_30d_average,
        )
        payload = {
            "task": "Evaluate whether the proposed BUY is safe to take.",
            "analyst_signal": analyst_signal.model_dump(mode="json"),
            "market_snapshot": market_snapshot.model_dump(mode="json"),
            "portfolio_state": portfolio_state,
            "macro_regime": macro_regime.model_dump(mode="json"),
            "earnings_timing": {
                "earnings_in_days": earnings_in_days,
                "blackout_days": self.limits.earnings_blackout_days,
                "hard_veto_applies": _earnings_blackout_applies(
                    earnings_in_days,
                    self.limits.earnings_blackout_days,
                ),
            },
            "hard_limits": {
                "max_position_pct": self.limits.max_position_pct,
                "max_drawdown_pct": self.limits.max_drawdown_pct,
                "max_sector_exposure_pct": self.limits.max_sector_exposure_pct,
                "max_volatility_ratio": self.limits.max_volatility_ratio,
                "earnings_blackout_days": self.limits.earnings_blackout_days,
            },
            "execution_boundary": (
                "Risk Manager recommends size_adjustment only; Execution Agent "
                "determines actual share quantity and order pricing."
            ),
        }
        return json.dumps(
            _to_jsonable(payload),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )

    def _check_hard_rules(
        self,
        market_snapshot: MarketSnapshot,
        portfolio: Portfolio,
        target_position_pct: float,
        symbol_sector: str,
        sector_by_symbol: Mapping[str, str],
        atr_30d_average: float,
        earnings_in_days: int | None = None,
    ) -> RiskDecision | None:
        state = self._portfolio_state(
            market_snapshot,
            portfolio,
            target_position_pct,
            symbol_sector,
            sector_by_symbol,
            atr_30d_average,
        )
        missing_sector_symbols = state["missing_sector_symbols"]
        if missing_sector_symbols:
            return _veto(
                (
                    "Missing sector metadata for existing position(s): "
                    f"{', '.join(missing_sector_symbols)}."
                ),
                "Correlated exposure cannot be audited without sector metadata.",
            )

        position_pct = state["post_trade_position_pct"]
        if position_pct > self.limits.max_position_pct:
            return _veto(
                (
                    f"Proposed {market_snapshot.symbol} position is "
                    f"{position_pct:.1%}, above the "
                    f"{self.limits.max_position_pct:.1%} position limit."
                ),
                "Single-name concentration would exceed the hard portfolio limit.",
            )

        drawdown = state["drawdown_pct"]
        if drawdown > self.limits.max_drawdown_pct:
            return _veto(
                (
                    f"Portfolio drawdown is {drawdown:.1%}, above the "
                    f"{self.limits.max_drawdown_pct:.1%} drawdown limit."
                ),
                "Drawdown budget is exhausted, so new risk cannot be added.",
            )

        sector_exposure = state["post_trade_sector_exposure_pct"]
        if sector_exposure > self.limits.max_sector_exposure_pct:
            return _veto(
                (
                    f"Post-trade {symbol_sector} exposure would be "
                    f"{sector_exposure:.1%}, above the "
                    f"{self.limits.max_sector_exposure_pct:.1%} sector limit."
                ),
                "Correlated sector exposure would exceed the hard portfolio limit.",
            )

        volatility_ratio = state["volatility_ratio"]
        if volatility_ratio > self.limits.max_volatility_ratio:
            return _veto(
                (
                    f"Current ATR is {volatility_ratio:.2f}x the 30-day average, "
                    f"above the {self.limits.max_volatility_ratio:.2f}x limit."
                ),
                "Elevated volatility makes technical stops and sizing unreliable.",
            )

        if _earnings_blackout_applies(
            earnings_in_days,
            self.limits.earnings_blackout_days,
        ):
            return _veto(
                (
                    f"Earnings are in {earnings_in_days} day(s), inside the "
                    f"{self.limits.earnings_blackout_days}-day earnings blackout."
                ),
                "Binary earnings risk is too close for a new entry.",
            )

        return None

    def _portfolio_state(
        self,
        market_snapshot: MarketSnapshot,
        portfolio: Portfolio,
        target_position_pct: float,
        symbol_sector: str,
        sector_by_symbol: Mapping[str, str],
        atr_30d_average: float,
    ) -> dict[str, Any]:
        symbol_key = _normalize_key(market_snapshot.symbol)
        sector = _normalize_sector(symbol_sector)
        target_pct = _validated_pct(target_position_pct, "target_position_pct")
        atr_average = _positive_float(atr_30d_average, "atr_30d_average")
        current_atr = _positive_float(
            market_snapshot.indicators.atr_14,
            "market_snapshot.indicators.atr_14",
        )
        equity = portfolio.get_total_value()
        if equity <= 0:
            raise ValueError("portfolio total value must be positive.")

        positions = []
        missing_sector_symbols = []
        current_symbol_pct = 0.0
        current_sector_exposure = 0.0
        normalized_sectors = {
            _normalize_key(symbol): _normalize_sector(sector_name)
            for symbol, sector_name in sector_by_symbol.items()
        }

        for position_symbol, position in portfolio.positions.items():
            position_key = _normalize_key(position_symbol)
            position_pct = position.market_value() / equity
            position_sector = normalized_sectors.get(position_key, "UNKNOWN")
            if position_sector == "UNKNOWN":
                missing_sector_symbols.append(position_key)
            if position_key == symbol_key:
                current_symbol_pct = position_pct
            if position_sector == sector:
                current_sector_exposure += position_pct
            positions.append(
                {
                    "symbol": position_key,
                    "quantity": position.quantity,
                    "avg_cost": position.avg_cost,
                    "last_price": position.last_price,
                    "market_value": position.market_value(),
                    "position_pct": position_pct,
                    "sector": position_sector,
                }
            )

        post_trade_position_pct = max(current_symbol_pct, target_pct)
        post_trade_sector_exposure = (
            current_sector_exposure - current_symbol_pct + post_trade_position_pct
        )
        post_trade_sector_exposure = max(0.0, post_trade_sector_exposure)

        return {
            "cash": portfolio.get_cash(),
            "market_value": portfolio.market_value(),
            "total_equity": equity,
            "drawdown_pct": portfolio.get_drawdown(),
            "symbol": symbol_key,
            "symbol_sector": sector,
            "current_position_pct": current_symbol_pct,
            "target_position_pct": target_pct,
            "post_trade_position_pct": post_trade_position_pct,
            "current_sector_exposure_pct": current_sector_exposure,
            "post_trade_sector_exposure_pct": post_trade_sector_exposure,
            "current_atr": current_atr,
            "atr_30d_average": atr_average,
            "volatility_ratio": current_atr / atr_average,
            "missing_sector_symbols": missing_sector_symbols,
            "positions": positions,
        }


def _validate_limits(limits: RiskLimits) -> None:
    _validated_pct(limits.max_position_pct, "max_position_pct")
    _validated_pct(limits.max_drawdown_pct, "max_drawdown_pct")
    _validated_pct(limits.max_sector_exposure_pct, "max_sector_exposure_pct")
    _positive_float(limits.max_volatility_ratio, "max_volatility_ratio")
    if limits.earnings_blackout_days < 0:
        raise ValueError("earnings_blackout_days cannot be negative.")


def _earnings_blackout_applies(
    earnings_in_days: int | None,
    blackout_days: int,
) -> bool:
    if earnings_in_days is None:
        return False
    return 0 <= int(earnings_in_days) <= blackout_days


def _veto(reasoning: str, stress_scenario: str) -> RiskDecision:
    return RiskDecision(
        approved=False,
        size_adjustment=0.0,
        reasoning=reasoning,
        stress_scenario=stress_scenario,
        veto_reason=reasoning,
    )


def _normalize_key(value: str) -> str:
    normalized = str(value).strip().upper()
    if not normalized:
        raise ValueError("symbol cannot be empty.")
    return normalized


def _normalize_sector(value: str) -> str:
    normalized = str(value).strip().upper()
    if not normalized:
        raise ValueError("sector cannot be empty.")
    return normalized


def _validated_pct(value: float, field_name: str) -> float:
    normalized = float(value)
    if math.isnan(normalized) or math.isinf(normalized):
        raise ValueError(f"{field_name} must be finite.")
    if normalized < 0.0 or normalized > 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0.")
    return normalized


def _positive_float(value: float, field_name: str) -> float:
    normalized = float(value)
    if math.isnan(normalized) or math.isinf(normalized) or normalized <= 0.0:
        raise ValueError(f"{field_name} must be a positive finite number.")
    return normalized


def _to_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, BaseModel):
        return _to_jsonable(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    missing = pd.isna(value)
    if isinstance(missing, bool) and missing:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        return _to_jsonable(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value
