from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from agent_schema import AnalystSignal, MacroRegime, MarketSnapshot, RiskDecision
from portfolio.tracker import Portfolio

from .base_agent import BaseAgent
from .context import dumps_context
from .prompts import RISK_MANAGER_SYSTEM_PROMPT


@dataclass(frozen=True)
class RiskLimits:
    """Non-negotiable risk limits enforced before the LLM is called."""

    max_position_pct: float = 0.15
    max_drawdown_pct: float = 0.08
    max_sector_exposure_pct: float = 0.70
    max_volatility_ratio: float = 1.3
    earnings_blackout_days: int = 5
    risk_on_hard_limit_multiplier: float = 1.0
    uncertain_hard_limit_multiplier: float = 0.95
    risk_off_hard_limit_multiplier: float = 0.85


class RiskManagerAgent(BaseAgent[RiskDecision]):
    """Portfolio-aware risk manager with hard Python vetoes and LLM judgment."""

    def __init__(
        self,
        client: Any | None = None,
        limits: RiskLimits | None = None,
    ) -> None:
        super().__init__(
            output_model=RiskDecision,
            system_prompt=RISK_MANAGER_SYSTEM_PROMPT,
            client=client,
        )
        self.limits = limits or RiskLimits()
        self.last_portfolio_state: dict[str, Any] | None = None
        self.last_risk_audit: dict[str, Any] | None = None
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
        """Return a risk recommendation for a proposed trade.

        BUY proposals are checked against hard portfolio limits before the LLM
        judgment layer. SELL proposals are exits from existing long positions,
        so they reduce exposure and bypass BUY-only risk-addition vetoes.
        The returned size_adjustment is only a recommendation for Execution.
        """
        self.last_portfolio_state = None
        self.last_risk_audit = None
        portfolio_state = self._portfolio_state(
            market_snapshot,
            portfolio,
            target_position_pct,
            symbol_sector,
            sector_by_symbol,
            atr_30d_average,
        )
        effective_limits = _effective_risk_thresholds(self.limits, macro_regime)
        portfolio_state["regime"] = effective_limits["regime"]
        portfolio_state["regime_hard_limit_multiplier"] = effective_limits["regime_hard_limit_multiplier"]
        self.last_portfolio_state = dict(portfolio_state)

        if analyst_signal.signal == "HOLD":
            decision = _veto(
                "Analyst signal is HOLD; no trade risk to approve.",
                "No new long exposure is added.",
            )
            self.last_risk_audit = _risk_audit_payload(
                analyst_signal,
                portfolio_state,
                effective_limits,
                earnings_in_days,
                decision,
                "analyst_hold",
            )
            return decision
        if analyst_signal.signal == "SELL":
            decision = _approve_or_veto_exit(analyst_signal, market_snapshot, portfolio)
            self.last_risk_audit = _risk_audit_payload(
                analyst_signal,
                portfolio_state,
                effective_limits,
                earnings_in_days,
                decision,
                "sell_exit",
            )
            return decision

        hard_veto = self._check_hard_rules(
            market_snapshot,
            symbol_sector,
            portfolio_state,
            earnings_in_days,
            effective_limits,
        )
        if hard_veto is not None:
            self.last_risk_audit = _risk_audit_payload(
                analyst_signal,
                portfolio_state,
                effective_limits,
                earnings_in_days,
                hard_veto,
                "python_hard_rule",
            )
            return hard_veto

        context = self.build_context(
            analyst_signal,
            market_snapshot,
            macro_regime,
            portfolio_state,
            earnings_in_days,
            effective_limits,
        )
        decision = self.run(context)
        if decision.approved and decision.veto_reason:
            decision = decision.model_copy(update={"veto_reason": None})
        self.last_risk_audit = _risk_audit_payload(
            analyst_signal,
            portfolio_state,
            effective_limits,
            earnings_in_days,
            decision,
            "llm_judgment",
        )
        return decision

    def build_context(
        self,
        analyst_signal: AnalystSignal,
        market_snapshot: MarketSnapshot,
        macro_regime: MacroRegime,
        portfolio_state: Mapping[str, Any],
        earnings_in_days: int | None = None,
        effective_limits: Mapping[str, Any] | None = None,
    ) -> str:
        """Build a deterministic JSON context for the LLM judgment layer."""
        thresholds = effective_limits or _effective_risk_thresholds(self.limits, macro_regime)
        payload = {
            "task": "Evaluate whether the proposed BUY is safe to take.",
            "analyst_signal": analyst_signal.model_dump(mode="json", exclude_none=True),
            "market_snapshot": market_snapshot.model_dump(mode="json", exclude_none=True),
            "portfolio_state": portfolio_state,
            "macro_regime": macro_regime.model_dump(mode="json", exclude_none=True),
            "earnings_timing": {
                "earnings_in_days": earnings_in_days,
                "blackout_days": thresholds["earnings_blackout_days"],
                "hard_veto_applies": _earnings_blackout_applies(
                    earnings_in_days,
                    int(thresholds["earnings_blackout_days"]),
                ),
            },
            "hard_limits": {
                "regime": thresholds["regime"],
                "regime_hard_limit_multiplier": thresholds["regime_hard_limit_multiplier"],
                "max_position_pct": thresholds["max_position_pct"],
                "max_drawdown_pct": thresholds["max_drawdown_pct"],
                "max_sector_exposure_pct": thresholds["max_sector_exposure_pct"],
                "max_volatility_ratio": thresholds["max_volatility_ratio"],
                "proposed_position_pct": portfolio_state.get("proposed_position_pct"),
                "earnings_blackout_days": thresholds["earnings_blackout_days"],
                "base_limits": thresholds["base_limits"],
            },
            "execution_boundary": (
                "Risk Manager recommends size_adjustment only; Execution Agent "
                "determines actual share quantity and order pricing."
            ),
        }
        return dumps_context(payload)

    def _check_hard_rules(
        self,
        market_snapshot: MarketSnapshot,
        symbol_sector: str,
        state: Mapping[str, Any],
        earnings_in_days: int | None = None,
        effective_limits: Mapping[str, Any] | None = None,
    ) -> RiskDecision | None:
        limits = effective_limits or _effective_risk_thresholds(self.limits, None)
        missing_sector_symbols = state["missing_sector_symbols"]
        if missing_sector_symbols:
            return _veto(
                (
                    "Missing sector metadata for existing position(s): "
                    f"{', '.join(missing_sector_symbols)}."
                ),
                "Correlated exposure cannot be audited without sector metadata.",
            )

        drawdown = state["drawdown_pct"]
        if drawdown > limits["max_drawdown_pct"]:
            return _veto(
                (
                    f"Portfolio drawdown is {drawdown:.1%}, above the "
                    f"{limits['max_drawdown_pct']:.1%} {limits['regime']} drawdown limit."
                ),
                "Drawdown budget is exhausted, so new risk cannot be added.",
            )

        volatility_ratio = state["volatility_ratio"]
        if volatility_ratio > limits["max_volatility_ratio"]:
            return _veto(
                (
                    f"Current ATR is {volatility_ratio:.2f}x the 30-day average, "
                    f"above the {limits['max_volatility_ratio']:.2f}x {limits['regime']} limit."
                ),
                "Elevated volatility makes technical stops and sizing unreliable.",
            )

        if _earnings_blackout_applies(
            earnings_in_days,
            int(limits["earnings_blackout_days"]),
        ):
            return _veto(
                (
                    f"Earnings are in {earnings_in_days} day(s), inside the "
                    f"{int(limits['earnings_blackout_days'])}-day earnings blackout."
                ),
                "Binary earnings risk is too close for a new entry.",
            )

        current_position_pct = state["current_position_pct"]
        if current_position_pct >= limits["max_position_pct"]:
            return _veto(
                (
                    f"Current {market_snapshot.symbol} position is already "
                    f"{current_position_pct:.1%}, at or above the "
                    f"{limits['max_position_pct']:.1%} {limits['regime']} position limit."
                ),
                "No additional exposure should be added to a max-sized position.",
            )

        exposure_adjustment = _exposure_size_adjustment(
            current_position_pct=current_position_pct,
            proposed_position_pct=state["post_trade_position_pct"],
            current_sector_exposure_pct=state["current_sector_exposure_pct"],
            max_position_pct=float(limits["max_position_pct"]),
            max_sector_exposure_pct=float(limits["max_sector_exposure_pct"]),
        )
        if exposure_adjustment is not None:
            if exposure_adjustment <= 0.0:
                return _veto(
                    (
                        f"Proposed {market_snapshot.symbol} exposure cannot be reduced enough "
                        "within the allowed size-adjustment buckets."
                    ),
                    "Risk Manager cannot add exposure without exceeding hard allocation limits.",
                )
            return RiskDecision(
                approved=True,
                size_adjustment=exposure_adjustment,
                reasoning=(
                    f"Approved with Risk Manager size_adjustment={exposure_adjustment:.1f} "
                    f"so proposed {market_snapshot.symbol} exposure stays within the "
                    f"{limits['max_position_pct']:.1%} single-name and "
                    f"{limits['max_sector_exposure_pct']:.1%} sector limits for {limits['regime']}."
                ),
                stress_scenario=(
                    "The main stress is that even a reduced position can still lose money; "
                    "Execution should apply this multiplier before computing final shares."
                ),
                veto_reason=None,
            )

        sector_exposure = state["post_trade_sector_exposure_pct"]
        if sector_exposure > limits["max_sector_exposure_pct"]:
            return _veto(
                (
                    f"Post-trade {symbol_sector} exposure would be "
                    f"{sector_exposure:.1%}, above the "
                    f"{limits['max_sector_exposure_pct']:.1%} {limits['regime']} sector limit."
                ),
                "Correlated sector exposure would exceed the hard portfolio limit.",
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
        proposed_pct = _validated_pct(target_position_pct, "proposed_position_pct")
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

        post_trade_position_pct = max(current_symbol_pct, proposed_pct)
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
            "proposed_position_pct": proposed_pct,
            "post_trade_position_pct": post_trade_position_pct,
            "current_sector_exposure_pct": current_sector_exposure,
            "post_trade_sector_exposure_pct": post_trade_sector_exposure,
            "current_atr": current_atr,
            "atr_30d_average": atr_average,
            "volatility_ratio": current_atr / atr_average,
            "missing_sector_symbols": missing_sector_symbols,
            "positions": positions,
        }




def _risk_audit_payload(
    analyst_signal: AnalystSignal,
    portfolio_state: Mapping[str, Any],
    limits: Mapping[str, Any],
    earnings_in_days: int | None,
    decision: RiskDecision,
    decision_stage: str,
) -> dict[str, Any]:
    thresholds = dict(limits)
    values = {
        "current_position_pct": portfolio_state.get("current_position_pct"),
        "proposed_position_pct": portfolio_state.get("proposed_position_pct"),
        "post_trade_position_pct": portfolio_state.get("post_trade_position_pct"),
        "current_sector_exposure_pct": portfolio_state.get("current_sector_exposure_pct"),
        "post_trade_sector_exposure_pct": portfolio_state.get("post_trade_sector_exposure_pct"),
        "drawdown_pct": portfolio_state.get("drawdown_pct"),
        "current_atr": portfolio_state.get("current_atr"),
        "atr_30d_average": portfolio_state.get("atr_30d_average"),
        "volatility_ratio": portfolio_state.get("volatility_ratio"),
        "earnings_in_days": earnings_in_days,
        "missing_sector_symbols": portfolio_state.get("missing_sector_symbols", []),
    }
    breaches = {
        "missing_sector_metadata": bool(portfolio_state.get("missing_sector_symbols")),
        "current_position_at_or_above_limit": (
            float(portfolio_state.get("current_position_pct") or 0.0) >= thresholds["max_position_pct"]
        ),
        "post_trade_position_above_limit": (
            float(portfolio_state.get("post_trade_position_pct") or 0.0) > thresholds["max_position_pct"]
        ),
        "drawdown_above_limit": (
            float(portfolio_state.get("drawdown_pct") or 0.0) > thresholds["max_drawdown_pct"]
        ),
        "post_trade_sector_above_limit": (
            float(portfolio_state.get("post_trade_sector_exposure_pct") or 0.0)
            > thresholds["max_sector_exposure_pct"]
        ),
        "volatility_above_limit": (
            float(portfolio_state.get("volatility_ratio") or 0.0) > thresholds["max_volatility_ratio"]
        ),
        "inside_earnings_blackout": _earnings_blackout_applies(
            earnings_in_days,
            int(thresholds["earnings_blackout_days"]),
        ),
    }
    return {
        "symbol": portfolio_state.get("symbol"),
        "symbol_sector": portfolio_state.get("symbol_sector"),
        "analyst_signal": analyst_signal.signal,
        "decision_stage": decision_stage,
        "thresholds": thresholds,
        "values": values,
        "breaches": breaches,
        "positions": portfolio_state.get("positions", []),
        "decision": {
            "approved": decision.approved,
            "size_adjustment": decision.size_adjustment,
            "veto_reason": decision.veto_reason,
        },
    }


def _exposure_size_adjustment(
    current_position_pct: float,
    proposed_position_pct: float,
    current_sector_exposure_pct: float,
    max_position_pct: float,
    max_sector_exposure_pct: float,
) -> float | None:
    requested_add = max(0.0, proposed_position_pct - current_position_pct)
    if requested_add <= 0.0:
        return None

    ratios = []
    if proposed_position_pct > max_position_pct:
        ratios.append((max_position_pct - current_position_pct) / requested_add)

    proposed_sector_exposure = current_sector_exposure_pct + requested_add
    if proposed_sector_exposure > max_sector_exposure_pct:
        ratios.append((max_sector_exposure_pct - current_sector_exposure_pct) / requested_add)

    if not ratios:
        return None
    allowed_ratio = max(0.0, min(ratios))
    for bucket in (1.0, 0.5, 0.3):
        if bucket <= allowed_ratio:
            return bucket
    return 0.0


def _effective_risk_thresholds(
    limits: RiskLimits,
    macro_regime: MacroRegime | None,
) -> dict[str, Any]:
    regime = str(getattr(macro_regime, "regime", "UNCERTAIN") or "UNCERTAIN").upper()
    if regime == "RISK_ON":
        multiplier = limits.risk_on_hard_limit_multiplier
    elif regime == "RISK_OFF":
        multiplier = limits.risk_off_hard_limit_multiplier
    else:
        regime = "UNCERTAIN"
        multiplier = limits.uncertain_hard_limit_multiplier

    return {
        "regime": regime,
        "regime_hard_limit_multiplier": multiplier,
        "max_position_pct": limits.max_position_pct * multiplier,
        "max_drawdown_pct": limits.max_drawdown_pct * multiplier,
        "max_sector_exposure_pct": limits.max_sector_exposure_pct * multiplier,
        "max_volatility_ratio": limits.max_volatility_ratio * multiplier,
        "earnings_blackout_days": limits.earnings_blackout_days,
        "base_limits": {
            "max_position_pct": limits.max_position_pct,
            "max_drawdown_pct": limits.max_drawdown_pct,
            "max_sector_exposure_pct": limits.max_sector_exposure_pct,
            "max_volatility_ratio": limits.max_volatility_ratio,
            "earnings_blackout_days": limits.earnings_blackout_days,
        },
    }


def _validate_limits(limits: RiskLimits) -> None:
    _validated_pct(limits.max_position_pct, "max_position_pct")
    _validated_pct(limits.max_drawdown_pct, "max_drawdown_pct")
    _validated_pct(limits.max_sector_exposure_pct, "max_sector_exposure_pct")
    _positive_float(limits.max_volatility_ratio, "max_volatility_ratio")
    _validate_multiplier(limits.risk_on_hard_limit_multiplier, "risk_on_hard_limit_multiplier")
    _validate_multiplier(limits.uncertain_hard_limit_multiplier, "uncertain_hard_limit_multiplier")
    _validate_multiplier(limits.risk_off_hard_limit_multiplier, "risk_off_hard_limit_multiplier")
    if limits.earnings_blackout_days < 0:
        raise ValueError("earnings_blackout_days cannot be negative.")


def _validate_multiplier(value: float, field_name: str) -> None:
    normalized = _positive_float(value, field_name)
    if normalized > 1.0:
        raise ValueError(f"{field_name} must be less than or equal to 1.0.")


def _earnings_blackout_applies(
    earnings_in_days: int | None,
    blackout_days: int,
) -> bool:
    if earnings_in_days is None:
        return False
    return 0 <= int(earnings_in_days) <= blackout_days


def _approve_or_veto_exit(
    analyst_signal: AnalystSignal,
    market_snapshot: MarketSnapshot,
    portfolio: Portfolio,
) -> RiskDecision:
    symbol_key = _normalize_key(market_snapshot.symbol)
    position = portfolio.positions.get(symbol_key)
    if position is None or position.quantity <= 0.0:
        return _veto(
            f"No open {symbol_key} long position exists to sell.",
            "A SELL without an existing long position would imply unsupported short exposure.",
        )
    quality_warnings = _exit_quality_warnings(analyst_signal)
    quality_note = ""
    if quality_warnings:
        quality_note = " Exit quality note: " + "; ".join(quality_warnings) + "."
    return RiskDecision(
        approved=True,
        size_adjustment=1.0,
        reasoning=(
            f"Approved SELL for existing {symbol_key} long position because the trade "
            "reduces portfolio exposure rather than adding new risk. BUY-only hard "
            "vetoes such as concentration, drawdown, volatility, and earnings timing "
            f"do not block exits.{quality_note}"
        ),
        stress_scenario=(
            "The main exit risk is opportunity cost if the position rebounds after sale; "
            "portfolio downside exposure is reduced immediately. "
            "Review any exit-quality note before using this trade in prompt tuning."
        ),
        veto_reason=None,
    )


def _exit_quality_warnings(analyst_signal: AnalystSignal) -> list[str]:
    combined_text = " ".join(
        [
            analyst_signal.thesis,
            analyst_signal.catalyst,
            analyst_signal.invalidation_condition,
        ]
    ).lower()
    thesis_words = analyst_signal.thesis.split()
    warnings: list[str] = []
    if len(thesis_words) < 8:
        warnings.append("exit thesis is unusually brief")
    if analyst_signal.confidence < 0.60:
        warnings.append(f"SELL confidence is low at {analyst_signal.confidence:.2f}")
    grounding_terms = (
        "invalidat",
        "catalyst",
        "thesis",
        "earnings",
        "eps",
        "guidance",
        "margin",
        "revenue",
        "miss",
        "cut",
        "failed",
        "exhaust",
        "contradict",
        "deteriorat",
        "downgrade",
        "surprise",
        "fundamental",
        "regime",
    )
    if not any(term in combined_text for term in grounding_terms):
        warnings.append("exit reasoning does not reference thesis invalidation, catalyst failure, or a fundamental trigger")
    reactive_phrases = (
        "feels risky",
        "red day",
        "price is down",
        "down 2%",
        "single down day",
        "single red day",
    )
    if any(phrase in combined_text for phrase in reactive_phrases):
        warnings.append("exit may be reactive to short-term price noise")
    return warnings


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

