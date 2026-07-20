from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from agent_schema import AnalystSignal, ExecutionOrder, MacroRegime, MarketSnapshot, RiskDecision
from decision_logging import DecisionLogger
from portfolio.tracker import Portfolio

from .analyst import AnalystAgent, OpenPositionContext
from .execution import ExecutionAgent
from .macro_watcher import MacroWatcherAgent
from .risk_manager import RiskManagerAgent



@dataclass
class OrchestratorConfig:
    """Configurable deterministic consensus settings."""

    buy_threshold: float = 0.35
    sell_threshold: float = -0.35
    default_target_position_pct: float = 0.10


@dataclass(frozen=True)
class OrchestratorDecision:
    """Complete output for one orchestrated bar decision."""

    final_action: Literal["BUY", "SELL", "HOLD"]
    consensus_score: float
    macro_regime: MacroRegime
    analyst_signal: AnalystSignal
    risk_decision: RiskDecision
    execution_order: ExecutionOrder
    reasoning_chain: dict[str, Any]


class Orchestrator:
    """Coordinates the multi-agent pipeline and emits the final decision."""

    def __init__(
        self,
        macro_watcher: Any | None = None,
        analyst: Any | None = None,
        risk_manager: Any | None = None,
        execution_agent: Any | None = None,
        logger: DecisionLogger | None = None,
        config: OrchestratorConfig | None = None,
        config_path: str | Path | None = "strategy.yaml",
    ) -> None:
        self.config = config or load_orchestrator_config(config_path)
        _validate_config(self.config)
        self.macro_watcher = macro_watcher or MacroWatcherAgent()
        self.analyst = analyst or AnalystAgent()
        self.risk_manager = risk_manager or RiskManagerAgent()
        self.execution_agent = execution_agent or ExecutionAgent()
        self.logger = logger
        self._open_position_contexts: dict[str, OpenPositionContext] = {}

    def run_bar(
        self,
        symbol: str,
        bar_date: str | date | datetime,
        market_snapshot: MarketSnapshot,
        macro_series: Mapping[str, Any],
        earnings_history: Any,
        fundamentals: Mapping[str, Any],
        portfolio: Portfolio,
        symbol_sector: str,
        sector_by_symbol: Mapping[str, str],
        atr_30d_average: float,
        earnings_in_days: int | None = None,
        target_position_pct: float | None = None,
    ) -> OrchestratorDecision:
        """Run Macro -> Analyst -> Risk -> Execution for one symbol/bar."""
        target_pct = (
            self.config.default_target_position_pct
            if target_position_pct is None
            else float(target_position_pct)
        )
        macro_started = perf_counter()
        macro_regime = self.macro_watcher.evaluate_series(
            macro_series,
            as_of_date=bar_date,
        )
        macro_latency_ms = (perf_counter() - macro_started) * 1000.0
        self._log_agent(bar_date, symbol, "macro_watcher", macro_regime, macro_latency_ms)

        analyst_signal = self.analyst.analyze(
            market_snapshot,
            earnings_history,
            fundamentals,
            macro_regime,
            self.open_position_context(symbol, bar_date, portfolio),
        )
        self._log_agent(
            bar_date,
            symbol,
            "analyst",
            analyst_signal,
            getattr(self.analyst, "last_latency_ms", None),
        )

        if analyst_signal.signal == "HOLD":
            risk_decision = _hold_risk_decision("Analyst signal is HOLD; Risk Manager was not invoked.")
            execution_order = _hold_execution_order("Analyst signal is HOLD; Execution Agent was not invoked.")
        else:
            proposed_position_pct = _estimate_proposed_position_pct(
                self.execution_agent,
                analyst_signal,
                market_snapshot,
                portfolio,
                macro_regime,
                fallback=target_pct,
            )
            risk_decision = self.risk_manager.assess_trade(
                analyst_signal,
                market_snapshot,
                portfolio,
                macro_regime,
                proposed_position_pct if analyst_signal.signal == "BUY" else target_pct,
                symbol_sector,
                sector_by_symbol,
                atr_30d_average,
                earnings_in_days,
            )
            self._log_agent(
                bar_date,
                symbol,
                "risk_manager",
                risk_decision,
                getattr(self.risk_manager, "last_latency_ms", None),
            )
            self._log_risk_audit(
                bar_date,
                symbol,
                getattr(self.risk_manager, "last_risk_audit", None),
            )

            if risk_decision.approved and risk_decision.size_adjustment > 0.0:
                execution_order = self.execution_agent.create_order(
                    analyst_signal,
                    risk_decision,
                    market_snapshot,
                    portfolio,
                    macro_regime,
                    trade_stats=portfolio.get_trade_stats(),
                    earnings_in_days=earnings_in_days,
                )
                self._log_agent(bar_date, symbol, "execution", execution_order, None)
            else:
                execution_order = _hold_execution_order(
                    risk_decision.veto_reason or "Risk Manager rejected the trade."
                )

        consensus_action, consensus_score, consensus_details = self._consensus_action(
            analyst_signal,
            risk_decision,
            macro_regime,
        )
        final_action = self._apply_execution_gates(
            consensus_action,
            risk_decision,
            execution_order,
        )
        reasoning_chain = {
            "pipeline_order": [
                "macro_watcher",
                "analyst",
                "risk_manager",
                "execution",
            ],
            "information_flow": {
                "macro_to_analyst": "MacroRegime sets regime context and BUY threshold.",
                "analyst_to_risk": "AnalystSignal provides thesis, confidence, catalyst, and invalidation.",
                "risk_to_execution": "RiskDecision provides approval gate and size_adjustment recommendation.",
                "execution_to_orchestrator": "ExecutionOrder provides actionable order intent only; fills are external.",
            },
            "consensus_protocol": {
                "formula": "Analyst direction gated by Macro threshold, Risk approval, and Execution feasibility.",
                "buy_threshold": self.config.buy_threshold,
                "sell_threshold": self.config.sell_threshold,
                "consensus_action": consensus_action,
                "details": consensus_details,
            },
            "risk_gate_approved": risk_decision.approved,
            "execution_action": execution_order.action,
            "target_position_pct": target_pct,
        }
        decision = OrchestratorDecision(
            final_action=final_action,
            consensus_score=consensus_score,
            macro_regime=macro_regime,
            analyst_signal=analyst_signal,
            risk_decision=risk_decision,
            execution_order=execution_order,
            reasoning_chain=reasoning_chain,
        )
        self._log_decision(bar_date, symbol, decision)
        if self.logger is not None:
            self.logger.log_portfolio(bar_date, portfolio)
        return decision

    def register_open_position_context(
        self,
        symbol: str,
        entry_date: str | date | datetime,
        entry_price: float,
        analyst_signal: AnalystSignal,
    ) -> OpenPositionContext:
        """Remember the Analyst thesis that created a filled long position."""
        context = OpenPositionContext(
            entry_date=_date_key(entry_date),
            entry_price=float(entry_price),
            original_thesis=analyst_signal.thesis,
            original_catalyst=analyst_signal.catalyst,
            invalidation_condition=analyst_signal.invalidation_condition,
            days_held=0,
        )
        self._open_position_contexts[_normalize_symbol(symbol)] = context
        return context

    def clear_open_position_context(self, symbol: str) -> None:
        """Forget position-specific thesis memory after the position is closed."""
        self._open_position_contexts.pop(_normalize_symbol(symbol), None)

    def open_position_context(
        self,
        symbol: str,
        bar_date: str | date | datetime,
        portfolio: Any,
    ) -> OpenPositionContext | None:
        """Return current open-position context without exposing full portfolio state."""
        symbol_key = _normalize_symbol(symbol)
        position = getattr(portfolio, "positions", {}).get(symbol_key)
        if position is None or getattr(position, "quantity", 0.0) <= 0.0:
            self.clear_open_position_context(symbol_key)
            return None

        stored = self._open_position_contexts.get(symbol_key)
        if stored is None:
            return OpenPositionContext(
                entry_date=_date_key(bar_date),
                entry_price=float(getattr(position, "avg_cost", 0.0)),
                original_thesis="Original entry thesis unavailable for this open position.",
                original_catalyst="Original entry catalyst unavailable for this open position.",
                invalidation_condition="Original invalidation condition unavailable; reassess conservatively.",
                days_held=0,
            )
        return OpenPositionContext(
            entry_date=stored.entry_date,
            entry_price=stored.entry_price,
            original_thesis=stored.original_thesis,
            original_catalyst=stored.original_catalyst,
            invalidation_condition=stored.invalidation_condition,
            days_held=max(0, _days_between(stored.entry_date, bar_date)),
        )

    def _consensus_action(
        self,
        analyst_signal: AnalystSignal,
        risk_decision: RiskDecision,
        macro_regime: MacroRegime,
    ) -> tuple[Literal["BUY", "SELL", "HOLD"], float, dict[str, Any]]:
        """Resolve final direction after Analyst, Risk, and Execution gates."""
        analyst_action = str(analyst_signal.signal).strip().upper()
        confidence = float(analyst_signal.confidence)
        details = {
            "analyst_signal": analyst_action,
            "analyst_confidence": confidence,
            "macro_regime": macro_regime.regime,
            "analyst_buy_threshold": macro_regime.analyst_buy_threshold,
            "risk_approved": risk_decision.approved,
            "risk_size_adjustment": risk_decision.size_adjustment,
        }
        if analyst_action == "HOLD":
            details["decision_reason"] = "Analyst emitted HOLD after applying macro context."
            return "HOLD", 0.0, details
        if not risk_decision.approved or float(risk_decision.size_adjustment) <= 0.0:
            details["decision_reason"] = risk_decision.veto_reason or "Risk Manager did not approve executable exposure."
            return "HOLD", 0.0, details
        if analyst_action == "BUY":
            details["decision_reason"] = "Analyst BUY was approved by Risk Manager."
            return "BUY", confidence, details
        if analyst_action == "SELL":
            details["decision_reason"] = "Analyst SELL was approved by Risk Manager."
            return "SELL", -confidence, details
        details["decision_reason"] = "Unknown analyst action; defaulting to HOLD."
        return "HOLD", 0.0, details

    def _apply_execution_gates(
        self,
        consensus_action: Literal["BUY", "SELL", "HOLD"],
        risk_decision: RiskDecision,
        execution_order: ExecutionOrder,
    ) -> Literal["BUY", "SELL", "HOLD"]:
        if consensus_action == "HOLD":
            return "HOLD"
        if not risk_decision.approved:
            return "HOLD"
        if execution_order.action != consensus_action:
            return "HOLD"
        return consensus_action

    def _log_agent(
        self,
        bar_date: str | date | datetime,
        symbol: str,
        agent_name: str,
        output: Any,
        latency_ms: float | None,
    ) -> None:
        if self.logger is None:
            return
        self.logger.log_agent_output(
            bar_date=bar_date,
            ticker=symbol,
            agent_name=agent_name,
            output=output,
            latency_ms=latency_ms,
        )


    def _log_risk_audit(
        self,
        bar_date: str | date | datetime,
        symbol: str,
        audit: Mapping[str, Any] | None,
    ) -> None:
        if self.logger is None or audit is None:
            return
        log_method = getattr(self.logger, "log_risk_audit", None)
        if callable(log_method):
            log_method(bar_date, symbol, audit)

    def _log_decision(
        self,
        bar_date: str | date | datetime,
        symbol: str,
        decision: OrchestratorDecision,
    ) -> None:
        if self.logger is None:
            return
        self.logger.log_decision(
            bar_date=bar_date,
            ticker=symbol,
            final_action=decision.final_action,
            consensus_score=decision.consensus_score,
            analyst_signal=decision.analyst_signal,
            risk_decision=decision.risk_decision,
            macro_regime=decision.macro_regime,
            execution_order=decision.execution_order,
            full_reasoning_chain=decision.reasoning_chain,
        )



def load_orchestrator_config(config_path: str | Path | None) -> OrchestratorConfig:
    if config_path is None:
        return OrchestratorConfig()
    path = Path(config_path)
    if not path.exists():
        return OrchestratorConfig()
    raw = path.read_text(encoding="utf-8")
    data = _load_config_mapping(raw)
    consensus = data.get("consensus", {})
    return OrchestratorConfig(
        buy_threshold=float(consensus.get("buy_threshold", 0.35)),
        sell_threshold=float(consensus.get("sell_threshold", -0.35)),
        default_target_position_pct=float(
            consensus.get("default_target_position_pct", 0.10)
        ),
    )


def _load_config_mapping(raw: str) -> dict[str, Any]:
    try:
        import yaml
    except ImportError:
        yaml = None
    if yaml is not None:
        loaded = yaml.safe_load(raw) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError("strategy config must contain a mapping.")
        return dict(loaded)
    try:
        loaded_json = json.loads(raw)
    except json.JSONDecodeError:
        return _parse_simple_yaml(raw)
    if not isinstance(loaded_json, Mapping):
        raise ValueError("strategy config must contain a mapping.")
    return dict(loaded_json)


def _parse_simple_yaml(raw: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if ":" not in stripped:
            raise ValueError(f"Unsupported config line: {line!r}.")
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(value)
    return root


def _days_between(start: str | date | datetime, end: str | date | datetime) -> int:
    start_date = date.fromisoformat(_date_key(start))
    end_date = date.fromisoformat(_date_key(end))
    return (end_date - start_date).days

def _parse_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none"}:
        return None
    try:
        if any(char in value for char in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value.strip('"\'')



def _hold_risk_decision(reason: str) -> RiskDecision:
    return RiskDecision(
        approved=False,
        size_adjustment=0.0,
        reasoning=reason,
        stress_scenario="No trade proposed; no portfolio risk added.",
        veto_reason=reason,
    )


def _hold_execution_order(reason: str) -> ExecutionOrder:
    return ExecutionOrder(
        action="HOLD",
        quantity=0.0,
        order_type="market",
        limit_price=None,
        sizing_rationale=reason,
        timing_notes="No order emitted.",
        simulation_mode=True,
    )


def _estimate_proposed_position_pct(
    execution_agent: Any,
    analyst_signal: AnalystSignal,
    market_snapshot: MarketSnapshot,
    portfolio: Portfolio,
    macro_regime: MacroRegime,
    fallback: float = 0.0,
) -> float:
    estimator = getattr(execution_agent, "estimate_buy_position_pct", None)
    if callable(estimator):
        return float(estimator(analyst_signal, market_snapshot, portfolio, macro_regime))
    return float(fallback)


def _validate_config(config: OrchestratorConfig) -> None:
    if config.buy_threshold <= config.sell_threshold:
        raise ValueError("buy_threshold must be greater than sell_threshold.")
    if config.default_target_position_pct < 0.0 or config.default_target_position_pct > 1.0:
        raise ValueError("default_target_position_pct must be between 0.0 and 1.0.")


def _normalize_symbol(symbol: str) -> str:
    normalized = str(symbol).strip().upper()
    if not normalized:
        raise ValueError("symbol cannot be empty.")
    return normalized


def _date_key(value: str | date | datetime) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return datetime.fromisoformat(text).date().isoformat()
