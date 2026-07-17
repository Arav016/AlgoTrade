from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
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


AgentName = Literal["analyst", "risk_manager", "macro_watcher"]


DEFAULT_AGENT_WEIGHTS: dict[AgentName, float] = {
    "analyst": 0.34,
    "risk_manager": 0.33,
    "macro_watcher": 0.33,
}


@dataclass
class OrchestratorConfig:
    """Configurable consensus and adaptive-weight settings."""

    buy_threshold: float = 0.35
    sell_threshold: float = -0.35
    default_target_position_pct: float = 0.10
    agent_weights: dict[AgentName, float] = field(
        default_factory=lambda: dict(DEFAULT_AGENT_WEIGHTS)
    )
    update_window: int = 20
    learning_rate: float = 0.20
    min_weight: float = 0.05
    max_weight: float = 0.70
    neutral_return_band: float = 0.001


@dataclass(frozen=True)
class OrchestratorDecision:
    """Complete output for one orchestrated bar decision."""

    final_action: Literal["BUY", "SELL", "HOLD"]
    weighted_score: float
    macro_regime: MacroRegime
    analyst_signal: AnalystSignal
    risk_decision: RiskDecision
    execution_order: ExecutionOrder
    agent_weights: dict[str, float]
    signal_values: dict[str, float]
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
        self.agent_weights = _clamp_weights(self.config.agent_weights)
        self.macro_watcher = macro_watcher or MacroWatcherAgent()
        self.analyst = analyst or AnalystAgent()
        self.risk_manager = risk_manager or RiskManagerAgent()
        self.execution_agent = execution_agent or ExecutionAgent()
        self.logger = logger
        self._pending_predictions: list[dict[str, Any]] = []
        self._accuracy_windows: dict[AgentName, list[float]] = {
            name: [] for name in DEFAULT_AGENT_WEIGHTS
        }
        self._completed_outcomes_since_update = 0
        self._last_accuracy_snapshot: dict[str, float] = {}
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

        signal_values = self._signal_values(
            analyst_signal,
            risk_decision,
            macro_regime,
        )
        weighted_score = self._weighted_score(signal_values)
        consensus_action = self._action_from_score(weighted_score)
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
                "formula": "weighted_score = sum(agent_weight * signal_value)",
                "buy_threshold": self.config.buy_threshold,
                "sell_threshold": self.config.sell_threshold,
                "consensus_action": consensus_action,
            },
            "risk_gate_approved": risk_decision.approved,
            "execution_action": execution_order.action,
            "target_position_pct": target_pct,
            "agent_weights": dict(self.agent_weights),
            "recent_accuracy": self.recent_agent_accuracy(),
            "signal_values": signal_values,
        }
        decision = OrchestratorDecision(
            final_action=final_action,
            weighted_score=weighted_score,
            macro_regime=macro_regime,
            analyst_signal=analyst_signal,
            risk_decision=risk_decision,
            execution_order=execution_order,
            agent_weights=dict(self.agent_weights),
            signal_values=signal_values,
            reasoning_chain=reasoning_chain,
        )
        self._remember_predictions(symbol, bar_date, signal_values, final_action)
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

    def record_trade_outcome(
        self,
        symbol: str,
        entry_bar_date: str | date | datetime,
        exit_bar_date: str | date | datetime,
        realized_return: float,
    ) -> dict[str, float]:
        """Evaluate one completed trade and adapt weights on cadence.

        The backtest engine calls this after it has simulated both entry and
        exit. The orchestrator looks up the entry-time prediction record,
        scores each agent by whether its directional signal matched the realized
        return, and updates weights after ``update_window`` completed outcomes.
        """
        prediction = self._find_pending_prediction(symbol, entry_bar_date)
        if prediction is None:
            return dict(self.agent_weights)

        realized = float(realized_return)
        correctness: dict[str, float] = {}
        for agent_name, signal_value in prediction["signal_values"].items():
            correct = 1.0 if self._prediction_correct(signal_value, realized) else 0.0
            correctness[agent_name] = correct
            self._append_accuracy(agent_name, correct)

        prediction["exit_bar_date"] = _date_key(exit_bar_date)
        prediction["realized_return"] = realized
        prediction["correctness"] = correctness
        prediction["evaluated_at"] = datetime.now(timezone.utc).isoformat()
        self._completed_outcomes_since_update += 1

        if self._completed_outcomes_since_update >= self.config.update_window:
            self.update_agent_weights(exit_bar_date, "scheduled_adaptive_update")
            self._completed_outcomes_since_update = 0
        return dict(self.agent_weights)

    def discard_prediction(
        self,
        symbol: str,
        bar_date: str | date | datetime,
        reason: str = "order_not_filled",
    ) -> bool:
        """Remove an entry prediction when the intended order never filled."""
        prediction = self._find_pending_prediction(symbol, bar_date)
        if prediction is None:
            return False
        prediction["discarded_reason"] = reason
        self._pending_predictions = [
            item for item in self._pending_predictions if item is not prediction
        ]
        return True

    def pending_predictions(self) -> list[dict[str, Any]]:
        """Return a copy of unevaluated entry records for debugging/tests."""
        return [dict(item) for item in self._pending_predictions]

    def record_outcome(
        self,
        symbol: str,
        bar_date: str | date | datetime,
        realized_return: float,
    ) -> dict[str, float]:
        """Backward-compatible alias for single-bar outcome recording."""
        return self.record_trade_outcome(
            symbol,
            bar_date,
            bar_date,
            realized_return,
        )

    def update_agent_weights(
        self,
        bar_date: str | date | datetime | None = None,
        update_reason: str = "manual_adaptive_update",
    ) -> dict[str, float]:
        """Update consensus weights from rolling prediction accuracy windows."""
        accuracies = self.recent_agent_accuracy()
        if not accuracies:
            return dict(self.agent_weights)

        updated: dict[AgentName, float] = {}
        for agent_name, current_weight in self.agent_weights.items():
            recent_accuracy = accuracies.get(agent_name)
            if recent_accuracy is None:
                updated[agent_name] = current_weight
                continue
            blended = (
                self.config.learning_rate * recent_accuracy
                + (1.0 - self.config.learning_rate) * current_weight
            )
            updated[agent_name] = min(
                self.config.max_weight,
                max(self.config.min_weight, blended),
            )

        self.agent_weights = _clamp_weights(updated)
        self._last_accuracy_snapshot = dict(accuracies)
        self._pending_predictions = [
            item for item in self._pending_predictions if "realized_return" not in item
        ]
        self._log_agent_weights(bar_date, update_reason)
        return dict(self.agent_weights)

    def recent_agent_accuracy(self) -> dict[str, float]:
        """Return rolling accuracy for agents with completed predictions."""
        accuracies: dict[str, float] = {}
        for agent_name, window in self._accuracy_windows.items():
            if window:
                accuracies[agent_name] = sum(window) / len(window)
        return accuracies

    def _signal_values(
        self,
        analyst_signal: AnalystSignal,
        risk_decision: RiskDecision,
        macro_regime: MacroRegime,
    ) -> dict[AgentName, float]:
        analyst_value = _directional_value(
            analyst_signal.signal,
            analyst_signal.confidence,
        )
        risk_direction = 0.0
        if risk_decision.approved:
            risk_direction = _sign(analyst_value) * float(risk_decision.size_adjustment)
        macro_value = 0.0
        if macro_regime.regime == "RISK_ON":
            macro_value = macro_regime.confidence
        elif macro_regime.regime == "RISK_OFF":
            macro_value = -macro_regime.confidence
        return {
            "analyst": analyst_value,
            "risk_manager": risk_direction,
            "macro_watcher": macro_value,
        }

    def _weighted_score(self, signal_values: Mapping[str, float]) -> float:
        return sum(
            self.agent_weights[name] * float(signal_values.get(name, 0.0))
            for name in self.agent_weights
        )

    def _action_from_score(self, weighted_score: float) -> Literal["BUY", "SELL", "HOLD"]:
        if weighted_score > self.config.buy_threshold:
            return "BUY"
        if weighted_score < self.config.sell_threshold:
            return "SELL"
        return "HOLD"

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

    def _prediction_correct(self, signal_value: float, realized_return: float) -> bool:
        if abs(realized_return) <= self.config.neutral_return_band:
            return abs(signal_value) == 0.0
        if signal_value == 0.0:
            return False
        return _sign(signal_value) == _sign(realized_return)

    def _remember_predictions(
        self,
        symbol: str,
        bar_date: str | date | datetime,
        signal_values: Mapping[str, float],
        final_action: str,
    ) -> None:
        normalized_action = str(final_action).strip().upper()
        if normalized_action not in {"BUY", "SELL"}:
            return
        self._pending_predictions.append(
            {
                "symbol": _normalize_symbol(symbol),
                "bar_date": _date_key(bar_date),
                "signal_values": dict(signal_values),
                "final_action": normalized_action,
                "agent_weights_at_entry": dict(self.agent_weights),
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    def _find_pending_prediction(
        self,
        symbol: str,
        bar_date: str | date | datetime,
    ) -> dict[str, Any] | None:
        symbol_key = _normalize_symbol(symbol)
        bar_key = _date_key(bar_date)
        for prediction in self._pending_predictions:
            if prediction["symbol"] == symbol_key and prediction["bar_date"] == bar_key:
                return prediction
        return None

    def _append_accuracy(self, agent_name: str, correct: float) -> None:
        if agent_name not in self._accuracy_windows:
            return
        window = self._accuracy_windows[agent_name]
        window.append(correct)
        if len(window) > self.config.update_window:
            del window[0 : len(window) - self.config.update_window]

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
            weighted_score=decision.weighted_score,
            analyst_signal=decision.analyst_signal,
            risk_decision=decision.risk_decision,
            macro_regime=decision.macro_regime,
            execution_order=decision.execution_order,
            full_reasoning_chain=decision.reasoning_chain,
        )

    def _log_agent_weights(
        self,
        bar_date: str | date | datetime | None,
        update_reason: str,
    ) -> None:
        if self.logger is None:
            return
        log_date = bar_date or datetime.now(timezone.utc).date()
        self.logger.log_agent_weights(
            bar_date=log_date,
            weights=dict(self.agent_weights),
            accuracies=self.recent_agent_accuracy(),
            update_reason=update_reason,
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
    adaptive = data.get("adaptive_weights", {})
    weights = consensus.get("weights", DEFAULT_AGENT_WEIGHTS)
    return OrchestratorConfig(
        buy_threshold=float(consensus.get("buy_threshold", 0.35)),
        sell_threshold=float(consensus.get("sell_threshold", -0.35)),
        default_target_position_pct=float(
            consensus.get("default_target_position_pct", 0.10)
        ),
        agent_weights=_coerce_weights(weights),
        update_window=int(adaptive.get("update_window", 20)),
        learning_rate=float(adaptive.get("learning_rate", 0.20)),
        min_weight=float(adaptive.get("min_weight", 0.05)),
        max_weight=float(adaptive.get("max_weight", 0.70)),
        neutral_return_band=float(adaptive.get("neutral_return_band", 0.001)),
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


def _coerce_weights(weights: Mapping[str, Any]) -> dict[AgentName, float]:
    coerced: dict[AgentName, float] = dict(DEFAULT_AGENT_WEIGHTS)
    for name in DEFAULT_AGENT_WEIGHTS:
        if name in weights:
            coerced[name] = float(weights[name])
    return coerced


def _validate_config(config: OrchestratorConfig) -> None:
    if config.buy_threshold <= config.sell_threshold:
        raise ValueError("buy_threshold must be greater than sell_threshold.")
    if config.update_window < 1:
        raise ValueError("update_window must be at least 1.")
    if config.learning_rate < 0.0 or config.learning_rate > 1.0:
        raise ValueError("learning_rate must be between 0.0 and 1.0.")
    if config.min_weight < 0.0 or config.max_weight <= config.min_weight:
        raise ValueError("weight bounds are invalid.")
    if config.default_target_position_pct < 0.0 or config.default_target_position_pct > 1.0:
        raise ValueError("default_target_position_pct must be between 0.0 and 1.0.")


def _clamp_weights(weights: Mapping[AgentName, float]) -> dict[AgentName, float]:
    clamped: dict[AgentName, float] = {}
    for name, default in DEFAULT_AGENT_WEIGHTS.items():
        value = float(weights.get(name, default))
        clamped[name] = max(0.0, value)
    return clamped


def _directional_value(action: str, confidence: float) -> float:
    normalized = str(action).strip().upper()
    if normalized == "BUY":
        return float(confidence)
    if normalized == "SELL":
        return -float(confidence)
    return 0.0


def _sign(value: float) -> float:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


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
