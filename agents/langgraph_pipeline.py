from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from time import perf_counter
from typing import Any, Literal, NotRequired, TypedDict

import pandas as pd

from agent_schema import AnalystEvidence, AnalystSignal, ExecutionOrder, MacroRegime, MarketSnapshot, RiskDecision
from portfolio.tracker import Portfolio, Position

from .orchestrator import Orchestrator, OrchestratorDecision, _hold_execution_order, _hold_risk_decision
from langgraph.graph import END, StateGraph

log = logging.getLogger(__name__)




@dataclass(frozen=True)
class PositionSnapshot: #specific ticker
    """Serializable position view for graph state."""

    symbol: str
    quantity: float
    avg_cost: float
    last_price: float

    @classmethod
    def from_position(cls, position: Position) -> PositionSnapshot:
        return cls(
            symbol=position.symbol,
            quantity=float(position.quantity),
            avg_cost=float(position.avg_cost),
            last_price=float(position.last_price),
        )

    def market_value(self) -> float:
        return self.quantity * self.last_price

    def cost_basis(self) -> float:
        return self.quantity * self.avg_cost

    def unrealized_pnl(self) -> float:
        return self.market_value() - self.cost_basis()


@dataclass(frozen=True)
class PortfolioSnapshot: #whole portfolio
    """Frozen portfolio view safe to pass through graph state."""

    cash: float
    total_equity: float
    drawdown_pct: float
    positions: Mapping[str, PositionSnapshot]
    trade_stats: Mapping[str, int | float | None]

    @classmethod
    def from_portfolio(cls, portfolio: Portfolio) -> PortfolioSnapshot:
        return cls(
            cash=float(portfolio.get_cash()),
            total_equity=float(portfolio.get_total_value()),
            drawdown_pct=float(portfolio.get_drawdown()),
            positions={
                symbol: PositionSnapshot.from_position(position)
                for symbol, position in portfolio.positions.items()
            },
            trade_stats=dict(portfolio.get_trade_stats()),
        )

    def market_value(self) -> float:
        return sum(position.market_value() for position in self.positions.values())


class TradingState(TypedDict):
    """Shared object passed through every LangGraph node.

    Prefer compact, serializable inputs: precomputed macro_regime,
    earnings_records, and portfolio_snapshot. The heavier macro_series,
    earnings_history DataFrame, and live portfolio object remain optional
    compatibility paths while the backtest engine is being wired.
    """

    symbol: str
    bar_date: str
    market_snapshot: MarketSnapshot
    fundamentals: Mapping[str, Any]
    symbol_sector: str
    sector_by_symbol: Mapping[str, str]
    atr_30d_average: float
    macro_regime: NotRequired[MacroRegime | None]
    macro_series: NotRequired[Mapping[str, Any]]
    earnings_records: NotRequired[list[Mapping[str, Any]]]
    earnings_history: NotRequired[Any]
    portfolio_snapshot: NotRequired[PortfolioSnapshot]
    portfolio: NotRequired[Portfolio]
    earnings_in_days: NotRequired[int | None]
    target_position_pct: NotRequired[float | None]
    analyst_signal: NotRequired[AnalystSignal | None]
    risk_decision: NotRequired[RiskDecision | None]
    execution_order: NotRequired[ExecutionOrder | None]
    decision: NotRequired[OrchestratorDecision | None]
    consensus_score: NotRequired[float | None]
    reasoning_chain: NotRequired[dict[str, Any] | None]
    error: NotRequired[str | None]
    failed_node: NotRequired[str | None]
    skipped_nodes: NotRequired[list[str]]


@dataclass(frozen=True)
class GraphBuildResult:
    """Compiled graph plus whether the real LangGraph package was available."""

    graph: Any
    uses_langgraph: bool


class LangGraphTradingPipeline:
    """LangGraph-compatible state machine for the existing agent pipeline."""

    def __init__(self, orchestrator: Orchestrator | None = None) -> None:
        self.orchestrator = orchestrator or Orchestrator()
        self.build_result = build_trading_graph(self) #start building graphs
        self.graph = self.build_result.graph
        self._warned_no_logger = False
        self.log_graph_metadata()

    def log_graph_metadata(self) -> None:
        """Persist static graph wiring once instead of repeating it per bar."""
        if self.orchestrator.logger is not None:
            self.orchestrator.logger.log_metadata(
                "langgraph_pipeline",
                graph_metadata(self.build_result.uses_langgraph),
            )

    def run_bar(self, **inputs: Any) -> OrchestratorDecision:
        """Run one bar through the graph and return the final decision."""
        final_state = self.invoke(inputs)
        decision = final_state.get("decision")
        if decision is not None:
            return decision
        fallback_state = _state_error(_normalize_state(inputs), "run_bar", RuntimeError("graph completed without a decision"))
        return _fallback_decision(fallback_state, self.orchestrator)

    def invoke(self, state: TradingState | Mapping[str, Any]) -> TradingState:
        """Invoke the compiled graph and return the final normalized state."""
        result = self.graph.invoke(_normalize_state(state))
        return dict(result)

    def register_open_position_context(
        self,
        symbol: str,
        entry_date: str | date | datetime,
        entry_price: float,
        analyst_signal: AnalystSignal,
    ) -> Any:
        """Remember the entry thesis after a BUY is actually filled."""
        return self.orchestrator.register_open_position_context(
            symbol,
            entry_date,
            entry_price,
            analyst_signal,
        )

    def clear_open_position_context(self, symbol: str) -> None:
        """Clear entry-thesis memory when a position fully closes."""
        self.orchestrator.clear_open_position_context(symbol)

    def discard_prediction(
        self,
        symbol: str,
        bar_date: str | date | datetime,
        reason: str = "order_not_filled",
    ) -> bool:
        """Discard an entry record when fill simulation does not execute it."""
        discard = getattr(self.orchestrator, "discard_prediction", None)
        if not callable(discard):
            return False
        return bool(discard(symbol, bar_date, reason))

    def macro_node(self, state: TradingState) -> TradingState:
        if _has_error(state):
            return _mark_skipped(state, "macro")
        try:
            started = perf_counter()
            macro_regime = state.get("macro_regime")
            if macro_regime is None:
                get_regime = getattr(self.orchestrator.macro_watcher, "get_regime", None)
                if callable(get_regime):
                    macro_regime = get_regime(state["bar_date"])
                elif "macro_series" in state:
                    macro_regime = self.orchestrator.macro_watcher.evaluate_series(
                        state["macro_series"],
                        as_of_date=state["bar_date"],
                    )
                else:
                    raise ValueError(
                        "macro_node requires macro_regime, macro_watcher.get_regime(), or macro_series."
                    )
            latency_ms = (perf_counter() - started) * 1000.0
            updated = _without_heavy_inputs(state)
            updated["macro_regime"] = macro_regime
            self.orchestrator._log_agent(
                state["bar_date"],
                state["symbol"],
                "macro_watcher",
                macro_regime,
                latency_ms,
            )
            return updated
        except Exception as exc:  # noqa: BLE001 - graph state must capture all node failures.
            return _state_error(state, "macro", exc)

    def analyst_node(self, state: TradingState) -> TradingState:
        if _has_error(state):
            return _mark_skipped(state, "analyst")
        try:
            macro_regime = state.get("macro_regime")
            if macro_regime is None:
                raise ValueError("macro_regime is required before analyst_node.")
            portfolio = _portfolio_view(state)
            analyst_signal = self.orchestrator.analyst.analyze(
                state["market_snapshot"],
                _earnings_input(state),
                state["fundamentals"],
                macro_regime,
                self.orchestrator.open_position_context(
                    state["symbol"],
                    state["bar_date"],
                    portfolio,
                ),
            )
            updated = _without_heavy_inputs(state)
            updated["analyst_signal"] = analyst_signal
            self.orchestrator._log_agent(
                state["bar_date"],
                state["symbol"],
                "analyst",
                analyst_signal,
                getattr(self.orchestrator.analyst, "last_latency_ms", None),
            )
            return updated
        except Exception as exc:  # noqa: BLE001
            return _state_error(state, "analyst", exc)

    def risk_node(self, state: TradingState) -> TradingState:
        if _has_error(state):
            return _mark_skipped(state, "risk")
        try:
            macro_regime = state.get("macro_regime")
            analyst_signal = state.get("analyst_signal")
            if macro_regime is None or analyst_signal is None:
                raise ValueError("macro_regime and analyst_signal are required before risk_node.")
            portfolio = _portfolio_view(state)
            target_pct = _target_position_pct(state, self.orchestrator)
            proposed_position_pct = _estimate_proposed_position_pct(
                self.orchestrator.execution_agent,
                analyst_signal,
                state["market_snapshot"],
                portfolio,
                macro_regime,
                fallback=target_pct,
            )
            risk_decision = self.orchestrator.risk_manager.assess_trade(
                analyst_signal,
                state["market_snapshot"],
                portfolio,
                macro_regime,
                proposed_position_pct if analyst_signal.signal == "BUY" else target_pct,
                state["symbol_sector"],
                state["sector_by_symbol"],
                state["atr_30d_average"],
                state.get("earnings_in_days"),
            )
            updated = _without_heavy_inputs(state)
            updated["risk_decision"] = risk_decision
            updated["risk_portfolio_state"] = getattr(
                self.orchestrator.risk_manager,
                "last_portfolio_state",
                None,
            )
            self.orchestrator._log_agent(
                state["bar_date"],
                state["symbol"],
                "risk_manager",
                risk_decision,
                getattr(self.orchestrator.risk_manager, "last_latency_ms", None),
            )
            self.orchestrator._log_risk_audit(
                state["bar_date"],
                state["symbol"],
                getattr(self.orchestrator.risk_manager, "last_risk_audit", None),
            )
            return updated
        except Exception as exc:  # noqa: BLE001
            return _state_error(state, "risk", exc)

    def execution_node(self, state: TradingState) -> TradingState:
        if _has_error(state):
            return _mark_skipped(state, "execution")
        try:
            macro_regime = state.get("macro_regime")
            analyst_signal = state.get("analyst_signal")
            risk_decision = state.get("risk_decision")
            if macro_regime is None or analyst_signal is None or risk_decision is None:
                raise ValueError("macro_regime, analyst_signal, and risk_decision are required before execution_node.")
            portfolio = _portfolio_view(state)
            execution_order = self.orchestrator.execution_agent.create_order(
                analyst_signal,
                risk_decision,
                state["market_snapshot"],
                portfolio,
                macro_regime,
                trade_stats=portfolio.get_trade_stats(),
                earnings_in_days=state.get("earnings_in_days"),
            )
            updated = _without_heavy_inputs(state)
            updated["execution_order"] = execution_order
            self.orchestrator._log_agent(
                state["bar_date"],
                state["symbol"],
                "execution",
                execution_order,
                None,
            )
            return updated
        except Exception as exc:  # noqa: BLE001
            return _state_error(state, "execution", exc)

    def consensus_node(self, state: TradingState) -> TradingState:
        if _has_error(state):
            updated = _without_heavy_inputs(state)
            updated["decision"] = _fallback_decision(updated, self.orchestrator)
            _copy_decision_outputs(updated, updated["decision"])
            return updated
        try:
            updated = _without_heavy_inputs(state)
            macro_regime = updated.get("macro_regime") or _fallback_macro_regime(updated)
            analyst_signal = updated.get("analyst_signal") or _fallback_analyst_signal(updated)
            risk_decision = updated.get("risk_decision")
            execution_order = updated.get("execution_order")
            if risk_decision is None and analyst_signal.signal == "HOLD":
                risk_decision = _hold_risk_decision("Analyst signal is HOLD; Risk Manager was not invoked.")
            elif risk_decision is None:
                risk_decision = _fallback_risk_decision(updated)
            if execution_order is None and analyst_signal.signal == "HOLD":
                execution_order = _hold_execution_order("Analyst signal is HOLD; Execution Agent was not invoked.")
            elif execution_order is None and not risk_decision.approved:
                execution_order = _hold_execution_order(risk_decision.veto_reason or "Risk Manager rejected the trade.")
            elif execution_order is None:
                execution_order = _fallback_execution_order(updated)
            consensus_action, consensus_score, consensus_details = self.orchestrator._consensus_action(
                analyst_signal,
                risk_decision,
                macro_regime,
            )
            final_action = self.orchestrator._apply_execution_gates(
                consensus_action,
                risk_decision,
                execution_order,
            )
            reasoning_chain = _reasoning_chain(
                updated,
                consensus_action,
                consensus_details,
                _target_position_pct(updated, self.orchestrator),
                self.orchestrator,
            )
            decision = OrchestratorDecision(
                final_action=final_action,
                consensus_score=consensus_score,
                macro_regime=macro_regime,
                analyst_signal=analyst_signal,
                risk_decision=risk_decision,
                execution_order=execution_order,
                reasoning_chain=reasoning_chain,
            )
            updated["decision"] = decision
            _copy_decision_outputs(updated, decision)
            return updated
        except Exception as exc:  # noqa: BLE001
            errored = _state_error(state, "consensus", exc)
            errored["decision"] = _fallback_decision(errored, self.orchestrator)
            _copy_decision_outputs(errored, errored["decision"])
            return _without_heavy_inputs(errored)

    def log_node(self, state: TradingState) -> TradingState:
        decision = state.get("decision")
        if decision is not None:
            if self.orchestrator.logger is None:
                if not self._warned_no_logger:
                    log.warning("No logger configured - decision not persisted.")
                    self._warned_no_logger = True
                return _without_heavy_inputs(state)

            self.orchestrator._log_decision(state["bar_date"], state["symbol"], decision)
        return _without_heavy_inputs(state)


def build_trading_graph(pipeline: LangGraphTradingPipeline) -> GraphBuildResult:
    """Build Macro -> Analyst -> Risk -> optional Execution -> Consensus -> Log."""
    if StateGraph is None:
        return GraphBuildResult(_FallbackCompiledGraph(pipeline), uses_langgraph=False)

    graph = StateGraph(TradingState)
    graph.add_node("macro", pipeline.macro_node)
    graph.add_node("analyst", pipeline.analyst_node)
    graph.add_node("risk", pipeline.risk_node)
    graph.add_node("execution", pipeline.execution_node)
    graph.add_node("consensus", pipeline.consensus_node)
    graph.add_node("log", pipeline.log_node)
    graph.set_entry_point("macro")
    graph.add_edge("macro", "analyst")
    graph.add_conditional_edges(
        "analyst",
        route_after_analyst,
        {
            "risk": "risk",
            "consensus": "consensus",
        },
    )
    graph.add_conditional_edges(
        "risk",
        route_after_risk,
        {
            "execution": "execution",
            "consensus": "consensus",
        },
    )
    graph.add_edge("execution", "consensus")
    graph.add_edge("consensus", "log")
    graph.add_edge("log", END)
    return GraphBuildResult(graph.compile(), uses_langgraph=True)


def graph_metadata(uses_langgraph: bool) -> dict[str, Any]:
    """Static graph metadata stored once per run, not once per bar."""
    return {
        "pipeline_order": ["macro", "analyst", "risk", "execution", "consensus", "log"],
        "langgraph": {
            "nodes": ["macro", "analyst", "risk", "execution", "consensus", "log"],
            "conditional_edges": {
                "analyst": "risk only when AnalystSignal is BUY or SELL",
                "risk": "execution only when RiskDecision.approved is true and size_adjustment > 0",
            },
            "uses_error_state": True,
            "uses_langgraph_package": uses_langgraph,
            "state_contract": {
                "preferred_macro_input": "macro_regime or macro_watcher.get_regime(bar_date)",
                "preferred_earnings_input": "earnings_records",
                "preferred_portfolio_input": "portfolio_snapshot",
            },
        },
    }

def route_after_analyst(state: TradingState) -> Literal["risk", "consensus"]:
    """Run Risk only when Analyst emitted an actionable signal."""
    if _has_error(state):
        return "consensus"
    analyst_signal = state.get("analyst_signal")
    if analyst_signal is None:
        return "consensus"
    if analyst_signal.signal == "HOLD":
        return "consensus"
    return "risk"


def route_after_risk(state: TradingState) -> Literal["execution", "consensus"]:
    """Run execution only when risk approval leaves an executable trade."""
    if _has_error(state):
        return "consensus"
    risk_decision = state.get("risk_decision")
    analyst_signal = state.get("analyst_signal")
    if risk_decision is None or analyst_signal is None:
        return "consensus"
    if not risk_decision.approved or risk_decision.size_adjustment == 0.0:
        return "consensus"
    if analyst_signal.signal == "HOLD":
        return "consensus"
    return "execution"


class _FallbackCompiledGraph:
    """Small local runner with the same node order used when LangGraph is absent."""

    def __init__(self, pipeline: LangGraphTradingPipeline) -> None:
        self.pipeline = pipeline

    def invoke(self, state: Mapping[str, Any]) -> TradingState:
        current = self.pipeline.macro_node(dict(state))
        current = self.pipeline.analyst_node(current)
        if route_after_analyst(current) == "risk":
            current = self.pipeline.risk_node(current)
            if route_after_risk(current) == "execution":
                current = self.pipeline.execution_node(current)
        current = self.pipeline.consensus_node(current)
        return self.pipeline.log_node(current)


class _PortfolioSnapshotAdapter:
    def __init__(self, snapshot: PortfolioSnapshot) -> None:
        self._snapshot = snapshot
        self.positions = dict(snapshot.positions)

    def market_value(self) -> float:
        return self._snapshot.market_value()

    def total_equity(self) -> float:
        return self._snapshot.total_equity

    def get_total_value(self) -> float:
        return self._snapshot.total_equity

    def get_drawdown(self) -> float:
        return self._snapshot.drawdown_pct

    def get_cash(self) -> float:
        return self._snapshot.cash

    def get_trade_stats(self) -> Mapping[str, int | float | None]:
        return self._snapshot.trade_stats


def _normalize_state(state: Mapping[str, Any]) -> TradingState:
    normalized = dict(state)
    if "bar_date" not in normalized:
        raise ValueError("TradingState requires bar_date.")
    normalized["bar_date"] = _date_value(normalized["bar_date"]).isoformat()
    if "portfolio_snapshot" not in normalized and "portfolio" in normalized:
        normalized["portfolio_snapshot"] = PortfolioSnapshot.from_portfolio(normalized["portfolio"])
    return normalized


def _without_heavy_inputs(state: Mapping[str, Any]) -> TradingState:
    updated = dict(state)
    updated.pop("macro_series", None)
    updated.pop("earnings_history", None)
    updated.pop("portfolio", None)
    return updated


def _earnings_input(state: Mapping[str, Any]) -> Any:
    if "earnings_records" in state:
        frame = pd.DataFrame(list(state["earnings_records"]))
        if "reported_at" in frame.columns:
            frame["reported_at"] = pd.to_datetime(frame["reported_at"])
            frame = frame.set_index("reported_at")
        return frame
    if "earnings_history" in state:
        return state["earnings_history"]
    return pd.DataFrame()


def _portfolio_view(state: Mapping[str, Any]) -> Portfolio | _PortfolioSnapshotAdapter:
    snapshot = state.get("portfolio_snapshot")
    if isinstance(snapshot, PortfolioSnapshot):
        return _PortfolioSnapshotAdapter(snapshot)
    portfolio = state.get("portfolio")
    if isinstance(portfolio, Portfolio):
        return portfolio
    raise ValueError("TradingState requires portfolio_snapshot or portfolio.")


def _has_error(state: Mapping[str, Any]) -> bool:
    return bool(state.get("error"))


def _state_error(state: Mapping[str, Any], node: str, exc: Exception) -> TradingState:
    updated = dict(state)
    updated["error"] = f"{type(exc).__name__}: {exc}"
    updated["failed_node"] = node
    return updated


def _mark_skipped(state: TradingState, node: str) -> TradingState:
    updated = _without_heavy_inputs(state)
    skipped = list(updated.get("skipped_nodes", []))
    skipped.append(node)
    updated["skipped_nodes"] = skipped
    return updated



def _estimate_proposed_position_pct(
    execution_agent: Any,
    analyst_signal: AnalystSignal,
    market_snapshot: MarketSnapshot,
    portfolio: Any,
    macro_regime: MacroRegime,
    fallback: float = 0.0,
) -> float:
    estimator = getattr(execution_agent, "estimate_buy_position_pct", None)
    if callable(estimator):
        return float(estimator(analyst_signal, market_snapshot, portfolio, macro_regime))
    return float(fallback)


def _target_position_pct(state: Mapping[str, Any], orchestrator: Orchestrator) -> float:
    value = state.get("target_position_pct")
    if value is None:
        return orchestrator.config.default_target_position_pct
    return float(value)


def _copy_decision_outputs(state: dict[str, Any], decision: OrchestratorDecision) -> None:
    state.update(
        {
            "macro_regime": decision.macro_regime,
            "analyst_signal": decision.analyst_signal,
            "risk_decision": decision.risk_decision,
            "execution_order": decision.execution_order,
            "consensus_score": decision.consensus_score,
            "reasoning_chain": decision.reasoning_chain,
        }
    )


def _fallback_decision(state: Mapping[str, Any], orchestrator: Orchestrator) -> OrchestratorDecision:
    macro_regime = state.get("macro_regime") or _fallback_macro_regime(state)
    analyst_signal = state.get("analyst_signal") or _fallback_analyst_signal(state)
    risk_decision = state.get("risk_decision")
    execution_order = state.get("execution_order")
    if risk_decision is None and analyst_signal.signal == "HOLD":
        risk_decision = _hold_risk_decision("Analyst signal is HOLD; Risk Manager was not invoked.")
    elif risk_decision is None:
        risk_decision = _fallback_risk_decision(state)
    if execution_order is None and analyst_signal.signal == "HOLD":
        execution_order = _hold_execution_order("Analyst signal is HOLD; Execution Agent was not invoked.")
    elif execution_order is None and not risk_decision.approved:
        execution_order = _hold_execution_order(risk_decision.veto_reason or "Risk Manager rejected the trade.")
    elif execution_order is None:
        execution_order = _fallback_execution_order(state)
    reasoning_chain = _reasoning_chain(
        state,
        "HOLD",
        {"decision_reason": "Fallback HOLD because the graph entered error handling."},
        _target_position_pct(state, orchestrator),
        orchestrator,
    )
    return OrchestratorDecision(
        final_action="HOLD",
        consensus_score=0.0,
        macro_regime=macro_regime,
        analyst_signal=analyst_signal,
        risk_decision=risk_decision,
        execution_order=execution_order,
        reasoning_chain=reasoning_chain,
    )


def _fallback_macro_regime(state: Mapping[str, Any]) -> MacroRegime:
    return MacroRegime(
        as_of_date=_date_value(state.get("bar_date")),
        regime="UNCERTAIN",
        confidence=0.0,
        cycle_stage="contraction",
        fed_stance="neutral",
        analyst_buy_threshold=1.0,
        warning_count=1,
        warning_signals=[_error_reason(state)],
        supportive_signals=[],
        metrics={},
        reasoning=f"Fallback UNCERTAIN macro regime because {_error_reason(state)}",
        sectors_to_favor=[],
        sectors_to_avoid=[],
    )


def _fallback_analyst_signal(state: Mapping[str, Any]) -> AnalystSignal:
    return AnalystSignal(
        signal="HOLD",
        confidence=0.0,
        thesis=f"Fallback HOLD because {_error_reason(state)}",
        catalyst="No catalyst evaluated because the graph entered error fallback.",
        invalidation_condition="Re-run the bar once the upstream error is resolved.",
        target_price=None,
        timeframe_days=1,
        supporting_evidence=[
            AnalystEvidence(
                category="macro",
                observation=_error_reason(state),
                implication="The Analyst output is neutralized for this bar.",
            )
        ],
    )


def _fallback_risk_decision(state: Mapping[str, Any]) -> RiskDecision:
    return RiskDecision(
        approved=False,
        size_adjustment=0.0,
        reasoning=f"Fallback veto because {_error_reason(state)}",
        stress_scenario="Backtest continues; no new risk is added for this bar.",
        veto_reason=f"Graph fallback: {_error_reason(state)}",
    )


def _fallback_execution_order(state: Mapping[str, Any]) -> ExecutionOrder:
    return ExecutionOrder(
        action="HOLD",
        quantity=0.0,
        order_type="market",
        limit_price=None,
        sizing_rationale=f"No executable order because {_error_reason(state)}",
        timing_notes="Graph fallback emitted HOLD so the backtest can continue.",
        simulation_mode=True,
    )


def _reasoning_chain(
    state: Mapping[str, Any],
    consensus_action: str,
    consensus_details: Mapping[str, Any],
    target_pct: float,
    orchestrator: Orchestrator,
) -> dict[str, Any]:
    return {
        "error": state.get("error"),
        "failed_node": state.get("failed_node"),
        "skipped_nodes": state.get("skipped_nodes", []),
        "consensus_protocol": {
            "formula": "Analyst direction gated by Macro threshold, Risk approval, and Execution feasibility.",
            "buy_threshold": orchestrator.config.buy_threshold,
            "sell_threshold": orchestrator.config.sell_threshold,
            "consensus_action": consensus_action,
            "details": dict(consensus_details),
        },
        "risk_gate_approved": bool(state.get("risk_decision") and state["risk_decision"].approved),
        "risk_portfolio_state": state.get("risk_portfolio_state"),
        "execution_action": state.get("execution_order").action if state.get("execution_order") else "HOLD",
        "target_position_pct": target_pct,
    }


def _error_reason(state: Mapping[str, Any]) -> str:
    return str(state.get("error") or "no executable upstream output")


def _date_value(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.fromisoformat(str(value)).date()