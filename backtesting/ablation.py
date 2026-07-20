from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from agent_schema import AnalystSignal, ExecutionOrder, MacroRegime, MarketSnapshot, RiskDecision
from agents import LangGraphTradingPipeline, Orchestrator, OrchestratorConfig
from decision_logging import DecisionLogger
from agents.execution import ExecutionAgent
from agents.macro_watcher import MacroWatcherAgent
from agents.risk_manager import RiskManagerAgent, _effective_risk_thresholds, _risk_audit_payload
from portfolio.tracker import Portfolio

from .engine import BacktestConfig, BacktestEngine, BacktestResult


@dataclass(frozen=True)
class AblationConfig:
    """One scientific comparison configuration."""

    name: str
    use_risk_manager: bool
    use_macro_watcher: bool



DEFAULT_ABLATIONS = (
    AblationConfig("1_analyst_only", use_risk_manager=False, use_macro_watcher=False),
    AblationConfig("2_analyst_risk", use_risk_manager=True, use_macro_watcher=False),
    AblationConfig("3_full_system", use_risk_manager=True, use_macro_watcher=True),
)


class AnalystResponseCache:
    """Small prompt-response cache to avoid repeated Analyst LLM calls."""

    def __init__(self, cache_path: str | Path | None = None) -> None:
        self.cache_path = Path(cache_path) if cache_path else None
        self._memory: dict[str, str] = {}
        if self.cache_path is not None and self.cache_path.exists():
            self._memory.update(_load_json_mapping(self.cache_path))

    def get(self, key: str) -> AnalystSignal | None:
        raw = self._memory.get(key)
        if raw is None:
            return None
        return AnalystSignal.model_validate_json(raw)

    def set(self, key: str, signal: AnalystSignal) -> None:
        self._memory[key] = signal.model_dump_json()
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            _write_json_mapping(self.cache_path, self._memory)


class RiskDecisionResponseCache:
    """Small prompt-response cache for Risk Manager LLM judgment calls."""

    def __init__(self, cache_path: str | Path | None = None) -> None:
        self.cache_path = Path(cache_path) if cache_path else None
        self._memory: dict[str, str] = {}
        if self.cache_path is not None and self.cache_path.exists():
            self._memory.update(_load_json_mapping(self.cache_path))

    def get(self, key: str) -> RiskDecision | None:
        raw = self._memory.get(key)
        if raw is None:
            return None
        return RiskDecision.model_validate_json(raw)

    def set(self, key: str, decision: RiskDecision) -> None:
        self._memory[key] = decision.model_dump_json()
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            _write_json_mapping(self.cache_path, self._memory)


class CachedRiskManagerAgent:
    """Cache wrapper around the Risk Manager LLM judgment layer."""

    def __init__(self, delegate: Any, cache: RiskDecisionResponseCache | None = None) -> None:
        self.delegate = delegate
        self.cache = cache or RiskDecisionResponseCache()
        self.last_latency_ms: float | None = None
        self.last_portfolio_state: dict[str, Any] | None = None
        self.last_risk_audit: dict[str, Any] | None = None

    def assess_trade(
        self,
        analyst_signal,
        market_snapshot,
        portfolio,
        macro_regime,
        target_position_pct,
        symbol_sector,
        sector_by_symbol,
        atr_30d_average,
        earnings_in_days=None,
    ) -> RiskDecision:
        if analyst_signal.signal != "BUY":
            decision = self.delegate.assess_trade(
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
            self.last_latency_ms = getattr(self.delegate, "last_latency_ms", None)
            self.last_portfolio_state = getattr(self.delegate, "last_portfolio_state", None)
            self.last_risk_audit = getattr(self.delegate, "last_risk_audit", None)
            return decision

        portfolio_state = self.delegate._portfolio_state(
            market_snapshot,
            portfolio,
            target_position_pct,
            symbol_sector,
            sector_by_symbol,
            atr_30d_average,
        )
        effective_limits = _effective_risk_thresholds(self.delegate.limits, macro_regime)
        portfolio_state["regime"] = effective_limits["regime"]
        portfolio_state["regime_hard_limit_multiplier"] = effective_limits["regime_hard_limit_multiplier"]
        self.last_portfolio_state = dict(portfolio_state)
        hard_veto = self.delegate._check_hard_rules(
            market_snapshot,
            symbol_sector,
            portfolio_state,
            earnings_in_days,
            effective_limits,
        )
        if hard_veto is not None:
            self.last_latency_ms = 0.0
            self.last_risk_audit = _risk_audit_payload(
                analyst_signal,
                portfolio_state,
                effective_limits,
                earnings_in_days,
                hard_veto,
                "python_hard_rule",
            )
            return hard_veto

        context = self.delegate.build_context(
            analyst_signal,
            market_snapshot,
            macro_regime,
            portfolio_state,
            earnings_in_days,
            effective_limits,
        )
        key = hashlib.sha256(context.encode("utf-8")).hexdigest()
        cached = self.cache.get(key)
        if cached is not None:
            self.last_latency_ms = 0.0
            self.last_risk_audit = _risk_audit_payload(
                analyst_signal,
                portfolio_state,
                effective_limits,
                earnings_in_days,
                cached,
                "llm_judgment_cache",
            )
            return cached
        decision = self.delegate.run(context)
        if decision.approved and decision.veto_reason:
            decision = decision.model_copy(update={"veto_reason": None})
        self.cache.set(key, decision)
        self.last_latency_ms = getattr(self.delegate, "last_latency_ms", None)
        self.last_risk_audit = _risk_audit_payload(
            analyst_signal,
            portfolio_state,
            effective_limits,
            earnings_in_days,
            decision,
            "llm_judgment",
        )
        return decision

class CachedAnalystAgent:
    """Cache wrapper around the real AnalystAgent interface."""

    def __init__(self, delegate: Any, cache: AnalystResponseCache | None = None) -> None:
        self.delegate = delegate
        self.cache = cache or AnalystResponseCache()
        self.last_latency_ms: float | None = None

    def analyze(
        self,
        market_snapshot: MarketSnapshot,
        earnings_history: pd.DataFrame,
        fundamentals: Mapping[str, Any],
        macro_regime: MacroRegime,
        open_position: Any | None = None,
    ) -> AnalystSignal:
        context = self.delegate.build_context(
            market_snapshot,
            earnings_history,
            fundamentals,
            macro_regime,
            open_position,
        )
        key = hashlib.sha256(context.encode("utf-8")).hexdigest()
        cached = self.cache.get(key)
        if cached is not None:
            self.last_latency_ms = 0.0
            return cached
        signal = self.delegate.run(context)
        signal = self.delegate._apply_macro_confidence_gate(signal, macro_regime)
        self.cache.set(key, signal)
        self.last_latency_ms = getattr(self.delegate, "last_latency_ms", None)
        return signal


class NullMacroWatcher:
    """Permissive macro watcher used to remove macro contribution."""

    def get_regime(self, as_of_date) -> MacroRegime:
        return _neutral_macro_regime(as_of_date)

    def evaluate_series(self, series_by_id, as_of_date=None) -> MacroRegime:
        return self.get_regime(as_of_date)


class NullRiskManager:
    """Pass-through risk manager used to isolate Analyst contribution."""

    last_latency_ms = 0.0

    def assess_trade(
        self,
        analyst_signal,
        market_snapshot,
        portfolio,
        macro_regime,
        target_position_pct,
        symbol_sector,
        sector_by_symbol,
        atr_30d_average,
        earnings_in_days=None,
    ) -> RiskDecision:
        if analyst_signal.signal == "HOLD":
            return RiskDecision(
                approved=False,
                size_adjustment=0.0,
                reasoning="Null risk manager passes through HOLD.",
                stress_scenario="No new risk.",
                veto_reason="Analyst signal is HOLD.",
            )
        return RiskDecision(
            approved=True,
            size_adjustment=1.0,
            reasoning="Null risk manager approved pass-through signal.",
            stress_scenario="No risk filtering applied in this ablation.",
            veto_reason=None,
        )


def build_ablation_pipeline(
    config: AblationConfig,
    analyst_agent: Any,
    macro_watcher: Any | None = None,
    risk_manager: Any | None = None,
    execution_agent: Any | None = None,
    analyst_cache: AnalystResponseCache | None = None,
    risk_cache: RiskDecisionResponseCache | None = None,
    orchestrator_config: OrchestratorConfig | None = None,
    logger: DecisionLogger | None = None,
) -> LangGraphTradingPipeline:
    """Wire a LangGraph pipeline with null agents where the ablation disables them."""
    base_config = orchestrator_config or OrchestratorConfig()

    analyst = CachedAnalystAgent(analyst_agent, analyst_cache)
    macro = macro_watcher if config.use_macro_watcher else NullMacroWatcher()
    raw_risk = risk_manager if config.use_risk_manager else NullRiskManager()
    if config.use_risk_manager:
        raw_risk = raw_risk or RiskManagerAgent()
        risk = (
            CachedRiskManagerAgent(raw_risk, risk_cache)
            if risk_cache is not None and _supports_risk_judgment_cache(raw_risk)
            else raw_risk
        )
    else:
        risk = raw_risk
    orchestrator = Orchestrator(
        macro_watcher=macro or MacroWatcherAgent(),
        analyst=analyst,
        risk_manager=risk,
        execution_agent=execution_agent or ExecutionAgent(),
        logger=logger,
        config=base_config,
    )
    return LangGraphTradingPipeline(orchestrator)


def _supports_risk_judgment_cache(candidate: Any) -> bool:
    required = ("_portfolio_state", "_check_hard_rules", "build_context", "run")
    return all(callable(getattr(candidate, name, None)) for name in required)


class AblationRunner:
    """Run identical data through multiple agent configurations."""

    def __init__(
        self,
        pipeline_factory: Callable[[AblationConfig], LangGraphTradingPipeline],
        backtest_config: BacktestConfig | None = None,
        configs: tuple[AblationConfig, ...] = DEFAULT_ABLATIONS,
    ) -> None:
        self.pipeline_factory = pipeline_factory
        self.backtest_config = backtest_config or BacktestConfig()
        self.configs = configs

    def run(
        self,
        symbol: str,
        ohlcv: pd.DataFrame,
        fundamentals: Mapping[str, Any] | None = None,
        earnings_records: list[Mapping[str, Any]] | None = None,
        symbol_sector: str = "UNKNOWN",
        sector_by_symbol: Mapping[str, str] | None = None,
        progress_callback: Callable[[AblationConfig, Mapping[str, Any]], None] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, BacktestResult]]:
        results: dict[str, BacktestResult] = {}
        rows: list[dict[str, Any]] = []
        for config in self.configs:
            result = self._run_config(
                config,
                progress_callback,
                lambda engine, callback: engine.run(
                    symbol,
                    ohlcv,
                    fundamentals=fundamentals,
                    earnings_records=earnings_records,
                    symbol_sector=symbol_sector,
                    sector_by_symbol=sector_by_symbol,
                    progress_callback=callback,
                ),
            )
            results[config.name] = result
            rows.append(_result_row(config, result))
        return pd.DataFrame(rows), results

    def run_many(
        self,
        ohlcv_by_symbol: Mapping[str, pd.DataFrame],
        fundamentals_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
        earnings_records_by_symbol: Mapping[str, list[Mapping[str, Any]]] | None = None,
        sector_by_symbol: Mapping[str, str] | None = None,
        progress_callback: Callable[[AblationConfig, Mapping[str, Any]], None] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, BacktestResult]]:
        """Run each ablation config across several symbols with one shared portfolio."""
        if not ohlcv_by_symbol:
            raise ValueError("ohlcv_by_symbol must contain at least one symbol.")

        normalized_ohlcv = {
            str(symbol).strip().upper(): frame
            for symbol, frame in ohlcv_by_symbol.items()
        }
        sector_lookup = {
            str(symbol).strip().upper(): str(sector).strip()
            for symbol, sector in (sector_by_symbol or {}).items()
        }
        results: dict[str, BacktestResult] = {}
        rows: list[dict[str, Any]] = []
        for config in self.configs:
            result = self._run_config(
                config,
                progress_callback,
                lambda engine, callback: engine.run_many(
                    normalized_ohlcv,
                    fundamentals_by_symbol=fundamentals_by_symbol,
                    earnings_records_by_symbol=earnings_records_by_symbol,
                    sector_by_symbol=sector_lookup,
                    progress_callback=callback,
                ),
            )
            results[config.name] = result
            rows.append(_result_row(config, result))
        return pd.DataFrame(rows), results

    def _run_config(
        self,
        config: AblationConfig,
        progress_callback: Callable[[AblationConfig, Mapping[str, Any]], None] | None,
        runner: Callable[[BacktestEngine, Callable[[Mapping[str, Any]], None] | None], BacktestResult],
    ) -> BacktestResult:
        if progress_callback is not None:
            progress_callback(config, {"event": "ablation_config_started", "strategy": config.name})
        engine = BacktestEngine(
            self.pipeline_factory(config),
            config=self.backtest_config,
        )
        result = runner(
            engine,
            (lambda event, config=config: progress_callback(config, event))
            if progress_callback is not None
            else None,
        )
        if progress_callback is not None:
            progress_callback(
                config,
                {
                    "event": "ablation_config_finished",
                    "strategy": config.name,
                    "trades": result.metrics.total_trades,
                    "sharpe": result.metrics.sharpe,
                    "max_drawdown": result.metrics.max_drawdown,
                    "ending_equity": result.metrics.ending_equity,
                },
            )
        return result


def _result_row(config: AblationConfig, result: BacktestResult) -> dict[str, Any]:
    return {
        "strategy": config.name,
        "sharpe": result.metrics.sharpe,
        "sortino": result.metrics.sortino,
        "max_drawdown": -result.metrics.max_drawdown,
        "annual_return": result.metrics.annual_return,
        "win_rate": result.metrics.win_rate,
        "trades": result.metrics.total_trades,
        "ending_equity": result.metrics.ending_equity,
    }


def _neutral_macro_regime(as_of_date: Any) -> MacroRegime:
    return MacroRegime(
        as_of_date=pd.Timestamp(as_of_date).date(),
        regime="RISK_ON",
        confidence=0.0,
        cycle_stage="expansion",
        fed_stance="neutral",
        analyst_buy_threshold=0.0,
        warning_count=0,
        warning_signals=[],
        supportive_signals=[],
        metrics={},
        reasoning="Null macro watcher: no macro filtering applied.",
        sectors_to_favor=[],
        sectors_to_avoid=[],
    )


def _load_json_mapping(path: Path) -> dict[str, str]:
    import json

    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return {}
    return {str(key): str(value) for key, value in loaded.items()}


def _write_json_mapping(path: Path, values: Mapping[str, str]) -> None:
    import json

    path.write_text(json.dumps(dict(values), sort_keys=True), encoding="utf-8")
