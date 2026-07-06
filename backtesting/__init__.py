"""Backtesting helpers, engine, and ablation study tools."""

from .ablation import (
    AblationConfig,
    AblationRunner,
    AnalystResponseCache,
    CachedAnalystAgent,
    CachedRiskManagerAgent,
    DEFAULT_ABLATIONS,
    NullMacroWatcher,
    NullRiskManager,
    RiskDecisionResponseCache,
    build_ablation_pipeline,
)
from .engine import (
    BacktestConfig,
    BacktestEngine,
    BacktestEvent,
    BacktestMetrics,
    BacktestResult,
    compute_backtest_metrics,
)
from .fill_simulator import BacktestFill, simulate_order_fill
from .position_manager import PositionExitConfig, PositionExitRecommendation, PositionManager

__all__ = [
    "AblationConfig",
    "AblationRunner",
    "AnalystResponseCache",
    "BacktestConfig",
    "BacktestEngine",
    "BacktestEvent",
    "BacktestFill",
    "BacktestMetrics",
    "BacktestResult",
    "CachedAnalystAgent",
    "CachedRiskManagerAgent",
    "DEFAULT_ABLATIONS",
    "NullMacroWatcher",
    "NullRiskManager",
    "PositionExitConfig",
    "PositionExitRecommendation",
    "PositionManager",
    "RiskDecisionResponseCache",
    "build_ablation_pipeline",
    "compute_backtest_metrics",
    "simulate_order_fill",
]