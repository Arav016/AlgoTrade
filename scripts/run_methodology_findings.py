from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_schema import ExecutionOrder
from agents import AnalystAgent, MacroWatcherAgent, OrchestratorConfig, RiskLimits, RiskManagerAgent
from backtesting import (
    AblationConfig,
    AnalystResponseCache,
    BacktestConfig,
    BacktestFill,
    BacktestResult,
    RiskDecisionResponseCache,
    build_ablation_pipeline,
)
from backtesting.engine import BacktestEngine
from backtesting.run_paths import config_jsonable, default_llm_cache_path, default_market_cache_db, make_run_id, sanitize_path_part
from data.fred_fetcher import DEFAULT_MACRO_SERIES, get_many_macro_series_cached
from data.sqlite_cache import SQLiteCache
from data.yfinance_fetcher import get_fundamentals_cached, get_ohlcv_cached
from decision_logging import DecisionLogger


REGIME_SCALED_LIMITS = RiskLimits()
STATIC_LIMITS = RiskLimits(
    risk_on_hard_limit_multiplier=1.0,
    uncertain_hard_limit_multiplier=1.0,
    risk_off_hard_limit_multiplier=1.0,
)


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    symbols = _parse_symbols(args.symbol or ["AAPL,MSFT,NVDA,TSLA,JPM"])
    sector_by_symbol = _build_sector_map(symbols, args.sector, args.sector_map, args.sector_map_file)
    run_id = args.run_id or make_run_id()
    output_dir = args.output_dir or _methodology_run_dir(symbols, args.start, args.end, run_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    _log(args, f"Loading data for {','.join(symbols)} from {args.start} to {args.end}.")
    cache = SQLiteCache(args.db)
    ohlcv_by_symbol = {
        symbol: get_ohlcv_cached(symbol, args.start, args.end, cache=cache)
        for symbol in symbols
    }
    macro_start = _macro_start(args.start, args.macro_lookback_days)
    macro_series = get_many_macro_series_cached(
        DEFAULT_MACRO_SERIES,
        start=macro_start,
        end=args.end,
        cache=cache,
    )
    fundamentals_by_symbol = (
        {symbol: get_fundamentals_cached(symbol, cache=cache) for symbol in symbols}
        if args.include_fundamentals
        else {symbol: {} for symbol in symbols}
    )

    analyst = AnalystAgent()
    analyst_cache = AnalystResponseCache(args.llm_cache)
    risk_cache = RiskDecisionResponseCache(_risk_llm_cache_path(args.llm_cache))
    backtest_base = {
        "starting_cash": args.cash,
        "market_slippage_bps": args.slippage_bps,
        "commission_per_trade": args.commission,
        "minimum_history": args.minimum_history,
        "target_position_pct": args.target_position_pct,
    }

    scenarios = [
        _Scenario(
            name="regime_scaled_risk",
            risk_limits=REGIME_SCALED_LIMITS,
            fill_simulator=None,
            description="Current system: regime-conditional hard risk limits and honest next-bar fills.",
        ),
        _Scenario(
            name="static_risk_limits",
            risk_limits=STATIC_LIMITS,
            fill_simulator=None,
            description="Static baseline: same base limits, no regime multiplier on hard risk limits.",
        ),
        _Scenario(
            name="leaky_same_bar_close_fill",
            risk_limits=REGIME_SCALED_LIMITS,
            fill_simulator=cheating_same_bar_close_fill,
            description="Leakage calibration: fills at same-bar close with zero slippage.",
        ),
    ]

    results: dict[str, BacktestResult] = {}
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        _log(args, f"Running {scenario.name}: {scenario.description}")
        pipeline = build_ablation_pipeline(
            AblationConfig(scenario.name, use_risk_manager=True, use_macro_watcher=True),
            analyst_agent=analyst,
            macro_watcher=MacroWatcherAgent(series_by_id=macro_series),
            risk_manager=RiskManagerAgent(limits=scenario.risk_limits),
            analyst_cache=analyst_cache,
            risk_cache=risk_cache,
            orchestrator_config=OrchestratorConfig(),
            logger=DecisionLogger(output_dir / f"{scenario.name}_decision_log.db"),
        )
        config_kwargs = dict(backtest_base)
        if scenario.fill_simulator is not None:
            config_kwargs["fill_simulator"] = scenario.fill_simulator
        result = BacktestEngine(
            pipeline,
            BacktestConfig(**config_kwargs),
        ).run_many(
            ohlcv_by_symbol,
            fundamentals_by_symbol=fundamentals_by_symbol,
            sector_by_symbol=sector_by_symbol,
            progress_callback=None if args.quiet else _progress_printer(args.progress_every, scenario.name),
        )
        results[scenario.name] = result
        rows.append(_result_row(scenario, result))

    findings = _finding_rows(results)
    metrics = pd.DataFrame(rows)
    findings_frame = pd.DataFrame(findings)
    metrics_path = output_dir / "methodology_metrics.csv"
    findings_path = output_dir / "methodology_findings.csv"
    json_path = output_dir / "methodology_findings.json"
    config_path = output_dir / "config.json"
    metrics.to_csv(metrics_path, index=False)
    findings_frame.to_csv(findings_path, index=False)
    json_path.write_text(
        json.dumps(
            {
                "metrics": rows,
                "findings": findings,
                "artifacts": {
                    "metrics_csv": str(metrics_path),
                    "findings_csv": str(findings_path),
                },
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    config_path.write_text(
        json.dumps(
            config_jsonable(
                {
                    "symbols": symbols,
                    "start": args.start,
                    "end": args.end,
                    "sector_by_symbol": sector_by_symbol,
                    "cash": args.cash,
                    "slippage_bps": args.slippage_bps,
                    "commission": args.commission,
                    "minimum_history": args.minimum_history,
                    "target_position_pct": args.target_position_pct,
                    "include_fundamentals": args.include_fundamentals,
                    "market_cache_db": args.db,
                    "llm_cache": args.llm_cache,
                    "output_dir": output_dir,
                    "run_id": run_id,
                }
            ),
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

    print("\nScenario metrics")
    print(metrics.to_string(index=False))
    print("\nFindings")
    print(findings_frame.to_string(index=False))
    print(f"\nSaved methodology artifacts to {output_dir}")


def cheating_same_bar_close_fill(
    order: ExecutionOrder,
    current_bar: dict[str, Any] | pd.Series,
    next_bar: dict[str, Any] | pd.Series,
    market_slippage_bps: float = 5.0,
) -> BacktestFill:
    """Deliberate lookahead violation used only to quantify leakage inflation."""
    if order.action == "HOLD":
        return BacktestFill(False, "HOLD", 0.0, None, "No order submitted.")
    close = _bar_value(current_bar, "close")
    return BacktestFill(
        filled=True,
        action=order.action,
        quantity=order.quantity,
        fill_price=float(close),
        reason="CHEATING - same-bar close, zero slippage; leakage calibration only.",
    )


class _Scenario:
    def __init__(self, name: str, risk_limits: RiskLimits, fill_simulator: Any, description: str) -> None:
        self.name = name
        self.risk_limits = risk_limits
        self.fill_simulator = fill_simulator
        self.description = description


def _result_row(scenario: _Scenario, result: BacktestResult) -> dict[str, Any]:
    exposure = _exposure_stats(result.equity_curve)
    return {
        "scenario": scenario.name,
        "description": scenario.description,
        "sharpe": result.metrics.sharpe,
        "sortino": result.metrics.sortino,
        "max_drawdown_pct": result.metrics.max_drawdown,
        "annual_return_pct": result.metrics.annual_return,
        "total_return_pct": result.metrics.total_return,
        "win_rate_pct": result.metrics.win_rate,
        "total_trades": result.metrics.total_trades,
        "ending_equity": result.metrics.ending_equity,
        "average_exposure_pct": exposure["average_exposure_pct"],
        "maximum_exposure_pct": exposure["maximum_exposure_pct"],
    }


def _finding_rows(results: dict[str, BacktestResult]) -> list[dict[str, Any]]:
    regime = results["regime_scaled_risk"].metrics
    static = results["static_risk_limits"].metrics
    leaky = results["leaky_same_bar_close_fill"].metrics
    drawdown_reduction = None
    if static.max_drawdown > 0:
        drawdown_reduction = ((static.max_drawdown - regime.max_drawdown) / static.max_drawdown) * 100.0
    sharpe_inflation = None
    if regime.sharpe != 0:
        sharpe_inflation = ((leaky.sharpe - regime.sharpe) / abs(regime.sharpe)) * 100.0
    return [
        {
            "finding": "drawdown_reduction_vs_static_risk_limits",
            "regime_scaled_max_drawdown_pct": regime.max_drawdown,
            "static_max_drawdown_pct": static.max_drawdown,
            "reduction_pct": drawdown_reduction,
            "formula": "(static_dd - regime_dd) / static_dd * 100",
        },
        {
            "finding": "sharpe_overstatement_from_same_bar_close_leakage",
            "honest_sharpe": regime.sharpe,
            "leaky_sharpe": leaky.sharpe,
            "inflation_pct": sharpe_inflation,
            "formula": "(leaky_sharpe - honest_sharpe) / abs(honest_sharpe) * 100",
        },
    ]


def _exposure_stats(equity_curve: pd.DataFrame) -> dict[str, float]:
    if equity_curve.empty or "total_equity" not in equity_curve or "cash" not in equity_curve:
        return {"average_exposure_pct": 0.0, "maximum_exposure_pct": 0.0}
    equity = pd.to_numeric(equity_curve["total_equity"], errors="coerce")
    cash = pd.to_numeric(equity_curve["cash"], errors="coerce")
    exposure = ((equity - cash) / equity).where(equity > 0).dropna().clip(lower=0.0)
    if exposure.empty:
        return {"average_exposure_pct": 0.0, "maximum_exposure_pct": 0.0}
    return {
        "average_exposure_pct": float(exposure.mean()),
        "maximum_exposure_pct": float(exposure.max()),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run methodology checks for regime-scaled risk and lookahead leakage.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--symbol", action="append", default=None, help="Ticker(s). Use comma-separated values or repeat --symbol.")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--sector", default="Technology", help="Default sector for symbols not listed in --sector-map.")
    parser.add_argument("--sector-map", action="append", default=[], help="Sector mapping as SYMBOL:Sector or SYMBOL=Sector. Repeat or comma-separate.")
    parser.add_argument("--sector-map-file", type=Path, default=None)
    parser.add_argument("--cash", type=float, default=100_000.0)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--commission", type=float, default=0.0)
    parser.add_argument("--minimum-history", type=int, default=50)
    parser.add_argument("--target-position-pct", type=float, default=None)
    parser.add_argument("--include-fundamentals", action="store_true")
    parser.add_argument("--db", type=Path, default=default_market_cache_db())
    parser.add_argument("--llm-cache", type=Path, default=default_llm_cache_path())
    parser.add_argument("--macro-lookback-days", type=int, default=800)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--progress-every", type=int, default=50)
    return parser


def _parse_symbols(raw_values: list[str]) -> tuple[str, ...]:
    symbols: list[str] = []
    seen: set[str] = set()
    for raw_value in raw_values:
        for part in str(raw_value).split(","):
            symbol = part.strip().upper()
            if not symbol or symbol in seen:
                continue
            seen.add(symbol)
            symbols.append(symbol)
    if not symbols:
        raise ValueError("At least one --symbol is required.")
    return tuple(symbols)


def _build_sector_map(
    symbols: tuple[str, ...],
    default_sector: str,
    raw_values: list[str],
    sector_map_file: Path | None,
) -> dict[str, str]:
    sector_map = {symbol: default_sector for symbol in symbols}
    if sector_map_file is not None:
        loaded = json.loads(Path(sector_map_file).read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("--sector-map-file must contain a JSON object.")
        for symbol, sector in loaded.items():
            sector_map[_normalize_symbol(symbol)] = _normalize_sector(sector)
    for raw_value in raw_values or []:
        for item in str(raw_value).split(","):
            item = item.strip()
            if not item:
                continue
            separator = ":" if ":" in item else "=" if "=" in item else None
            if separator is None:
                raise ValueError("Sector mappings must use SYMBOL:Sector or SYMBOL=Sector format.")
            symbol, sector = item.split(separator, 1)
            sector_map[_normalize_symbol(symbol)] = _normalize_sector(sector)
    unknown = sorted(set(sector_map) - set(symbols))
    if unknown:
        raise ValueError(f"Sector map contains unknown symbol(s): {unknown}")
    return sector_map


def _normalize_symbol(value: object) -> str:
    symbol = str(value).strip().upper()
    if not symbol:
        raise ValueError("symbol cannot be empty")
    return symbol


def _normalize_sector(value: object) -> str:
    sector = str(value).strip()
    if not sector:
        raise ValueError("sector cannot be empty")
    return sector


def _macro_start(start: str, lookback_days: int) -> str:
    return (date.fromisoformat(start) - timedelta(days=max(0, int(lookback_days)))).isoformat()


def _risk_llm_cache_path(analyst_cache: Path) -> Path:
    return Path(analyst_cache).with_name("risk_manager_llm_cache.json")


def _methodology_run_dir(symbols: tuple[str, ...], start: str, end: str, run_id: str) -> Path:
    symbol_key = sanitize_path_part("_".join(symbols))
    range_key = f"{sanitize_path_part(start)}_to_{sanitize_path_part(end)}"
    return Path("data/cache/runs/methodology") / symbol_key / range_key / sanitize_path_part(run_id)


def _bar_value(bar: dict[str, Any] | pd.Series, key: str) -> Any:
    for candidate in (key, key.lower(), key.upper(), key.title()):
        if candidate in bar:
            return bar[candidate]
    raise KeyError(f"bar is missing {key!r}")


def _progress_printer(progress_every: int, scenario_name: str):
    every = max(1, int(progress_every))

    def callback(event: dict[str, Any]) -> None:
        if event.get("event") == "backtest_started":
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {scenario_name}: started {event.get('bars')} bars.", flush=True)
        elif event.get("event") == "bar_finished" and int(event.get("bar_index", 0)) % every == 0:
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] {scenario_name}: "
                f"bar {event.get('bar_index')}/{event.get('total_bars')} "
                f"{event.get('symbol')} {event.get('bar_date')} "
                f"final={event.get('final_action')} filled={event.get('filled')} "
                f"equity={float(event.get('equity', 0.0)):.2f}",
                flush=True,
            )
        elif event.get("event") == "backtest_finished":
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] {scenario_name}: finished "
                f"trades={event.get('trades')} sharpe={float(event.get('sharpe', 0.0)):.2f} "
                f"max_dd={float(event.get('max_drawdown', 0.0)):.2%}.",
                flush=True,
            )

    return callback


def _log(args: argparse.Namespace, message: str) -> None:
    if args.quiet:
        return
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


if __name__ == "__main__":
    main()
