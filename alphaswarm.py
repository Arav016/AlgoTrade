from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import typer

from agents import AnalystAgent, MacroWatcherAgent, OrchestratorConfig
from backtesting import (
    AblationConfig,
    AblationRunner,
    AnalystResponseCache,
    BacktestConfig,
    BacktestEngine,
    DEFAULT_ABLATIONS,
    RiskDecisionResponseCache,
    build_ablation_pipeline,
)
from data.fred_fetcher import DEFAULT_MACRO_SERIES, get_many_macro_series_cached
from data.sqlite_cache import SQLiteCache
from data.yfinance_fetcher import get_fundamentals_cached, get_ohlcv_cached
from backtesting.run_paths import default_llm_cache_path, default_market_cache_db
from decision_logging import DecisionLogger
from paper_trading import AlpacaAPIError, AlpacaPaperClient, PaperTradingConfig, PaperTradingRunner

app = typer.Typer(help="AlphaSwarm research, backtesting, and paper-trading CLI.")


def _load_market_inputs(
    symbol: str,
    start: str,
    end: str,
    cache_db: Path,
    include_fundamentals: bool,
    macro_lookback_days: int = 800,
) -> tuple[pd.DataFrame, dict[str, Any], MacroWatcherAgent]:
    cache = SQLiteCache(cache_db)
    ohlcv = get_ohlcv_cached(symbol, start, end, cache=cache)
    macro_start = _macro_start(start, macro_lookback_days)
    macro_series = get_many_macro_series_cached(
        DEFAULT_MACRO_SERIES,
        start=macro_start,
        end=end,
        cache=cache,
    )
    fundamentals = get_fundamentals_cached(symbol, cache=cache) if include_fundamentals else {}
    return ohlcv, fundamentals, MacroWatcherAgent(series_by_id=macro_series)





def _risk_llm_cache_path(analyst_cache: Path) -> Path:
    return Path(analyst_cache).with_name("risk_manager_llm_cache.json")


def _macro_start(start: str, lookback_days: int) -> str:
    return (date.fromisoformat(start) - timedelta(days=max(0, int(lookback_days)))).isoformat()


def _decision_db_for_config(base_path: Path, config_name: str) -> Path:
    safe_name = "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in config_name)
    return base_path.with_name(f"{base_path.stem}_{safe_name}{base_path.suffix or '.db'}")
def _parse_sector_map(values: list[str]) -> dict[str, str]:
    sectors: dict[str, str] = {}
    for value in values:
        if ":" not in value:
            raise typer.BadParameter("Sector values must use SYMBOL:Sector format.")
        symbol, sector = value.split(":", 1)
        symbol_key = symbol.strip().upper()
        sector_name = sector.strip()
        if not symbol_key or not sector_name:
            raise typer.BadParameter("Sector values must use SYMBOL:Sector format.")
        sectors[symbol_key] = sector_name
    return sectors


def _paper_macro_watcher(cache_db: Path, lookback_days: int) -> MacroWatcherAgent:
    today = date.today()
    start = (today - timedelta(days=max(lookback_days, 800))).isoformat()
    end = (today + timedelta(days=1)).isoformat()
    cache = SQLiteCache(cache_db)
    macro_series = get_many_macro_series_cached(
        DEFAULT_MACRO_SERIES,
        start=start,
        end=end,
        cache=cache,
    )
    return MacroWatcherAgent(series_by_id=macro_series)
def _print_table(frame: pd.DataFrame) -> None:
    if frame.empty:
        typer.echo("No rows to display.")
        return
    typer.echo(frame.to_string(index=False))


@app.command()
def backtest(
    symbol: str = typer.Option("AAPL", help="Ticker to backtest."),
    start: str = typer.Option(..., help="Start date, YYYY-MM-DD."),
    end: str = typer.Option(..., help="End date, YYYY-MM-DD."),
    sector: str = typer.Option("Technology", help="Sector label for risk checks."),
    cash: float = typer.Option(100_000.0, help="Starting cash."),
    cache_db: Path = typer.Option(default_market_cache_db(), help="SQLite market-data cache."),
    decision_db: Path = typer.Option(Path("data/cache/logs/decisions.db"), help="Decision logging DB."),
    llm_cache: Path = typer.Option(default_llm_cache_path(), help="Analyst LLM cache."),
    output: Path = typer.Option(Path("data/cache/runs/backtest/latest_metrics.csv"), help="Metrics CSV output."),
    weights_output: Path = typer.Option(Path("data/cache/runs/backtest/latest_agent_weight_history.csv"), help="Weight-history CSV output."),
    include_fundamentals: bool = typer.Option(False, help="Opt in to current yfinance fundamentals. Disabled by default to avoid lookahead bias in historical tests."),
    macro_lookback_days: int = typer.Option(800, help="Extra FRED macro history loaded before the backtest start date."),
) -> None:
    """Run one full-system historical backtest."""
    ohlcv, fundamentals, macro_watcher = _load_market_inputs(
        symbol,
        start,
        end,
        cache_db,
        include_fundamentals,
        macro_lookback_days,
    )
    logger = DecisionLogger(decision_db)
    pipeline = build_ablation_pipeline(
        AblationConfig("full_system", True, True, True),
        analyst_agent=AnalystAgent(),
        macro_watcher=macro_watcher,
        analyst_cache=AnalystResponseCache(llm_cache),
        risk_cache=RiskDecisionResponseCache(_risk_llm_cache_path(llm_cache)),
        orchestrator_config=OrchestratorConfig(),
        logger=logger,
    )
    result = BacktestEngine(
        pipeline,
        BacktestConfig(starting_cash=cash),
    ).run(
        symbol,
        ohlcv,
        fundamentals=fundamentals,
        symbol_sector=sector,
        sector_by_symbol={symbol.upper(): sector},
    )
    row = pd.DataFrame(
        [
            {
                "strategy": "full_system",
                "symbol": result.symbol,
                "sharpe": result.metrics.sharpe,
                "sortino": result.metrics.sortino,
                "max_drawdown": -result.metrics.max_drawdown,
                "annual_return": result.metrics.annual_return,
                "win_rate": result.metrics.win_rate,
                "trades": result.metrics.total_trades,
                "ending_equity": result.metrics.ending_equity,
                "total_return": result.metrics.total_return,
            }
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(output, index=False)
    logger.export_agent_weight_history_csv(weights_output)
    _print_table(row)
    typer.echo(f"Saved metrics to {output}")
    typer.echo(f"Saved weight history to {weights_output}")


@app.command()
def ablation(
    symbol: str = typer.Option("AAPL", help="Ticker to backtest."),
    start: str = typer.Option(..., help="Start date, YYYY-MM-DD."),
    end: str = typer.Option(..., help="End date, YYYY-MM-DD."),
    sector: str = typer.Option("Technology", help="Sector label for risk checks."),
    cash: float = typer.Option(100_000.0, help="Starting cash."),
    cache_db: Path = typer.Option(default_market_cache_db(), help="SQLite market-data cache."),
    llm_cache: Path = typer.Option(default_llm_cache_path(), help="Analyst LLM cache."),
    output: Path = typer.Option(Path("data/cache/runs/ablation/latest_ablation_results.csv"), help="Ablation CSV output."),
    include_fundamentals: bool = typer.Option(False, help="Opt in to current yfinance fundamentals. Disabled by default to avoid lookahead bias in historical tests."),
    decision_db: Path = typer.Option(Path("data/cache/runs/ablation/ablation_decisions.db"), help="Base SQLite decision log path. One DB is created per ablation config."),
    macro_lookback_days: int = typer.Option(800, help="Extra FRED macro history loaded before the backtest start date."),
) -> None:
    """Run all four ablation configurations on identical data."""
    ohlcv, fundamentals, macro_watcher = _load_market_inputs(
        symbol,
        start,
        end,
        cache_db,
        include_fundamentals,
        macro_lookback_days,
    )
    analyst = AnalystAgent()
    analyst_cache = AnalystResponseCache(llm_cache)

    def factory(config: AblationConfig):
        return build_ablation_pipeline(
            config,
            analyst_agent=analyst,
            macro_watcher=macro_watcher,
            analyst_cache=analyst_cache,
            risk_cache=RiskDecisionResponseCache(_risk_llm_cache_path(llm_cache)),
            orchestrator_config=OrchestratorConfig(),
            logger=DecisionLogger(_decision_db_for_config(decision_db, config.name)),
        )

    table, _ = AblationRunner(
        factory,
        backtest_config=BacktestConfig(starting_cash=cash),
        configs=DEFAULT_ABLATIONS,
    ).run(
        symbol,
        ohlcv,
        fundamentals=fundamentals,
        symbol_sector=sector,
        sector_by_symbol={symbol.upper(): sector},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    _print_table(table)
    typer.echo(f"Saved ablation results to {output}")


@app.command()
def results(
    metrics_csv: Path = typer.Option(Path("data/cache/runs/ablation/latest_ablation_results.csv"), help="Metrics CSV to display."),
    decision_db: Path = typer.Option(Path("data/cache/logs/decisions.db"), help="Decision logging DB."),
    show_weights: bool = typer.Option(True, help="Show latest adaptive weight snapshot if available."),
) -> None:
    """Show latest saved backtest or ablation metrics."""
    if metrics_csv.exists():
        _print_table(pd.read_csv(metrics_csv))
    else:
        typer.echo(f"No metrics CSV found at {metrics_csv}")

    if show_weights and decision_db.exists():
        weights = DecisionLogger(decision_db).get_agent_weight_history()
        if not weights.empty:
            typer.echo("\nLatest agent weights:")
            _print_table(weights.tail(1))


@app.command()
def paper(
    ticker: list[str] = typer.Option(["AAPL"], "--ticker", "-t", help="Ticker to paper trade. Repeat for multiple tickers."),
    sector: list[str] = typer.Option([], "--sector", help="Sector mapping as SYMBOL:Sector. Repeat as needed."),
    cache_db: Path = typer.Option(default_market_cache_db(), help="SQLite market-data cache."),
    decision_db: Path = typer.Option(Path("data/cache/runs/paper/paper_decisions.db"), help="Paper decision logging DB."),
    llm_cache: Path = typer.Option(default_llm_cache_path(), help="Analyst LLM cache."),
    lookback_days: int = typer.Option(120, help="Daily OHLCV lookback used for indicators."),
    include_fundamentals: bool = typer.Option(False, help="Opt in to current yfinance fundamentals before each paper decision."),
    loop: bool = typer.Option(False, "--loop", help="Run daily at 9:35 AM ET instead of one immediate cycle."),
) -> None:
    """Run Alpaca paper trading after RUN_ALPACA_PAPER_TRADING=1 is set."""
    try:
        client = AlpacaPaperClient.from_env(require_enabled=True)
        tickers = tuple(dict.fromkeys(item.strip().upper() for item in ticker if item.strip()))
        sectors = _parse_sector_map(sector)
        logger = DecisionLogger(decision_db)
        pipeline = build_ablation_pipeline(
            AblationConfig("paper_full_system", True, True, True),
            analyst_agent=AnalystAgent(),
            macro_watcher=_paper_macro_watcher(cache_db, lookback_days),
            analyst_cache=AnalystResponseCache(llm_cache),
            risk_cache=RiskDecisionResponseCache(_risk_llm_cache_path(llm_cache)),
            orchestrator_config=OrchestratorConfig(),
            logger=logger,
        )
        runner = PaperTradingRunner(
            client=client,
            pipeline=pipeline,
            config=PaperTradingConfig(
                tickers=tickers,
                sectors=sectors,
                cache_db=cache_db,
                lookback_days=lookback_days,
                include_fundamentals=include_fundamentals,
            ),
        )
        if loop:
            typer.echo("Starting Alpaca paper loop. It will run at 9:35 AM ET.")
            runner.run_forever()
            return
        rows = [result.__dict__ for result in runner.run_once()]
        _print_table(pd.DataFrame(rows))
    except AlpacaAPIError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()



