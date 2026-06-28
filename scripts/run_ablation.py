from __future__ import annotations

import argparse
from pathlib import Path

from agents import AnalystAgent, MacroWatcherAgent, OrchestratorConfig
from backtesting import (
    AblationRunner,
    AnalystResponseCache,
    BacktestConfig,
    build_ablation_pipeline,
)
from data.fred_fetcher import DEFAULT_MACRO_SERIES, get_many_macro_series_cached
from data.sqlite_cache import SQLiteCache
from data.yfinance_fetcher import get_ohlcv_cached


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AlgoTrade ablation study.")
    parser.add_argument("--symbol", default="AAPL")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--sector", default="Technology")
    parser.add_argument("--cash", type=float, default=100_000.0)
    parser.add_argument("--db", default="data/cache/algotrade.db")
    parser.add_argument("--llm-cache", default="data/cache/analyst_llm_cache.json")
    parser.add_argument("--output", default="data/cache/ablation_results.csv")
    args = parser.parse_args()

    cache = SQLiteCache(args.db)
    ohlcv = get_ohlcv_cached(args.symbol, args.start, args.end, cache=cache)
    macro_series = get_many_macro_series_cached(
        DEFAULT_MACRO_SERIES,
        start=args.start,
        end=args.end,
        cache=cache,
    )
    macro_watcher = MacroWatcherAgent(series_by_id=macro_series)
    analyst = AnalystAgent()
    analyst_cache = AnalystResponseCache(args.llm_cache)

    def factory(config):
        return build_ablation_pipeline(
            config,
            analyst_agent=analyst,
            macro_watcher=macro_watcher,
            analyst_cache=analyst_cache,
            orchestrator_config=OrchestratorConfig(),
        )

    runner = AblationRunner(
        factory,
        backtest_config=BacktestConfig(starting_cash=args.cash),
    )
    table, _ = runner.run(
        args.symbol,
        ohlcv,
        symbol_sector=args.sector,
        sector_by_symbol={args.symbol.upper(): args.sector},
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print(table.to_string(index=False))
    print(f"Saved ablation results to {output}")


if __name__ == "__main__":
    main()