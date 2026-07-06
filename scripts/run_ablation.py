from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import AnalystAgent, MacroWatcherAgent, OrchestratorConfig
from backtesting import (
    AblationRunner,
    AnalystResponseCache,
    BacktestConfig,
    RiskDecisionResponseCache,
    build_ablation_pipeline,
)
from backtesting.run_paths import (
    ablation_run_dir,
    config_jsonable,
    default_llm_cache_path,
    default_market_cache_db,
    make_run_id,
)
from data.fred_fetcher import DEFAULT_MACRO_SERIES, get_many_macro_series_cached
from data.sqlite_cache import SQLiteCache
from data.yfinance_fetcher import get_ohlcv_cached
from decision_logging import DecisionLogger


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AlgoTrade ablation study.")
    parser.add_argument("--symbol", default="AAPL")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--sector", default="Technology")
    parser.add_argument("--cash", type=float, default=100_000.0)
    parser.add_argument("--db", type=Path, default=default_market_cache_db())
    parser.add_argument("--llm-cache", type=Path, default=default_llm_cache_path())
    parser.add_argument("--decision-db", type=Path, default=None, help="Base decision DB path. Defaults to decision logs inside the run folder.")
    parser.add_argument("--macro-lookback-days", type=int, default=800)
    parser.add_argument("--output", type=Path, default=None, help="Optional exact metrics CSV path. Defaults to ablation_results.csv inside the run folder.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Run artifact directory. Defaults to data/cache/runs/ablation/SYMBOL/DATE_RANGE/RUN_ID.")
    parser.add_argument("--run-id", default=None, help="Optional run id used as the final artifact folder name.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output while ablation runs.")
    parser.add_argument("--progress-every", type=int, default=10, help="Print one bar progress line every N bars per config.")
    args = parser.parse_args()
    args.run_id = args.run_id or make_run_id()
    args.output_dir = args.output_dir or ablation_run_dir(args.symbol, args.start, args.end, args.run_id)
    args.output = args.output or args.output_dir / "ablation_results.csv"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    _log(args, f"Starting ablation for {args.symbol.upper()} from {args.start} to {args.end}.")
    cache = SQLiteCache(args.db)
    _log(args, "Loading OHLCV data from cache/yfinance.")
    ohlcv = get_ohlcv_cached(args.symbol, args.start, args.end, cache=cache)
    _log(args, f"Loaded {len(ohlcv)} OHLCV rows.")
    macro_start = _macro_start(args.start, args.macro_lookback_days)
    _log(args, f"Loading FRED macro series from {macro_start} to {args.end} for macro lookback.")
    macro_series = get_many_macro_series_cached(
        DEFAULT_MACRO_SERIES,
        start=macro_start,
        end=args.end,
        cache=cache,
    )
    macro_watcher = MacroWatcherAgent(series_by_id=macro_series)
    _log(args, f"Loaded {len(macro_series)} macro series.")
    analyst = AnalystAgent()
    analyst_cache = AnalystResponseCache(args.llm_cache)
    risk_cache = RiskDecisionResponseCache(_risk_llm_cache_path(args.llm_cache))

    def factory(config):
        logger = DecisionLogger(_decision_db_for_config(args, config.name))
        return build_ablation_pipeline(
            config,
            analyst_agent=analyst,
            macro_watcher=macro_watcher,
            analyst_cache=analyst_cache,
            risk_cache=risk_cache,
            orchestrator_config=OrchestratorConfig(),
            logger=logger,
        )

    runner = AblationRunner(
        factory,
        backtest_config=BacktestConfig(starting_cash=args.cash),
    )
    _log(args, "Running four ablation configs on identical data.")
    table, _ = runner.run(
        args.symbol,
        ohlcv,
        symbol_sector=args.sector,
        sector_by_symbol={args.symbol.upper(): args.sector},
        progress_callback=None if args.quiet else _ablation_progress_printer(args.progress_every),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    _write_config(args)
    print(table.to_string(index=False))
    print(f"Saved ablation results to {output}")




def _risk_llm_cache_path(analyst_cache: Path) -> Path:
    return Path(analyst_cache).with_name("risk_manager_llm_cache.json")


def _macro_start(start: str, lookback_days: int) -> str:
    return (date.fromisoformat(start) - timedelta(days=max(0, int(lookback_days)))).isoformat()


def _decision_db_for_config(args: argparse.Namespace, config_name: str) -> Path:
    safe_name = "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in config_name)
    if args.decision_db is None:
        return Path(args.output_dir) / f"{safe_name}_decision_log.db"
    path = Path(args.decision_db)
    return path.with_name(f"{path.stem}_{safe_name}{path.suffix or '.db'}")


def _write_config(args: argparse.Namespace) -> Path:
    payload = config_jsonable(
        {
            "symbol": args.symbol.upper(),
            "start": args.start,
            "end": args.end,
            "sector": args.sector,
            "cash": args.cash,
            "market_cache_db": args.db,
            "llm_cache": args.llm_cache,
            "macro_lookback_days": args.macro_lookback_days,
            "output": args.output,
            "output_dir": args.output_dir,
            "run_id": args.run_id,
        }
    )
    path = Path(args.output_dir) / "config.json"
    import json

    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path
def _log(args: argparse.Namespace, message: str) -> None:
    if args.quiet:
        return
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def _ablation_progress_printer(progress_every: int):
    every = max(1, int(progress_every))

    def handle(config, event: dict[str, Any]) -> None:
        kind = event.get("event")
        prefix = f"[{datetime.now().strftime('%H:%M:%S')}] {config.name}"
        if kind == "ablation_config_started":
            print(f"{prefix}: starting config", flush=True)
            return
        if kind == "bar_started":
            index = int(event.get("bar_index", 0))
            total = int(event.get("total_bars", 0))
            if index == 1 or index % every == 0 or index == total:
                print(
                    f"{prefix}: bar {index}/{total} {event.get('bar_date')} "
                    f"equity={float(event.get('equity', 0.0)):.2f}",
                    flush=True,
                )
            return
        if kind == "bar_finished":
            index = int(event.get("bar_index", 0))
            total = int(event.get("total_bars", 0))
            filled = bool(event.get("filled"))
            action = str(event.get("final_action", "HOLD"))
            error = event.get("error")
            if filled or action != "HOLD" or error or index % every == 0 or index == total:
                print(
                    f"{prefix}: decision {index}/{total} {event.get('bar_date')} "
                    f"final={action}, order={event.get('order_action')}, "
                    f"filled={filled}, equity={float(event.get('equity', 0.0)):.2f}",
                    flush=True,
                )
            return
        if kind == "ablation_config_finished":
            print(
                f"{prefix}: finished trades={event.get('trades')}, "
                f"sharpe={float(event.get('sharpe', 0.0)):.2f}, "
                f"max_dd={float(event.get('max_drawdown', 0.0)):.2%}",
                flush=True,
            )

    return handle
if __name__ == "__main__":
    main()






