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
from data.yfinance_fetcher import get_fundamentals_cached, get_ohlcv_cached
from decision_logging import DecisionLogger


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AlgoTrade ablation study.")
    parser.add_argument("--symbol", action="append", default=None, help="Ticker(s) to test. Use comma-separated values or repeat --symbol for multiple tickers.")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--sector", default="Technology", help="Default sector label when a symbol is not in --sector-map.")
    parser.add_argument("--sector-map", action="append", default=[], help="Sector mapping as SYMBOL:Sector or SYMBOL=Sector. Repeat or comma-separate for multiple symbols.")
    parser.add_argument("--sector-map-file", type=Path, default=None, help="Optional JSON file mapping symbols to sectors.")
    parser.add_argument("--cash", type=float, default=100_000.0)
    parser.add_argument("--db", type=Path, default=default_market_cache_db())
    parser.add_argument("--llm-cache", type=Path, default=default_llm_cache_path())
    parser.add_argument("--decision-db", type=Path, default=None, help="Base decision DB path. Defaults to decision logs inside the run folder.")
    parser.add_argument("--macro-lookback-days", type=int, default=800)
    parser.add_argument("--include-fundamentals", action="store_true", help="Opt in to current yfinance fundamentals. Disabled by default to avoid lookahead bias in historical ablation.")
    parser.add_argument("--output", type=Path, default=None, help="Optional exact metrics CSV path. Defaults to ablation_results.csv inside the run folder.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Run artifact directory. Defaults to data/cache/runs/ablation/SYMBOL/DATE_RANGE/RUN_ID.")
    parser.add_argument("--run-id", default=None, help="Optional run id used as the final artifact folder name.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output while ablation runs.")
    parser.add_argument("--progress-every", type=int, default=10, help="Print one bar progress line every N bars per config.")
    args = parser.parse_args()
    args.symbols = _parse_symbols(args.symbol or ["AAPL"])
    args.symbol = ",".join(args.symbols)
    args.sector = str(args.sector).strip() or "UNKNOWN"
    sector_by_symbol = _build_sector_map(args.symbols, args.sector, args.sector_map, args.sector_map_file)
    args.sector_by_symbol = sector_by_symbol
    args.run_id = args.run_id or make_run_id()
    args.output_dir = args.output_dir or ablation_run_dir(args.symbol, args.start, args.end, args.run_id)
    args.output = args.output or args.output_dir / "ablation_results.csv"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    _log(args, f"Starting ablation for {args.symbol} from {args.start} to {args.end}.")
    cache = SQLiteCache(args.db)
    _log(args, "Loading OHLCV data from cache/yfinance.")
    ohlcv_by_symbol = {}
    for symbol in args.symbols:
        frame = get_ohlcv_cached(symbol, args.start, args.end, cache=cache)
        ohlcv_by_symbol[symbol] = frame
        _log(args, f"Loaded {symbol}: {len(frame)} OHLCV rows.")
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
    if args.include_fundamentals:
        _log(args, "Loading current yfinance fundamentals from cache/yfinance. Warning: these are not point-in-time historical fundamentals.")
    fundamentals_by_symbol = (
        {
            symbol: get_fundamentals_cached(symbol, cache=cache)
            for symbol in args.symbols
        }
        if args.include_fundamentals
        else {symbol: {} for symbol in args.symbols}
    )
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
    progress = None if args.quiet else _ablation_progress_printer(args.progress_every)
    if len(args.symbols) == 1:
        symbol = args.symbols[0]
        table, _ = runner.run(
            symbol,
            ohlcv_by_symbol[symbol],
            fundamentals=fundamentals_by_symbol.get(symbol, {}),
            symbol_sector=sector_by_symbol[symbol],
            sector_by_symbol=sector_by_symbol,
            progress_callback=progress,
        )
    else:
        table, _ = runner.run_many(
            ohlcv_by_symbol,
            fundamentals_by_symbol=fundamentals_by_symbol,
            sector_by_symbol=sector_by_symbol,
            progress_callback=progress,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    _write_config(args)
    print(table.to_string(index=False))
    print(f"Saved ablation results to {output}")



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
    loaded = _load_sector_map_file(sector_map_file)
    inline = _parse_sector_map_values(raw_values)
    for source in (loaded, inline):
        for symbol, sector in source.items():
            if symbol not in sector_map:
                raise ValueError(f"Sector map contains unknown symbol {symbol!r}.")
            sector_map[symbol] = sector
    return sector_map


def _load_sector_map_file(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    import json

    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("--sector-map-file must contain a JSON object.")
    return {
        _normalize_sector_symbol(symbol): _normalize_sector_name(sector)
        for symbol, sector in loaded.items()
    }


def _parse_sector_map_values(raw_values: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw_value in raw_values or []:
        for item in str(raw_value).split(","):
            item = item.strip()
            if not item:
                continue
            separator = ":" if ":" in item else "=" if "=" in item else None
            if separator is None:
                raise ValueError("Sector mappings must use SYMBOL:Sector or SYMBOL=Sector format.")
            symbol, sector = item.split(separator, 1)
            parsed[_normalize_sector_symbol(symbol)] = _normalize_sector_name(sector)
    return parsed


def _normalize_sector_symbol(symbol: object) -> str:
    normalized = str(symbol).strip().upper()
    if not normalized:
        raise ValueError("Sector map symbols cannot be empty.")
    return normalized


def _normalize_sector_name(sector: object) -> str:
    normalized = str(sector).strip()
    if not normalized:
        raise ValueError("Sector names cannot be empty.")
    return normalized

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
            "symbol": args.symbol,
            "symbols": args.symbols,
            "start": args.start,
            "end": args.end,
            "sector": args.sector,
            "sector_by_symbol": args.sector_by_symbol,
            "cash": args.cash,
            "market_cache_db": args.db,
            "llm_cache": args.llm_cache,
            "macro_lookback_days": args.macro_lookback_days,
            "include_fundamentals": args.include_fundamentals,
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
                symbol = str(event.get("symbol") or "")
                symbol_text = f"{symbol} " if symbol else ""
                print(
                    f"{prefix}: bar {index}/{total} {symbol_text}{event.get('bar_date')} "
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
                symbol = str(event.get("symbol") or "")
                symbol_text = f"{symbol} " if symbol else ""
                print(
                    f"{prefix}: decision {index}/{total} {symbol_text}{event.get('bar_date')} "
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
