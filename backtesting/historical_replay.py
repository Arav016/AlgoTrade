from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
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
    BacktestEngine,
    BacktestFill,
    RiskDecisionResponseCache,
    build_ablation_pipeline,
)
from backtesting.run_paths import (
    config_jsonable,
    default_llm_cache_path,
    default_market_cache_db,
    historical_replay_run_dir,
    make_run_id,
)
from data.fred_fetcher import DEFAULT_MACRO_SERIES, get_many_macro_series_cached
from data.sqlite_cache import SQLiteCache
from data.yfinance_fetcher import detect_gaps, get_fundamentals_cached, get_ohlcv_cached
from decision_logging import DecisionLogger
from portfolio.tracker import Portfolio, Trade


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    config = _ReplayConfig.from_args(args)
    result = run_historical_replay(config)
    print(_summary_text(result))


def run_historical_replay(config: _ReplayConfig) -> dict[str, Any]:
    """Run one full-system historical replay and write all result artifacts."""
    _validate_replay_dates(config.start, config.end)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    _log_step(config, f"Starting replay for {config.symbol} from {config.start} to {config.end}.")

    cache = SQLiteCache(config.cache_db)
    _log_step(config, "Loading OHLCV data from cache/yfinance.")
    ohlcv_by_symbol: dict[str, pd.DataFrame] = {}
    quality_by_symbol: dict[str, dict[str, Any]] = {}
    for symbol in config.symbols:
        raw_ohlcv = get_ohlcv_cached(
            symbol,
            config.start,
            config.end,
            cache=cache,
        )
        if raw_ohlcv.empty:
            raise RuntimeError(f"{symbol}: no OHLCV data available for replay.")
        prepared = _prepare_replay_ohlcv(symbol, raw_ohlcv)
        _assert_no_future_rows(prepared)
        ohlcv_by_symbol[symbol] = prepared
        quality_by_symbol[symbol] = _data_quality_summary(prepared)
        quality = quality_by_symbol[symbol]
        _log_step(
            config,
            f"Loaded {symbol}: {quality['rows']} OHLCV bars "
            f"from {quality['first_bar']} to {quality['last_bar']}.",
        )
    quality = _combined_quality_summary(quality_by_symbol)

    macro_start = _macro_start(config.start, config.macro_lookback_days)
    _log_step(config, f"Loading FRED macro series from {macro_start} to {config.end} for macro lookback.")
    macro_series = get_many_macro_series_cached(
        DEFAULT_MACRO_SERIES,
        start=macro_start,
        end=config.end,
        cache=cache,
    )
    macro_watcher = MacroWatcherAgent(series_by_id=macro_series)
    _log_step(config, f"Loaded {len(macro_series)} macro series.")
    if config.include_fundamentals:
        _log_step(config, "Loading current yfinance fundamentals from cache/yfinance. Warning: these are not point-in-time historical fundamentals.")
    fundamentals_by_symbol = (
        {
            symbol: get_fundamentals_cached(symbol, cache=cache)
            for symbol in config.symbols
        }
        if config.include_fundamentals
        else {symbol: {} for symbol in config.symbols}
    )

    logger = DecisionLogger(config.decision_db)
    _log_step(config, f"Building full-system LangGraph pipeline with {config.risk_limit_mode} risk limits and {config.fill_mode} fills.")
    pipeline = build_ablation_pipeline(
        AblationConfig("historical_replay", True, True),
        analyst_agent=AnalystAgent(),
        macro_watcher=macro_watcher,
        analyst_cache=AnalystResponseCache(config.llm_cache),
        risk_manager=RiskManagerAgent(limits=_risk_limits_for_mode(config.risk_limit_mode)),
        risk_cache=RiskDecisionResponseCache(_risk_llm_cache_path(config.llm_cache)),
        orchestrator_config=OrchestratorConfig(),
        logger=logger,
    )
    engine = BacktestEngine(
        pipeline,
        _backtest_config_for_replay(config),
    )
    _log_step(config, "Running bar-by-bar replay through agents, consensus, risk, execution, and portfolio accounting.")
    progress = None if config.quiet else _progress_printer(config.progress_every)
    sector_by_symbol = dict(config.sector_map)
    if len(config.symbols) == 1:
        only_symbol = config.symbols[0]
        result = engine.run(
            only_symbol,
            ohlcv_by_symbol[only_symbol],
            fundamentals=fundamentals_by_symbol.get(only_symbol, {}),
            symbol_sector=sector_by_symbol[only_symbol],
            sector_by_symbol=sector_by_symbol,
            progress_callback=progress,
        )
    else:
        result = engine.run_many(
            ohlcv_by_symbol,
            fundamentals_by_symbol=fundamentals_by_symbol,
            sector_by_symbol=sector_by_symbol,
            progress_callback=progress,
        )

    _log_step(config, "Writing metrics, decisions, trades, returns, and report artifacts.")
    artifacts = _write_artifacts(config, result, quality)
    return {
        "config": asdict(config),
        "metrics": _metrics_payload(config, result, quality),
        "artifacts": {key: str(path) for key, path in artifacts.items() if path is not None},
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay historical OHLCV bars through the full AlphaSwarm agent pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--symbol", action="append", default=None, help="Ticker(s) to replay. Use comma-separated values or repeat --symbol for multiple tickers.")
    parser.add_argument("--start", required=True, help="Inclusive start date, YYYY-MM-DD.")
    parser.add_argument("--end", required=True, help="Exclusive end date, YYYY-MM-DD.")
    parser.add_argument("--sector", default="Technology", help="Default sector label for risk checks when a symbol is not in --sector-map.")
    parser.add_argument("--sector-map", action="append", default=[], help="Sector mapping as SYMBOL:Sector or SYMBOL=Sector. Repeat or comma-separate for multiple symbols.")
    parser.add_argument("--sector-map-file", type=Path, default=None, help="Optional JSON file mapping symbols to sectors.")
    parser.add_argument("--cash", type=float, default=100_000.0, help="Starting simulated cash.")
    parser.add_argument("--slippage-bps", type=float, default=5.0, help="Market-order slippage in basis points.")
    parser.add_argument("--commission", type=float, default=0.0, help="Commission charged per filled trade.")
    parser.add_argument("--minimum-history", type=int, default=50, help="Warm-up bars required before agents receive snapshots.")
    parser.add_argument("--target-position-pct", type=float, default=None, help="Optional target position size as a fraction of equity.")
    parser.add_argument("--fill-mode", choices=("honest", "leaky_same_bar_close"), default="honest", help="Fill model for this replay. The leaky mode is a deliberate lookahead stress test only.")
    parser.add_argument("--risk-limit-mode", choices=("regime", "static"), default="regime", help="Use regime-scaled hard risk limits or static base hard limits.")
    parser.add_argument("--include-fundamentals", action="store_true", help="Opt in to current yfinance fundamentals. Disabled by default to avoid lookahead bias in historical replay.")
    parser.add_argument("--cache-db", type=Path, default=default_market_cache_db(), help="SQLite market-data cache.")
    parser.add_argument("--decision-db", type=Path, default=None, help="SQLite decision log. Defaults to decision_log.db inside the run folder.")
    parser.add_argument("--llm-cache", type=Path, default=default_llm_cache_path(), help="Analyst LLM response cache. Risk Manager cache is stored beside it.")
    parser.add_argument("--macro-lookback-days", type=int, default=800, help="Extra FRED macro history loaded before the replay start date.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Run artifact directory. Defaults to data/cache/runs/historical_replay/SYMBOL/DATE_RANGE/RUN_ID.")
    parser.add_argument("--run-id", default=None, help="Optional run id used as the final artifact folder name.")
    parser.add_argument("--skip-chart", action="store_true", help="Skip optional matplotlib equity chart generation.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output while replay runs.")
    parser.add_argument("--progress-every", type=int, default=5, help="Print one bar progress line every N bars.")
    return parser


@dataclass(frozen=True)
class _ReplayConfig:
    symbol: str
    symbols: tuple[str, ...]
    start: str
    end: str
    sector: str
    sector_map: dict[str, str]
    cash: float
    slippage_bps: float
    commission: float
    minimum_history: int
    target_position_pct: float | None
    fill_mode: str
    risk_limit_mode: str
    include_fundamentals: bool
    run_id: str
    cache_db: Path
    decision_db: Path
    llm_cache: Path
    macro_lookback_days: int
    output_dir: Path
    skip_chart: bool
    quiet: bool
    progress_every: int
    @classmethod
    def from_args(cls, args: argparse.Namespace) -> _ReplayConfig:
        symbols = _parse_symbols(args.symbol or ["AAPL"])
        symbol = ",".join(symbols)
        sector = str(args.sector).strip() or "UNKNOWN"
        sector_map = _build_sector_map(symbols, sector, args.sector_map, args.sector_map_file)
        if args.cash <= 0:
            raise ValueError("--cash must be positive.")
        if args.slippage_bps < 0:
            raise ValueError("--slippage-bps cannot be negative.")
        if args.commission < 0:
            raise ValueError("--commission cannot be negative.")
        if args.target_position_pct is not None and not 0 < args.target_position_pct <= 1:
            raise ValueError("--target-position-pct must be between 0 and 1.")
        run_id = args.run_id or make_run_id()
        output_dir = args.output_dir or historical_replay_run_dir(
            symbol,
            args.start,
            args.end,
            run_id,
        )
        decision_db = args.decision_db or output_dir / "decision_log.db"
        return cls(
            symbol=symbol,
            symbols=symbols,
            start=args.start,
            end=args.end,
            sector=sector,
            sector_map=sector_map,
            cash=float(args.cash),
            slippage_bps=float(args.slippage_bps),
            commission=float(args.commission),
            minimum_history=int(args.minimum_history),
            target_position_pct=args.target_position_pct,
            fill_mode=str(args.fill_mode),
            risk_limit_mode=str(args.risk_limit_mode),
            include_fundamentals=bool(args.include_fundamentals),
            run_id=run_id,
            cache_db=args.cache_db,
            decision_db=decision_db,
            llm_cache=args.llm_cache,
            macro_lookback_days=max(0, int(args.macro_lookback_days)),
            output_dir=output_dir,
            skip_chart=bool(args.skip_chart),
            quiet=bool(args.quiet),
            progress_every=max(1, int(args.progress_every)),
        )


def _parse_symbols(raw_values: list[str]) -> tuple[str, ...]:
    symbols: list[str] = []
    seen: set[str] = set()
    for raw_value in raw_values:
        for part in str(raw_value).split(","):
            symbol = part.strip().upper()
            if not symbol:
                continue
            if symbol in seen:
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

def _prepare_replay_ohlcv(symbol: str, ohlcv: pd.DataFrame) -> pd.DataFrame:
    frame = ohlcv.copy()
    frame.index = pd.to_datetime(frame.index).normalize()
    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
    required = {"open", "high", "low", "close", "volume"}
    missing = required - {str(column).lower() for column in frame.columns}
    if missing:
        raise ValueError(f"{symbol}: OHLCV missing required columns {sorted(missing)}.")
    if frame.index.is_monotonic_increasing is False:
        raise ValueError(f"{symbol}: OHLCV must be sorted chronologically.")
    return frame


def _data_quality_summary(ohlcv: pd.DataFrame) -> dict[str, Any]:
    required = ["open", "high", "low", "close", "volume"]
    frame = ohlcv.rename(columns={column: str(column).lower() for column in ohlcv.columns})
    gaps = detect_gaps(frame, interval="1d")
    return {
        "rows": int(len(frame)),
        "first_bar": frame.index.min().date().isoformat(),
        "last_bar": frame.index.max().date().isoformat(),
        "missing_values": {
            column: int(frame[column].isna().sum())
            for column in required
            if column in frame
        },
        "business_day_gaps": [
            [start.date().isoformat(), end.date().isoformat()]
            for start, end in gaps
        ],
    }



def _combined_quality_summary(quality_by_symbol: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not quality_by_symbol:
        return {
            "rows": 0,
            "first_bar": None,
            "last_bar": None,
            "missing_values": {},
            "business_day_gaps": [],
            "by_symbol": {},
        }
    first_bars = [value["first_bar"] for value in quality_by_symbol.values()]
    last_bars = [value["last_bar"] for value in quality_by_symbol.values()]
    return {
        "rows": sum(int(value["rows"]) for value in quality_by_symbol.values()),
        "first_bar": min(first_bars),
        "last_bar": max(last_bars),
        "missing_values": {
            symbol: value["missing_values"]
            for symbol, value in quality_by_symbol.items()
        },
        "business_day_gaps": [
            [symbol, gap]
            for symbol, value in quality_by_symbol.items()
            for gap in value["business_day_gaps"]
        ],
        "by_symbol": quality_by_symbol,
    }

def _macro_start(start: str, lookback_days: int) -> str:
    return (date.fromisoformat(start) - timedelta(days=max(0, int(lookback_days)))).isoformat()
def _backtest_config_for_replay(config: _ReplayConfig) -> BacktestConfig:
    kwargs: dict[str, Any] = {
        "starting_cash": config.cash,
        "market_slippage_bps": config.slippage_bps,
        "commission_per_trade": config.commission,
        "minimum_history": config.minimum_history,
        "target_position_pct": config.target_position_pct,
    }
    if config.fill_mode == "leaky_same_bar_close":
        kwargs["fill_simulator"] = cheating_same_bar_fill
    return BacktestConfig(**kwargs)


def _risk_limits_for_mode(mode: str) -> RiskLimits:
    if mode == "static":
        return RiskLimits(
            risk_on_hard_limit_multiplier=1.0,
            uncertain_hard_limit_multiplier=1.0,
            risk_off_hard_limit_multiplier=1.0,
        )
    return RiskLimits()


def cheating_same_bar_fill(
    order: ExecutionOrder,
    current_bar: dict[str, Any] | pd.Series,
    next_bar: dict[str, Any] | pd.Series,
    market_slippage_bps: float = 5.0,
) -> BacktestFill:
    """Deliberate lookahead violation used only to quantify leakage impact."""
    if order.action == "HOLD" or float(order.quantity) <= 0.0:
        return BacktestFill(False, order.action, 0.0, None, "hold")
    return BacktestFill(
        filled=True,
        action=order.action,
        quantity=order.quantity,
        fill_price=float(_bar_value(current_bar, "close")),
        reason="CHEATING - same-bar close, leakage calibration only.",
    )


def _bar_value(bar: dict[str, Any] | pd.Series, key: str) -> Any:
    for candidate in (key, key.lower(), key.upper(), key.title()):
        if candidate in bar:
            return bar[candidate]
    raise KeyError(f"bar is missing {key!r}.")


def _validate_replay_dates(start: str, end: str) -> None:
    start_date = date.fromisoformat(start)
    end_date = date.fromisoformat(end)
    if start_date >= end_date:
        raise ValueError("--start must be before --end.")
    latest_allowed_end = date.today() + timedelta(days=1)
    if end_date > latest_allowed_end:
        raise ValueError(
            "--end is too far in the future for historical replay. "
            f"Use {latest_allowed_end.isoformat()} or earlier."
        )


def _assert_no_future_rows(ohlcv: pd.DataFrame) -> None:
    today = pd.Timestamp(date.today())
    future_rows = pd.to_datetime(ohlcv.index).normalize() > today
    if future_rows.any():
        first = pd.Timestamp(ohlcv.index[future_rows][0]).date().isoformat()
        raise ValueError(f"OHLCV contains future row {first}; replay aborted.")


def _write_artifacts(config: _ReplayConfig, result: Any, quality: dict[str, Any]) -> dict[str, Path | None]:
    metrics_path = config.output_dir / "metrics.csv"
    metrics_json_path = config.output_dir / "metrics.json"
    events_path = config.output_dir / "events.csv"
    decisions_path = config.output_dir / "decisions.csv"
    risk_audit_path = config.output_dir / "risk_audit.csv"
    trades_path = config.output_dir / "trades.csv"
    equity_path = config.output_dir / "equity_curve.csv"
    returns_path = config.output_dir / "returns.csv"
    report_path = config.output_dir / "report.md"
    config_path = config.output_dir / "config.json"

    payload = _metrics_payload(config, result, quality)
    pd.DataFrame([payload]).to_csv(metrics_path, index=False)
    metrics_json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    config_path.write_text(json.dumps(config_jsonable(asdict(config)), indent=2, sort_keys=True), encoding="utf-8")
    pd.DataFrame([asdict(event) for event in result.events]).to_csv(events_path, index=False)
    result.decisions.to_csv(decisions_path, index=False)
    DecisionLogger(config.decision_db).get_risk_audit_logs().to_csv(risk_audit_path, index=False)
    _trades_frame(result.portfolio).to_csv(trades_path, index=False)
    equity_curve = result.portfolio.get_equity_curve()
    equity_curve.to_csv(equity_path, index=False)
    result.portfolio.get_returns_series(frequency=None).to_frame().to_csv(returns_path)
    chart_path = None if config.skip_chart else _write_equity_chart(equity_curve, config.output_dir / "equity_curve.png")
    report_path.write_text(_report_markdown(config, payload, quality, chart_path), encoding="utf-8")
    return {
        "metrics_csv": metrics_path,
        "metrics_json": metrics_json_path,
        "config_json": config_path,
        "decision_log_db": config.decision_db,
        "events_csv": events_path,
        "decisions_csv": decisions_path,
        "risk_audit_csv": risk_audit_path,
        "trades_csv": trades_path,
        "equity_curve_csv": equity_path,
        "returns_csv": returns_path,
        "equity_chart": chart_path,
        "report_md": report_path,
    }


def _metrics_payload(config: _ReplayConfig, result: Any, quality: dict[str, Any]) -> dict[str, Any]:
    stats = result.portfolio.get_trade_stats()
    return {
        "symbol": result.symbol,
        "fill_mode": config.fill_mode,
        "risk_limit_mode": config.risk_limit_mode,
        "total_return": result.metrics.total_return,
        "annual_return": result.metrics.annual_return,
        "sharpe": result.metrics.sharpe,
        "sortino": result.metrics.sortino,
        "max_drawdown": result.metrics.max_drawdown,
        "win_rate": result.metrics.win_rate,
        "profit_factor": stats["profit_factor"],
        "total_trades": result.metrics.total_trades,
        "ending_equity": result.metrics.ending_equity,
        "net_realized_pnl": stats["net_realized_pnl"],
        "business_day_gaps": len(quality["business_day_gaps"]),
        "bars_loaded": quality["rows"],
    }


def _trades_frame(portfolio: Portfolio) -> pd.DataFrame:
    rows = [_trade_payload(trade) for trade in portfolio.trade_history]
    columns = [
        "timestamp",
        "symbol",
        "side",
        "quantity",
        "price",
        "commission",
        "cash_delta",
        "realized_pnl",
        "notes",
    ]
    return pd.DataFrame(rows, columns=columns)


def _trade_payload(trade: Trade) -> dict[str, Any]:
    return {
        "timestamp": trade.timestamp.isoformat(),
        "symbol": trade.symbol,
        "side": trade.side,
        "quantity": trade.quantity,
        "price": trade.price,
        "commission": trade.commission,
        "cash_delta": trade.cash_delta,
        "realized_pnl": trade.realized_pnl,
        "notes": trade.notes,
    }


def _write_equity_chart(equity_curve: pd.DataFrame, output_path: Path) -> Path | None:
    if equity_curve.empty:
        return None
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = equity_curve.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.plot(frame["timestamp"], frame["total_equity"], linewidth=1.8)
    axis.set_title("Historical Replay Equity Curve")
    axis.set_xlabel("Date")
    axis.set_ylabel("Total Equity")
    axis.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def _report_markdown(
    config: _ReplayConfig,
    metrics: dict[str, Any],
    quality: dict[str, Any],
    chart_path: Path | None,
) -> str:
    chart_line = f"\n![Equity Curve]({chart_path.name})\n" if chart_path is not None else ""
    return f"""# Historical Replay Report

## Run

- Symbol(s): {config.symbol}
- Period: {config.start} to {config.end} using Yahoo's exclusive end-date convention
- Macro lookback: {config.macro_lookback_days} calendar days before replay start
- Starting cash: ${config.cash:,.2f}
- Slippage: {config.slippage_bps:.2f} bps
- Fill mode: {config.fill_mode}
- Risk limit mode: {config.risk_limit_mode}
- Commission per trade: ${config.commission:,.2f}
- Sector map: {config.sector_map}

## Data Quality

- Bars loaded: {quality["rows"]}
- First bar: {quality["first_bar"]}
- Last bar: {quality["last_bar"]}
- Business-day gap groups: {len(quality["business_day_gaps"])}
- Missing required values: {quality["missing_values"]}

## Performance

- Total return: {metrics["total_return"]:.2%}
- Annual return: {metrics["annual_return"]:.2%}
- Sharpe: {metrics["sharpe"]:.2f}
- Sortino: {metrics["sortino"]:.2f}
- Max drawdown: {metrics["max_drawdown"]:.2%}
- Win rate: {metrics["win_rate"]:.2%}
- Profit factor: {_format_optional_float(metrics["profit_factor"])}
- Trades: {metrics["total_trades"]}
- Ending equity: ${metrics["ending_equity"]:,.2f}
{chart_line}
## Replay Guarantees

- Agents receive one warmed MarketSnapshot per ticker/bar.
- Fill simulation uses each ticker's next bar open plus configured slippage when fill_mode is honest.
- leaky_same_bar_close is a deliberate lookahead stress-test mode and should not be used for headline performance.
- Indicators are computed from historical rolling/EMA calculations and the engine iterates chronologically.
- Decisions, agent outputs, and portfolio snapshots are also persisted to SQLite.
"""



def _log_step(config: _ReplayConfig, message: str) -> None:
    if config.quiet:
        return
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def _progress_printer(progress_every: int):
    every = max(1, int(progress_every))

    def handle(event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "backtest_started":
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] Backtest engine warmed indicators: "
                f"{event.get('bars', 0)} tradable bars "
                f"({event.get('first_bar')} to {event.get('last_bar')}).",
                flush=True,
            )
            return
        if kind == "bar_started":
            index = int(event.get("bar_index", 0))
            total = int(event.get("total_bars", 0))
            if index == 1 or index % every == 0 or index == total:
                print(
                    f"[{datetime.now().strftime('%H:%M:%S')}] Bar {index}/{total} "
                    f"{event.get('symbol', '')} {event.get('bar_date')}: "
                    f"close={float(event.get('close', 0.0)):.2f}, "
                    f"equity={float(event.get('equity', 0.0)):.2f}, "
                    f"positions={event.get('positions', 0)}",
                    flush=True,
                )
            return
        if kind == "bar_finished":
            index = int(event.get("bar_index", 0))
            total = int(event.get("total_bars", 0))
            filled = bool(event.get("filled"))
            error = event.get("error")
            action = str(event.get("final_action", "HOLD"))
            should_print = filled or error or action != "HOLD" or index % every == 0 or index == total
            if should_print:
                fill_text = "filled" if filled else "not filled"
                print(
                    f"[{datetime.now().strftime('%H:%M:%S')}] Decision {index}/{total} "
                    f"{event.get('symbol', '')} {event.get('bar_date')}: "
                    f"final={action}, order={event.get('order_action')}, "
                    f"{fill_text}, score={float(event.get('consensus_score', 0.0)):.3f}, "
                    f"equity={float(event.get('equity', 0.0)):.2f}",
                    flush=True,
                )
                if error:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}]   error: {error}", flush=True)
            return
        if kind == "backtest_finished":
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] Replay loop finished: "
                f"trades={event.get('trades')}, return={float(event.get('total_return', 0.0)):.2%}, "
                f"sharpe={float(event.get('sharpe', 0.0)):.2f}, "
                f"max_dd={float(event.get('max_drawdown', 0.0)):.2%}",
                flush=True,
            )

    return handle
def _format_optional_float(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2f}"


def _summary_text(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    artifacts = result["artifacts"]
    report_path = Path(artifacts["report_md"])
    return (
        "Historical replay complete\n"
        f"  Symbol(s): {metrics['symbol']}\n"
        f"  Fill mode: {metrics['fill_mode']}\n"
        f"  Risk limits: {metrics['risk_limit_mode']}\n"
        f"  Total return: {metrics['total_return']:.2%}\n"
        f"  Sharpe: {metrics['sharpe']:.2f}\n"
        f"  Max drawdown: {metrics['max_drawdown']:.2%}\n"
        f"  Trades: {metrics['total_trades']}\n"
        f"  Run folder: {report_path.parent}\n"
        f"  Report: {report_path}"
    )


if __name__ == "__main__":
    main()
