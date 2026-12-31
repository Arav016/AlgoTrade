from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_schema import AnalystEvidence, AnalystSignal, MacroRegime
from agents import AnalystAgent, MacroWatcherAgent, OpenPositionContext, Orchestrator, OrchestratorConfig
from agents.execution import ExecutionAgent
from agents.risk_manager import RiskManagerAgent
from analysis import compute_market_snapshot
from backtesting import simulate_order_fill
from backtesting.run_paths import default_market_cache_db
from data.fred_fetcher import DEFAULT_MACRO_SERIES, get_many_macro_series_cached
from data.sqlite_cache import SQLiteCache
from data.yfinance_fetcher import get_fundamentals_cached
from portfolio.tracker import Portfolio


load_dotenv(override=False)


class _StaticMacroWatcher:
    def __init__(self, regime: MacroRegime) -> None:
        self.regime = regime

    def evaluate_series(self, series_by_id, as_of_date=None) -> MacroRegime:
        return self.regime


class _StaticAnalyst:
    last_latency_ms = 0.0

    def __init__(self, signal: AnalystSignal) -> None:
        self.signal = signal

    def analyze(self, market_snapshot, earnings_history, fundamentals, macro_regime, open_position=None):
        return self.signal


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    live_modes = {"analyst", "real-data", "both", "all"}
    if args.mode in live_modes and not args.live_llm:
        raise SystemExit(
            "This mode uses the real Analyst LLM. Re-run with --live-llm when you intentionally "
            "want to spend tokens. The .env test flag is ignored by this script."
        )

    payload: dict[str, Any] = {
        "symbol": args.symbol.strip().upper(),
        "mode": args.mode,
        "checks": {},
    }
    if args.mode in {"analyst", "both", "all"}:
        payload["checks"]["analyst"] = run_live_analyst_probe(args.symbol)
    if args.mode in {"real-data", "all"}:
        payload["checks"]["real_data"] = run_real_data_exit_probe(
            args.run_dir,
            max_cases=args.max_cases,
            cache_db=args.cache_db,
        )
    if args.mode in {"pipeline", "both", "all"}:
        payload["checks"]["pipeline"] = run_pipeline_sell_probe(args.symbol, args.sector)

    text = json.dumps(payload, indent=2, sort_keys=True, default=str)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"Saved probe output to {args.output}")


def run_live_analyst_probe(symbol: str) -> dict[str, Any]:
    """Ask the real Analyst whether deteriorating open-position context merits SELL."""
    symbol_key = symbol.strip().upper()
    agent = AnalystAgent()
    open_position = _open_position_context()
    macro = _risk_off_macro("2022-10-26")

    cases = {
        "august_thesis_retest": {
            "snapshot": compute_market_snapshot(
                symbol_key,
                _dated_ohlcv("2022-08-15", start_price=227.73, drift=-0.001, volatility=0.024, seed=2208),
            ),
            "earnings": _august_earnings_context(),
            "fundamentals": {
                "pe_ratio": 15.5,
                "revenue_growth": -0.009,
                "operating_margin": 0.29,
                "earnings_in_days": 72,
                "context_note": "Post-Q2 weakness; original thesis is weakened but still testable.",
            },
        },
        "october_invalidation": {
            "snapshot": compute_market_snapshot(
                symbol_key,
                _dated_ohlcv("2022-10-26", start_price=190.0, drift=-0.004, volatility=0.030, seed=2210),
            ),
            "earnings": _october_earnings_context(),
            "fundamentals": {
                "pe_ratio": 11.0,
                "revenue_growth": -0.045,
                "operating_margin": 0.20,
                "earnings_in_days": 0,
                "context_note": "Q3 earnings missed EPS, revenue declined, margins compressed, and expense risk worsened.",
            },
        },
    }

    outputs: dict[str, Any] = {}
    for name, case in cases.items():
        signal = agent.analyze(
            case["snapshot"],
            case["earnings"],
            case["fundamentals"],
            macro,
            open_position,
        )
        outputs[name] = _signal_payload(signal)

    october_signal = outputs["october_invalidation"]["signal"]
    return {
        "purpose": "Checks whether the real Analyst can emit SELL when an open-position thesis is explicitly invalidated.",
        "live_llm_called": True,
        "open_position": asdict(open_position),
        "cases": outputs,
        "analyst_proposed_sell_on_invalidation": october_signal == "SELL",
        "interpretation": (
            "PASS: Analyst emitted SELL on the invalidation case."
            if october_signal == "SELL"
            else "CHECK: Analyst did not emit SELL on the invalidation case; inspect thesis/evidence before trusting SELL behavior."
        ),
    }



def run_real_data_exit_probe(
    run_dir: Path | None,
    max_cases: int,
    cache_db: Path,
) -> dict[str, Any]:
    """Ask the real Analyst about actual mechanical exits from a replay run."""
    selected_run = _resolve_run_dir(run_dir)
    cache_db = _resolve_project_path(cache_db)
    config = _load_run_config(selected_run)
    decision_db = Path(config.get("decision_db") or selected_run / "decision_log.db")
    if not decision_db.is_absolute():
        decision_db = ROOT / decision_db
    decisions_csv = selected_run / "decisions.csv"
    trades_csv = selected_run / "trades.csv"
    if not decision_db.exists():
        raise FileNotFoundError(f"decision log not found: {decision_db}")
    if not decisions_csv.exists() or not trades_csv.exists():
        raise FileNotFoundError("real-data mode requires decisions.csv and trades.csv in the run folder.")

    exit_rows = _mechanical_exit_rows(decision_db)
    if not exit_rows:
        return {
            "purpose": "Checks real mechanical exits, but no mechanical SELL decisions were found.",
            "run_dir": str(selected_run),
            "live_llm_called": False,
            "cases": [],
            "analyst_sell_count": 0,
        }

    decisions = pd.read_csv(decisions_csv)
    trades = pd.read_csv(trades_csv)
    cache = SQLiteCache(cache_db)
    macro_watcher = _macro_watcher_for_run(config, cache)
    agent = AnalystAgent()
    sector_map = {
        str(symbol).strip().upper(): str(sector).strip()
        for symbol, sector in (config.get("sector_map") or {}).items()
    }

    cases: list[dict[str, Any]] = []
    for exit_row in exit_rows[: max(1, int(max_cases))]:
        symbol = exit_row["ticker"]
        bar_date = exit_row["bar_date"]
        entry = _entry_context_for_exit(symbol, bar_date, decisions, trades, decision_db)
        if entry is None:
            cases.append({
                "symbol": symbol,
                "bar_date": bar_date,
                "skipped": True,
                "skip_reason": "Could not recover a filled BUY thesis before this mechanical exit.",
                "mechanical_exit": exit_row["mechanical_exit"],
            })
            continue

        try:
            ohlcv = cache.load_ohlcv(symbol, config["start"], bar_date)
            ohlcv = ohlcv.loc[pd.to_datetime(ohlcv.index).normalize() <= pd.Timestamp(bar_date)]
            snapshot = compute_market_snapshot(symbol, ohlcv)
            macro = macro_watcher.evaluate_series({}, as_of_date=bar_date)
            fundamentals = _real_data_fundamentals(symbol, config, cache)
            earnings_history = _earnings_history_from_decision_context(entry["analyst_signal"])
            signal = agent.analyze(
                snapshot,
                earnings_history,
                fundamentals,
                macro,
                entry["open_position"],
            )
        except Exception as exc:  # noqa: BLE001
            cases.append({
                "symbol": symbol,
                "bar_date": bar_date,
                "skipped": True,
                "skip_reason": f"Could not reconstruct/call Analyst for this real-data case: {type(exc).__name__}: {exc}",
                "mechanical_exit": exit_row["mechanical_exit"],
            })
            continue
        cases.append({
            "symbol": symbol,
            "bar_date": bar_date,
            "mechanical_exit": exit_row["mechanical_exit"],
            "entry_fill_date": entry["entry_fill_date"],
            "entry_price": entry["entry_price"],
            "open_position": asdict(entry["open_position"]),
            "macro_regime": macro.model_dump(mode="json"),
            "sector": sector_map.get(symbol),
            "analyst_signal": _signal_payload(signal),
            "analyst_proposed_sell": signal.signal == "SELL",
        })

    sell_count = sum(1 for case in cases if case.get("analyst_proposed_sell"))
    return {
        "purpose": "Replays actual mechanical exit bars from a historical run and asks the real Analyst if it would independently SELL.",
        "run_dir": str(selected_run),
        "decision_db": str(decision_db),
        "live_llm_called": True,
        "cases_tested": len([case for case in cases if not case.get("skipped")]),
        "cases": cases,
        "analyst_sell_count": sell_count,
        "interpretation": (
            "At least one real mechanical exit also produced an Analyst SELL."
            if sell_count
            else "No tested real mechanical exit produced an Analyst SELL; mechanical exits may be winning the race or Analyst exit criteria may need tuning."
        ),
    }

def run_pipeline_sell_probe(symbol: str, sector: str) -> dict[str, Any]:
    """Force a SELL AnalystSignal and verify Risk -> Execution -> final SELL wiring."""
    symbol_key = symbol.strip().upper()
    snapshot = compute_market_snapshot(
        symbol_key,
        _dated_ohlcv("2022-10-26", start_price=190.0, drift=-0.004, volatility=0.030, seed=2210),
    )
    macro = _risk_off_macro("2022-10-26")
    sell_signal = _forced_sell_signal()

    portfolio = Portfolio(100_000.0)
    portfolio.buy(
        symbol_key,
        100.0,
        227.73,
        timestamp=pd.Timestamp("2022-03-29", tz="UTC").to_pydatetime(),
        notes="Probe opening position for SELL-path validation.",
    )
    portfolio.update_market_prices(
        {symbol_key: snapshot.close},
        timestamp=pd.Timestamp(snapshot.timestamp, tz="UTC").to_pydatetime(),
    )

    orchestrator = Orchestrator(
        macro_watcher=_StaticMacroWatcher(macro),
        analyst=_StaticAnalyst(sell_signal),
        risk_manager=RiskManagerAgent(),
        execution_agent=ExecutionAgent(),
        config=OrchestratorConfig(),
        logger=None,
    )
    decision = orchestrator.run_bar(
        symbol=symbol_key,
        bar_date=snapshot.timestamp.date(),
        market_snapshot=snapshot,
        macro_series={},
        earnings_history=_october_earnings_context(),
        fundamentals={
            "pe_ratio": 11.0,
            "revenue_growth": -0.045,
            "operating_margin": 0.20,
            "earnings_in_days": 0,
        },
        portfolio=portfolio,
        symbol_sector=sector,
        sector_by_symbol={symbol_key: sector},
        atr_30d_average=snapshot.indicators.atr_14,
        earnings_in_days=0,
    )

    next_bar = {
        "open": snapshot.close * 0.99,
        "high": snapshot.close * 1.01,
        "low": snapshot.close * 0.97,
        "close": snapshot.close * 0.985,
    }
    fill = simulate_order_fill(decision.execution_order, next_bar)
    applied_trade = None
    if fill.filled and fill.action == "SELL" and fill.fill_price is not None:
        applied_trade = portfolio.sell(
            symbol_key,
            fill.quantity,
            fill.fill_price,
            timestamp=pd.Timestamp("2022-10-27", tz="UTC").to_pydatetime(),
            notes="Probe SELL fill application.",
        )

    return {
        "purpose": "Forces a typed Analyst SELL and verifies downstream architecture without an LLM call.",
        "live_llm_called": False,
        "final_action": decision.final_action,
        "risk_approved": decision.risk_decision.approved,
        "risk_size_adjustment": decision.risk_decision.size_adjustment,
        "risk_veto_reason": decision.risk_decision.veto_reason,
        "execution_action": decision.execution_order.action,
        "execution_quantity": decision.execution_order.quantity,
        "execution_order_type": decision.execution_order.order_type,
        "fill": asdict(fill),
        "trade_applied": None if applied_trade is None else asdict(applied_trade),
        "position_remaining": symbol_key in portfolio.positions,
        "pipeline_sell_ok": (
            decision.final_action == "SELL"
            and decision.risk_decision.approved
            and decision.execution_order.action == "SELL"
            and fill.filled
            and symbol_key not in portfolio.positions
        ),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe whether the Analyst can emit SELL and whether SELL flows through Risk/Execution.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("analyst", "pipeline", "real-data", "both", "all"), default="pipeline")
    parser.add_argument("--symbol", default="META")
    parser.add_argument("--sector", default="Communication Services")
    parser.add_argument("--live-llm", action="store_true", help="Allow real LLM calls for --mode analyst or --mode both.")
    parser.add_argument("--run-dir", type=Path, default=None, help="Historical replay run folder for --mode real-data. Defaults to latest run.")
    parser.add_argument("--max-cases", type=int, default=2, help="Maximum mechanical exit bars to test in --mode real-data.")
    parser.add_argument("--cache-db", type=Path, default=default_market_cache_db(), help="SQLite market data cache for real-data reconstruction.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    return parser


def _open_position_context() -> OpenPositionContext:
    return OpenPositionContext(
        entry_date="2022-03-29",
        entry_price=227.73,
        original_thesis=(
            "Ad-market pessimism was over-discounted, Reels monetization would stabilize revenue, "
            "and operating leverage would recover after temporary investment pressure."
        ),
        original_catalyst="Next two earnings reports should show ad revenue stabilization and controlled expense growth.",
        invalidation_condition=(
            "Exit if earnings show renewed revenue decline, margin compression, or expense growth "
            "that invalidates the operating-leverage recovery thesis."
        ),
        days_held=211,
    )


def _forced_sell_signal() -> AnalystSignal:
    return AnalystSignal(
        signal="SELL",
        confidence=0.88,
        thesis=(
            "The original long thesis is invalidated because revenue declined, margins compressed, "
            "and expense growth worsened instead of confirming operating leverage recovery."
        ),
        catalyst="Q3 earnings failed the original stabilization catalyst and changed the risk/reward.",
        invalidation_condition="The original invalidation condition has already triggered through earnings deterioration.",
        target_price=None,
        timeframe_days=1,
        supporting_evidence=[
            AnalystEvidence(
                category="earnings",
                observation="EPS missed estimates while revenue growth turned more negative.",
                implication="The expected earnings stabilization did not arrive.",
            ),
            AnalystEvidence(
                category="fundamental",
                observation="Operating margin compressed while expense pressure increased.",
                implication="The operating leverage recovery thesis is no longer intact.",
            ),
        ],
    )


def _risk_off_macro(as_of_date: str) -> MacroRegime:
    return MacroRegime(
        as_of_date=date.fromisoformat(as_of_date),
        regime="RISK_OFF",
        confidence=0.78,
        cycle_stage="contraction",
        fed_stance="hawkish",
        analyst_buy_threshold=0.80,
        warning_count=4,
        warning_signals=["Credit spreads widening.", "Yield curve inverted.", "VIX elevated."],
        supportive_signals=[],
        metrics={"vix": 31.0},
        reasoning="Probe fixture uses a risk-off macro backdrop.",
        sectors_to_favor=["Utilities", "Healthcare"],
        sectors_to_avoid=["Technology", "Communication Services"],
    )


def _august_earnings_context() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "eps_estimate": [2.56, 2.59],
            "eps_actual": [2.72, 2.46],
            "surprise_pct": [6.3, -5.0],
            "revenue_yoy_pct": [6.6, -0.9],
            "operating_margin_pct": [31.0, 29.0],
            "management_tone": ["stable monetization", "near-term ad weakness but thesis still testable"],
        },
        index=pd.to_datetime(["2022-04-27", "2022-07-27"]),
    )


def _october_earnings_context() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "eps_estimate": [2.56, 2.59, 1.89],
            "eps_actual": [2.72, 2.46, 1.64],
            "surprise_pct": [6.3, -5.0, -13.2],
            "revenue_yoy_pct": [6.6, -0.9, -4.5],
            "operating_margin_pct": [31.0, 29.0, 20.0],
            "management_tone": [
                "stable monetization",
                "near-term ad weakness but thesis still testable",
                "expense growth and operating losses worsened while ad revenue declined",
            ],
        },
        index=pd.to_datetime(["2022-04-27", "2022-07-27", "2022-10-26"]),
    )


def _dated_ohlcv(
    end_date: str,
    start_price: float,
    drift: float,
    volatility: float,
    seed: int,
    n: int = 80,
) -> pd.DataFrame:
    values: list[float] = []
    price = start_price
    for idx in range(n):
        pseudo_noise = math.sin(seed + idx * 1.61803398875) * volatility
        daily_return = drift + pseudo_noise
        price = max(1.0, price * (1.0 + daily_return))
        values.append(price)

    index = pd.bdate_range(end=pd.Timestamp(end_date), periods=n)
    close = pd.Series(values, index=index)
    open_ = close.shift(1).fillna(close.iloc[0] * (1.0 - drift / 2.0))
    spread = close * (0.006 + 0.004 * pd.Series(
        [abs(math.sin(seed * 0.7 + idx)) for idx in range(n)],
        index=index,
    ))
    high = pd.concat([open_, close], axis=1).max(axis=1) + spread
    low = (pd.concat([open_, close], axis=1).min(axis=1) - spread).clip(lower=0.01)
    volume = pd.Series(
        [28_000_000 * (1.0 + 0.15 * abs(math.cos(seed + idx))) for idx in range(n)],
        index=index,
    )
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "adj_close": close,
            "volume": volume,
        },
        index=index,
    )


def _signal_payload(signal: AnalystSignal) -> dict[str, Any]:
    return {
        "signal": signal.signal,
        "confidence": signal.confidence,
        "thesis": signal.thesis,
        "catalyst": signal.catalyst,
        "invalidation_condition": signal.invalidation_condition,
        "timeframe_days": signal.timeframe_days,
        "supporting_evidence": [item.model_dump(mode="json") for item in signal.supporting_evidence],
    }


def _resolve_project_path(path: Path) -> Path:
    resolved = Path(path)
    if resolved.is_absolute():
        return resolved
    return ROOT / resolved


def _resolve_run_dir(run_dir: Path | None) -> Path:
    if run_dir is not None:
        resolved = Path(run_dir)
        if not resolved.exists():
            raise FileNotFoundError(f"run directory not found: {resolved}")
        return resolved
    root = ROOT / "data" / "cache" / "runs" / "historical_replay"
    candidates = [path for path in root.glob("*/*/run_*") if path.is_dir()]
    if not candidates:
        raise FileNotFoundError("No historical replay runs found. Pass --run-dir explicitly.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _load_run_config(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"config.json not found in run directory: {run_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def _mechanical_exit_rows(decision_db: Path) -> list[dict[str, Any]]:
    conn = sqlite3.connect(decision_db)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT bar_date, ticker, final_action, full_reasoning_chain
            FROM decisions
            WHERE final_action = 'SELL'
            ORDER BY bar_date, ticker
            """
        ).fetchall()
    finally:
        conn.close()

    exits: list[dict[str, Any]] = []
    for row in rows:
        chain = _loads_json(row["full_reasoning_chain"])
        mechanical = chain.get("mechanical_exit") if isinstance(chain, dict) else None
        if chain.get("pipeline_bypassed") is True and isinstance(mechanical, dict):
            exits.append(
                {
                    "bar_date": row["bar_date"],
                    "ticker": row["ticker"],
                    "mechanical_exit": mechanical,
                }
            )
    return exits


def _entry_context_for_exit(
    symbol: str,
    exit_bar_date: str,
    decisions: pd.DataFrame,
    trades: pd.DataFrame,
    decision_db: Path,
) -> dict[str, Any] | None:
    symbol_key = symbol.strip().upper()
    trade_frame = trades.copy()
    if "side" not in trade_frame.columns or "timestamp" not in trade_frame.columns:
        return None
    trade_frame["timestamp_dt"] = pd.to_datetime(trade_frame["timestamp"], errors="coerce", utc=True)
    exit_date = pd.Timestamp(exit_bar_date, tz="UTC")
    buys = trade_frame[
        (trade_frame["symbol"].astype(str).str.upper() == symbol_key)
        & (trade_frame["side"].astype(str).str.upper() == "BUY")
        & (trade_frame["timestamp_dt"] <= exit_date + pd.Timedelta(days=7))
    ].sort_values("timestamp_dt")
    if buys.empty:
        return None
    buy_trade = buys.iloc[-1]
    entry_fill_date = pd.Timestamp(buy_trade["timestamp_dt"]).date().isoformat()

    decision_frame = decisions.copy()
    decision_frame["fill_date_dt"] = pd.to_datetime(decision_frame.get("fill_date"), errors="coerce", utc=True)
    matched = decision_frame[
        (decision_frame["symbol"].astype(str).str.upper() == symbol_key)
        & (decision_frame["final_action"].astype(str).str.upper() == "BUY")
        & (decision_frame.get("filled") == True)
        & (decision_frame["fill_date_dt"].dt.date.astype(str) == entry_fill_date)
    ]
    if matched.empty:
        matched = decision_frame[
            (decision_frame["symbol"].astype(str).str.upper() == symbol_key)
            & (decision_frame["final_action"].astype(str).str.upper() == "BUY")
            & (decision_frame["fill_date_dt"] <= pd.Timestamp(entry_fill_date, tz="UTC"))
        ].sort_values("fill_date_dt")
    if matched.empty:
        return None
    buy_decision = matched.iloc[-1]
    analyst_signal = _decision_analyst_signal(decision_db, symbol_key, str(buy_decision["bar_date"]))
    if not isinstance(analyst_signal, dict):
        return None

    exit_dt = pd.Timestamp(exit_bar_date).date()
    entry_dt = pd.Timestamp(entry_fill_date).date()
    open_position = OpenPositionContext(
        entry_date=entry_fill_date,
        entry_price=float(buy_trade["price"]),
        original_thesis=str(analyst_signal.get("thesis") or "Original BUY thesis unavailable."),
        original_catalyst=str(analyst_signal.get("catalyst") or "Original BUY catalyst unavailable."),
        invalidation_condition=str(
            analyst_signal.get("invalidation_condition")
            or "Original invalidation condition unavailable; reassess conservatively."
        ),
        days_held=max(0, (exit_dt - entry_dt).days),
    )
    return {
        "entry_fill_date": entry_fill_date,
        "entry_price": float(buy_trade["price"]),
        "analyst_signal": analyst_signal,
        "open_position": open_position,
    }


def _decision_analyst_signal(decision_db: Path, symbol: str, bar_date: str) -> dict[str, Any] | None:
    conn = sqlite3.connect(decision_db)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            """
            SELECT analyst_signal
            FROM decisions
            WHERE ticker = ? AND bar_date = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (symbol, bar_date),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    loaded = _loads_json(row["analyst_signal"])
    return loaded if isinstance(loaded, dict) else None


def _macro_watcher_for_run(config: dict[str, Any], cache: SQLiteCache) -> MacroWatcherAgent:
    start = str(config["start"])
    end = str(config["end"])
    lookback = int(config.get("macro_lookback_days") or 800)
    macro_start = (pd.Timestamp(start).date() - pd.Timedelta(days=max(0, lookback))).isoformat()
    macro_series = get_many_macro_series_cached(
        DEFAULT_MACRO_SERIES,
        start=macro_start,
        end=end,
        cache=cache,
    )
    return MacroWatcherAgent(series_by_id=macro_series)


def _real_data_fundamentals(symbol: str, config: dict[str, Any], cache: SQLiteCache) -> dict[str, Any]:
    if not bool(config.get("include_fundamentals")):
        return {}
    fundamentals = dict(get_fundamentals_cached(symbol, cache=cache) or {})
    fundamentals.pop("next_earnings_date", None)
    fundamentals["context_note"] = (
        "Current yfinance fundamentals were included in the source run; these are not point-in-time historical fundamentals."
    )
    return fundamentals


def _earnings_history_from_decision_context(analyst_signal: dict[str, Any]) -> pd.DataFrame:
    # The decision log stores the Analyst output, not the full prompt context. Use an
    # empty frame rather than inventing point-in-time earnings records.
    return pd.DataFrame()


def _loads_json(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(str(raw))
    except json.JSONDecodeError:
        return None


if __name__ == "__main__":
    main()
