# AlgoTrade

## Multi-Agent LLM Trader
AlgoTrade is a multi-agent trader which uses agents to collaborate, debate, and execute simulated trades under a shared market environment. Each agent has a defined role, a scoped tool set, and communicates through a structured message-passing protocol before any trade decision is committed.

> For research and education only. Not financial advice; AlgoTrade only places paper (simulated) trades.

## Agents
### 📊 Analyst Agent
Performs technical and fundamental analysis on a single instrument.

### 🛡️ Risk Manager Agent
Evaluates portfolio-level risk before any trade is approved. Acts as a hard gate.

### 🌍 Macro Watcher Agent
Monitors macroeconomic regime to contextualize short-term signals. Runs on a lower frequency (weekly recompute) but its regime classification affects the Orchestrator's weighting of other agents.

### ⚡ Execution Agent
Handles position sizing and order routing. Receives an approved signal from the Orchestrator and translates it into a concrete order.

### 🧠 Orchestrator Agent
Collects all agent signals each bar, weighs them by recent accuracy, runs a consensus round, and emits the final decision. Logs full reasoning chain.

## Installation

```bash
git clone https://github.com/Arav016/AlgoTrade.git
cd AlgoTrade

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Data Fetching

Set `FRED_API_KEY` in `.env` before fetching FRED macro series.

```bash
FRED_API_KEY=your_fred_api_key
```

Fetch and cache OHLCV bars from Yahoo Finance:

```bash
python data/yfinance_fetcher.py AAPL MSFT SPY --start 2020-01-01 --end 2024-01-01
```

Fetch and cache macro series from FRED:

```bash
python data/fred_fetcher.py --start 2020-01-01
```

Inspect cached symbols or macro series:

```bash
python data/sqlite_cache.py --list symbols
python data/sqlite_cache.py --list macro
```

The default SQLite database is written to `data/cache/algotrade.db`.

## Indicator Computation

Compute indicators once for the complete OHLCV history and produce one typed
snapshot per fully warmed bar:

```python
from analysis import compute_market_snapshots

snapshots = compute_market_snapshots("AAPL", ohlcv_frame)
latest = snapshots[-1]

print(latest.indicators.rsi_14)
print(latest.indicators.bb_pct)
print(latest.indicators.volume_ratio)
```

## Analyst Agent

Set the LLM credentials in `.env`. The project model is fixed in code as `gpt-5-mini`:

```bash
OPENAI_API_KEY=your_openai_api_key
```

Analyze preassembled inputs from a backtest or orchestrator:

```python
from agents import AnalystAgent

analyst = AnalystAgent()
signal = analyst.analyze(
    market_snapshot=snapshot,
    earnings_history=earnings,
    fundamentals=fundamentals,
    macro_regime=macro_regime,
)

logger.log_agent_output(
    bar_date=snapshot.timestamp,
    ticker=snapshot.symbol,
    agent_name="analyst",
    output=signal,
    latency_ms=analyst.last_latency_ms,
)
```

Use `analyze_symbol()` for live/research analysis when you have raw OHLCV and want
the agent to compute the snapshot and fetch omitted company data. Historical
backtests should use `analyze()` with point-in-time inputs to avoid lookahead bias.

## Macro Watcher

The deterministic Macro Watcher evaluates once per week (Monday by default) and
reuses that result for every later bar in the same week. It counts coincident
warnings across inflation, growth, unemployment, volatility, the yield curve,
and Fed policy rather than allowing one indicator to determine the regime.

```python
from agents import MacroWatcherAgent

watcher = MacroWatcherAgent()
macro_regime = watcher.evaluate_series(
    fred_series,
    as_of_date=bar_date,
)

print(macro_regime.regime)
print(macro_regime.cycle_stage)
print(macro_regime.fed_stance)
print(macro_regime.analyst_buy_threshold)
```

The Analyst BUY confidence thresholds are `0.60` for `RISK_ON`, `0.70` for
`UNCERTAIN`, and `0.80` for `RISK_OFF`. A BUY below the supplied threshold
is deterministically downgraded to HOLD.

Historical backtests should supply FRED vintage data fetched with the bar date
as the `as_of_date` to avoid revised-data lookahead.

## Portfolio Tracking

Track cash, positions, PnL, exposure, drawdown, trades, and equity curve:

```python
from portfolio import Portfolio

portfolio = Portfolio(starting_cash=100_000)
portfolio.buy("AAPL", quantity=10, price=180.0)
portfolio.update_market_prices({"AAPL": 185.0})
portfolio.sell("AAPL", quantity=5, price=190.0)

returns = portfolio.get_returns_series()
trade_stats = portfolio.get_trade_stats()

print(portfolio.total_equity())
print(portfolio.get_position_pct("AAPL"))
print(trade_stats["win_rate_pct"])
```


## Orchestrator

Run the full agent sequence for one symbol/bar:

```python
from agents import Orchestrator

orchestrator = Orchestrator(config_path="strategy.yaml")
decision = orchestrator.run_bar(
    symbol="AAPL",
    bar_date=snapshot.timestamp,
    market_snapshot=snapshot,
    macro_series=fred_series,
    earnings_history=earnings,
    fundamentals=fundamentals,
    portfolio=portfolio,
    symbol_sector="Technology",
    sector_by_symbol={"MSFT": "Technology"},
    atr_30d_average=atr_30d_average,
    earnings_in_days=fundamentals.get("earnings_in_days"),
)

print(decision.final_action)
print(decision.consensus_score)
print(decision.execution_order)
```

The orchestrator runs Macro Watcher, Analyst, Risk Manager, then Execution Agent
in order. It uses deterministic consensus: the Analyst supplies direction, Macro
sets the confidence context, Risk gates or reduces exposure, and Execution
describes the order. The decision path is rule-gated and deterministic.


## Backtest Methodology

The backtest uses next-bar execution to avoid lookahead bias: decisions are made
from bar `T`, while simulated fills occur at bar `T+1` open with configured
slippage and commission. Indicators are computed only from current and prior
bars.

Position sizing and mechanical exits intentionally use separate ATR distances.
The Execution Agent sizes entries with a `1.5 * ATR` stop-distance assumption,
while the deterministic Position Manager exits full stop-losses at `2.0 * ATR`.
That means the realized mechanical stop is `2.0 / 1.5 = 1.33x` the sizing risk
assumption, so the stop is about 33% looser than the sizing model. This is a
conservative anti-whipsaw choice; align both values if you want position sizing
and stop execution to use the exact same risk distance.

The default target allocation is `10%` of portfolio equity, while the Risk
Manager single-position hard limit is `15%`. This is intentional: the `10%`
target is the normal sizing level, and the `15%` limit is an outer guardrail for
drift, price appreciation, or abnormal sizing rather than a threshold expected to
bind on ordinary entries. Lower the hard limit or raise target sizing only if you
want the concentration veto to be part of normal trade selection.

Historical runs that opt into current yfinance fundamentals should treat those
fields cautiously because they are not point-in-time. The historical engine strips
fundamentals-derived `next_earnings_date` and `earnings_in_days` before building
Analyst or Risk Manager state. Earnings blackout timing must come from explicit
point-in-time earnings records, not current yfinance fundamentals.

## Running The Project

Historical replay can be run for one ticker with a single simulated portfolio:

```powershell
python backtesting\historical_replay.py --symbol AAPL --start 2022-01-01 --end 2022-12-31 --cash 100000 --sector Technology --progress-every 5
```

Historical replay also supports multiple tickers sharing the same cash balance and portfolio risk state:

```powershell
python backtesting\historical_replay.py --symbol MSFT,TSLA --start 2022-01-01 --end 2022-12-31 --cash 100000 --sector Technology --progress-every 5
```

Equivalent repeated-flag syntax is also supported:

```powershell
python backtesting\historical_replay.py --symbol MSFT --symbol TSLA --start 2022-01-01 --end 2022-12-31 --cash 100000 --sector Technology --progress-every 5
```

Use `--include-fundamentals` only when you intentionally want current yfinance fundamentals included. For strict historical replay, leave it off because yfinance fundamentals are not guaranteed to be point-in-time historical data.

Run fast unit tests with:

```powershell
pytest tests\unit -q
```

Run a single unit test file with:

```powershell
pytest tests\unit\test_backtest_engine_unit.py -q
```

Live integration tests are gated so they do not spend API calls by accident. Enable only the tests you intend to run in `.env`, then call pytest manually:

```powershell
pytest tests\integration\test_data_sources_live.py -v
pytest tests\integration\test_analyst_live.py -v
pytest tests\integration\test_pipeline_e2e.py -v
```

The usual gates are:

```bash
RUN_LIVE_DATA_TESTS=1
RUN_LIVE_LLM_TESTS=1
FRED_API_KEY=your_fred_key
```

Unit tests should not call yfinance, FRED, or an LLM. Integration tests may call external services and can take longer.
## Decision Logging

Record agent outputs, orchestrator decisions, and portfolio snapshots to SQLite:

```python
from decision_logging import DecisionLogger

logger = DecisionLogger()
logger.log_agent_output(
    bar_date="2024-01-15",
    ticker="AAPL",
    agent_name="analyst",
    output=analyst_signal,
    latency_ms=42.0,
)
logger.log_decision(
    bar_date="2024-01-15",
    ticker="AAPL",
    final_action="BUY",
    consensus_score=0.72,
    analyst_signal=analyst_signal,
    risk_decision=risk_decision,
    macro_regime=macro_regime,
    execution_order=execution_order,
    full_reasoning_chain={"steps": ["analyst BUY", "risk approved"]},
)
logger.log_portfolio(bar_date="2024-01-15", portfolio=portfolio)
```

The default decision log database is written to `data/cache/decisions.db`.
