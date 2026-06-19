# AlgoTrade

## Multi-Agent LLM Trader
AlgoTrade is a multi-agent trader which uses agents to collaborate, debate, and execute simulated trades under a shared market environment. Each agent has a defined role, a scoped tool set, and communicates through a structured message-passing protocol before any trade decision is committed.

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
git clone https://github.com/yourusername/alphaswarm.git
cd alphaswarm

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

## Portfolio Tracking

Track cash, positions, PnL, exposure, drawdown, trades, and equity curve:

```python
from portfolio import Portfolio

portfolio = Portfolio(starting_cash=100_000)
portfolio.buy("AAPL", quantity=10, price=180.0)
portfolio.update_market_prices({"AAPL": 185.0})
portfolio.sell("AAPL", quantity=5, price=190.0)

print(portfolio.total_equity)
print(portfolio.get_portfolio_exposure())
```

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
    weighted_score=0.72,
    analyst_signal=analyst_signal,
    risk_decision=risk_decision,
    macro_regime=macro_regime,
    execution_order=execution_order,
    full_reasoning_chain={"steps": ["analyst BUY", "risk approved"]},
)
logger.log_portfolio(bar_date="2024-01-15", portfolio=portfolio)
```

The default decision log database is written to `data/cache/decisions.db`.
