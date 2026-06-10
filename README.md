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
