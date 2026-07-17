from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_LOG_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "cache" / "logs" / "decisions.db"


class DecisionLogger:
    """SQLite flight recorder for agent outputs, decisions, and portfolio state."""

    def __init__(self, db_path: str | Path = DEFAULT_LOG_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    @contextmanager
    def _connection(self):
        conn = self.connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            self._migrate_decisions_reasoning_nullable(conn)
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    bar_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    latency_ms REAL
                );

                CREATE INDEX IF NOT EXISTS idx_agent_logs_lookup
                    ON agent_logs (agent_name, ticker, bar_date);

                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    bar_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    final_action TEXT NOT NULL,
                    weighted_score REAL,
                    analyst_signal TEXT,
                    risk_decision TEXT,
                    macro_regime TEXT,
                    execution_order TEXT,
                    full_reasoning_chain TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_decisions_lookup
                    ON decisions (ticker, bar_date, final_action);

                CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    bar_date TEXT NOT NULL,
                    cash REAL NOT NULL,
                    total_value REAL NOT NULL,
                    drawdown_pct REAL NOT NULL,
                    positions_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_portfolio_snapshots_bar_date
                    ON portfolio_snapshots (bar_date);

                CREATE TABLE IF NOT EXISTS agent_weight_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    bar_date TEXT NOT NULL,
                    weights_json TEXT NOT NULL,
                    accuracies_json TEXT,
                    update_reason TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_agent_weight_logs_bar_date
                    ON agent_weight_logs (bar_date);

                CREATE TABLE IF NOT EXISTS risk_audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    bar_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    analyst_signal TEXT NOT NULL,
                    approved INTEGER NOT NULL,
                    size_adjustment REAL NOT NULL,
                    veto_reason TEXT,
                    max_position_pct REAL NOT NULL,
                    max_drawdown_pct REAL NOT NULL,
                    max_sector_exposure_pct REAL NOT NULL,
                    max_volatility_ratio REAL NOT NULL,
                    earnings_blackout_days INTEGER NOT NULL,
                    current_position_pct REAL,
                    proposed_position_pct REAL,
                    post_trade_position_pct REAL,
                    current_sector_exposure_pct REAL,
                    post_trade_sector_exposure_pct REAL,
                    drawdown_pct REAL,
                    current_atr REAL,
                    atr_30d_average REAL,
                    volatility_ratio REAL,
                    earnings_in_days INTEGER,
                    breaches_json TEXT NOT NULL,
                    values_json TEXT NOT NULL,
                    thresholds_json TEXT NOT NULL,
                    positions_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_risk_audit_logs_lookup
                    ON risk_audit_logs (ticker, bar_date);

                CREATE TABLE IF NOT EXISTS run_metadata (
                    key TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    value_json TEXT NOT NULL
                );
                """
            )

    def _migrate_decisions_reasoning_nullable(
        self,
        conn: sqlite3.Connection,
    ) -> None:
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'decisions'"
        ).fetchone()
        if table_exists is None:
            return

        columns = {
            row["name"]: row for row in conn.execute("PRAGMA table_info(decisions)")
        }
        reasoning_column = columns.get("full_reasoning_chain")
        if reasoning_column is None or reasoning_column["notnull"] == 0:
            return

        conn.executescript(
            """
            ALTER TABLE decisions RENAME TO decisions_legacy;

            CREATE TABLE decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                bar_date TEXT NOT NULL,
                ticker TEXT NOT NULL,
                final_action TEXT NOT NULL,
                weighted_score REAL,
                analyst_signal TEXT,
                risk_decision TEXT,
                macro_regime TEXT,
                execution_order TEXT,
                full_reasoning_chain TEXT
            );

            INSERT INTO decisions (
                id, timestamp, bar_date, ticker, final_action, weighted_score,
                analyst_signal, risk_decision, macro_regime, execution_order,
                full_reasoning_chain
            )
            SELECT
                id, timestamp, bar_date, ticker, final_action, weighted_score,
                analyst_signal, risk_decision, macro_regime, execution_order,
                full_reasoning_chain
            FROM decisions_legacy;

            DROP TABLE decisions_legacy;
            """
        )

    def log_agent_output(
        self,
        bar_date: str | date | datetime,
        ticker: str,
        agent_name: str,
        output: Any,
        latency_ms: float | None = None,
        timestamp: datetime | None = None,
    ) -> int:
        """Persist one agent's raw output for one ticker/bar."""
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO agent_logs (
                    timestamp, bar_date, ticker, agent_name, output_json, latency_ms
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    _timestamp_key(timestamp),
                    _date_key(bar_date),
                    _normalize_ticker(ticker),
                    _normalize_name(agent_name),
                    _to_json(output),
                    _nullable_float(latency_ms),
                ),
            )
            return int(cursor.lastrowid)

    def log_decision(
        self,
        bar_date: str | date | datetime,
        ticker: str,
        final_action: str,
        weighted_score: float | None = None,
        analyst_signal: Any = None,
        risk_decision: Any = None,
        macro_regime: Any = None,
        execution_order: Any = None,
        full_reasoning_chain: Any = None,
        timestamp: datetime | None = None,
    ) -> int:
        """Persist the orchestrator's final decision for one ticker/bar."""
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO decisions (
                    timestamp, bar_date, ticker, final_action, weighted_score,
                    analyst_signal, risk_decision, macro_regime, execution_order,
                    full_reasoning_chain
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _timestamp_key(timestamp),
                    _date_key(bar_date),
                    _normalize_ticker(ticker),
                    _normalize_action(final_action),
                    _nullable_float(weighted_score),
                    _optional_json(analyst_signal),
                    _optional_json(risk_decision),
                    _optional_json(macro_regime),
                    _optional_json(execution_order),
                    _optional_json(full_reasoning_chain),
                ),
            )
            return int(cursor.lastrowid)

    def log_agent_weights(
        self,
        bar_date: str | date | datetime,
        weights: Any,
        accuracies: Any = None,
        update_reason: str | None = None,
        timestamp: datetime | None = None,
    ) -> int:
        """Persist orchestrator agent-weight evolution."""
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO agent_weight_logs (
                    timestamp, bar_date, weights_json, accuracies_json, update_reason
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    _timestamp_key(timestamp),
                    _date_key(bar_date),
                    _to_json(weights),
                    _optional_json(accuracies),
                    update_reason,
                ),
            )
            return int(cursor.lastrowid)

    def log_metadata(
        self,
        key: str,
        value: Any,
        timestamp: datetime | None = None,
    ) -> str:
        """Persist one run-level metadata record, replacing older value."""
        normalized_key = _normalize_name(key)
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO run_metadata (key, timestamp, value_json)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    timestamp = excluded.timestamp,
                    value_json = excluded.value_json
                """,
                (normalized_key, _timestamp_key(timestamp), _to_json(value)),
            )
        return normalized_key


    def log_risk_audit(
        self,
        bar_date: str | date | datetime,
        ticker: str,
        audit: Mapping[str, Any],
        timestamp: datetime | None = None,
    ) -> int:
        """Persist Risk Manager thresholds and observed values for one ticker/bar."""
        thresholds = _loads_mapping(audit.get("thresholds"))
        values = _loads_mapping(audit.get("values"))
        decision = _loads_mapping(audit.get("decision"))
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO risk_audit_logs (
                    timestamp, bar_date, ticker, analyst_signal, approved,
                    size_adjustment, veto_reason, max_position_pct,
                    max_drawdown_pct, max_sector_exposure_pct, max_volatility_ratio,
                    earnings_blackout_days, current_position_pct, proposed_position_pct,
                    post_trade_position_pct, current_sector_exposure_pct,
                    post_trade_sector_exposure_pct, drawdown_pct, current_atr,
                    atr_30d_average, volatility_ratio, earnings_in_days,
                    breaches_json, values_json, thresholds_json, positions_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _timestamp_key(timestamp),
                    _date_key(bar_date),
                    _normalize_ticker(ticker),
                    str(audit.get("analyst_signal") or "UNKNOWN"),
                    1 if bool(decision.get("approved")) else 0,
                    float(decision.get("size_adjustment") or 0.0),
                    decision.get("veto_reason"),
                    float(thresholds.get("max_position_pct")),
                    float(thresholds.get("max_drawdown_pct")),
                    float(thresholds.get("max_sector_exposure_pct")),
                    float(thresholds.get("max_volatility_ratio")),
                    int(thresholds.get("earnings_blackout_days")),
                    _nullable_float(values.get("current_position_pct")),
                    _nullable_float(values.get("proposed_position_pct")),
                    _nullable_float(values.get("post_trade_position_pct")),
                    _nullable_float(values.get("current_sector_exposure_pct")),
                    _nullable_float(values.get("post_trade_sector_exposure_pct")),
                    _nullable_float(values.get("drawdown_pct")),
                    _nullable_float(values.get("current_atr")),
                    _nullable_float(values.get("atr_30d_average")),
                    _nullable_float(values.get("volatility_ratio")),
                    _nullable_int(values.get("earnings_in_days")),
                    _to_json(audit.get("breaches") or {}),
                    _to_json(values),
                    _to_json(thresholds),
                    _to_json(audit.get("positions") or []),
                ),
            )
            return int(cursor.lastrowid)

    def log_portfolio_snapshot(
        self,
        bar_date: str | date | datetime,
        cash: float,
        total_value: float,
        drawdown_pct: float,
        positions: Any,
        timestamp: datetime | None = None,
    ) -> int:
        """Persist a portfolio snapshot after a bar."""
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO portfolio_snapshots (
                    timestamp, bar_date, cash, total_value, drawdown_pct,
                    positions_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    _timestamp_key(timestamp),
                    _date_key(bar_date),
                    float(cash),
                    float(total_value),
                    float(drawdown_pct),
                    _to_json(positions),
                ),
            )
            return int(cursor.lastrowid)

    def log_portfolio(self, bar_date: str | date | datetime, portfolio: Any) -> int:
        """Persist a snapshot from a Portfolio-like object."""
        positions = {
            symbol: {
                "quantity": position.quantity,
                "avg_cost": position.avg_cost,
                "last_price": position.last_price,
                "market_value": position.market_value(),
                "unrealized_pnl": position.unrealized_pnl(),
            }
            for symbol, position in portfolio.positions.items()
        }
        return self.log_portfolio_snapshot(
            bar_date=bar_date,
            cash=float(portfolio.get_cash()),
            total_value=float(portfolio.get_total_value()),
            drawdown_pct=float(portfolio.get_drawdown()),
            positions=positions,
        )

    def get_agent_logs(
        self,
        ticker: str | None = None,
        agent_name: str | None = None,
        start: str | date | datetime | None = None,
        end: str | date | datetime | None = None,
    ) -> pd.DataFrame:
        return self._read_table(
            "agent_logs",
            ticker=ticker,
            agent_name=agent_name,
            start=start,
            end=end,
        )

    def get_decisions(
        self,
        ticker: str | None = None,
        start: str | date | datetime | None = None,
        end: str | date | datetime | None = None,
    ) -> pd.DataFrame:
        return self._read_table("decisions", ticker=ticker, start=start, end=end)

    def get_risk_audit_logs(
        self,
        ticker: str | None = None,
        start: str | date | datetime | None = None,
        end: str | date | datetime | None = None,
    ) -> pd.DataFrame:
        return self._read_table("risk_audit_logs", ticker=ticker, start=start, end=end)

    def get_agent_weights(
        self,
        start: str | date | datetime | None = None,
        end: str | date | datetime | None = None,
    ) -> pd.DataFrame:
        return self._read_table("agent_weight_logs", start=start, end=end)

    def get_agent_weight_history(
        self,
        start: str | date | datetime | None = None,
        end: str | date | datetime | None = None,
    ) -> pd.DataFrame:
        """Return weight evolution in chart-friendly wide format."""
        raw = self.get_agent_weights(start=start, end=end)
        if raw.empty:
            return pd.DataFrame(columns=["bar_date", "timestamp", "update_reason"])

        rows: list[dict[str, Any]] = []
        for _, row in raw.iterrows():
            weights = _loads_json_object(row.get("weights_json"))
            accuracies = _loads_json_object(row.get("accuracies_json"))
            parsed: dict[str, Any] = {
                "bar_date": row["bar_date"],
                "timestamp": row["timestamp"],
                "update_reason": row.get("update_reason"),
            }
            for agent_name, value in weights.items():
                parsed[f"{agent_name}_weight"] = value
            for agent_name, value in accuracies.items():
                parsed[f"{agent_name}_accuracy"] = value
            rows.append(parsed)
        return pd.DataFrame(rows).sort_values(["bar_date", "timestamp"])

    def export_agent_weight_history_csv(
        self,
        output_path: str | Path,
        start: str | date | datetime | None = None,
        end: str | date | datetime | None = None,
    ) -> Path:
        """Write weight evolution data for plotting/reporting."""
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        self.get_agent_weight_history(start=start, end=end).to_csv(output, index=False)
        return output

    def get_portfolio_snapshots(
        self,
        start: str | date | datetime | None = None,
        end: str | date | datetime | None = None,
    ) -> pd.DataFrame:
        return self._read_table("portfolio_snapshots", start=start, end=end)

    def get_metadata(self) -> pd.DataFrame:
        with self._connection() as conn:
            return pd.read_sql_query(
                "SELECT * FROM run_metadata ORDER BY key",
                conn,
            )

    def _read_table(
        self,
        table: str,
        ticker: str | None = None,
        agent_name: str | None = None,
        start: str | date | datetime | None = None,
        end: str | date | datetime | None = None,
    ) -> pd.DataFrame:
        query = [f"SELECT * FROM {table} WHERE 1 = 1"]
        params: list[Any] = []

        if ticker is not None:
            query.append("AND ticker = ?")
            params.append(_normalize_ticker(ticker))
        if agent_name is not None:
            query.append("AND agent_name = ?")
            params.append(_normalize_name(agent_name))
        if start is not None:
            query.append("AND bar_date >= ?")
            params.append(_date_key(start))
        if end is not None:
            query.append("AND bar_date <= ?")
            params.append(_date_key(end))

        query.append("ORDER BY bar_date, id")
        with self._connection() as conn:
            return pd.read_sql_query(" ".join(query), conn, params=params)





def _loads_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return {}

def _loads_json_object(raw: Any) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    try:
        loaded = json.loads(str(raw))
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}

def _to_json(value: Any) -> str:
    return json.dumps(_to_jsonable(value), sort_keys=True, separators=(",", ":"))


def _optional_json(value: Any) -> str | None:
    if value is None:
        return None
    return _to_json(value)


def _to_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if is_dataclass(value):
        return _to_jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def _timestamp_key(value: datetime | None) -> str:
    timestamp = value or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.isoformat()


def _date_key(value: str | date | datetime) -> str:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError(f"Invalid bar_date: {value!r}.")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp.date().isoformat()


def _normalize_ticker(ticker: str) -> str:
    normalized = str(ticker).strip().upper()
    if not normalized:
        raise ValueError("ticker cannot be empty.")
    return normalized


def _normalize_name(name: str) -> str:
    normalized = str(name).strip()
    if not normalized:
        raise ValueError("name cannot be empty.")
    return normalized


def _normalize_action(action: str) -> str:
    normalized = str(action).strip().upper()
    if not normalized:
        raise ValueError("final_action cannot be empty.")
    return normalized


def _nullable_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _nullable_float(value: float | None) -> float | None:
    if value is None:
        return None
    return float(value)

