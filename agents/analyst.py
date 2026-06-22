from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

import pandas as pd
from pydantic import BaseModel

from agent_schema import (
    AnalystEvidence,
    AnalystSignal,
    MacroRegime,
    MarketSnapshot,
)
from analysis import compute_market_snapshot
from data.yfinance_fetcher import fetch_earnings, fetch_fundamentals

from .base_agent import BaseAgent
from .prompts import ANALYST_SYSTEM_PROMPT


class AnalystAgent(BaseAgent[AnalystSignal]):
    """Hybrid technical and fundamental analyst with typed model output."""

    def __init__(
        self,
        model: str | None = None,
        client: Any | None = None,
        earnings_limit: int = 8,
    ) -> None:
        if earnings_limit < 1:
            raise ValueError("earnings_limit must be at least 1.")
        super().__init__(
            output_model=AnalystSignal,
            system_prompt=ANALYST_SYSTEM_PROMPT,
            model=model,
            client=client,
        )
        self.earnings_limit = earnings_limit

    def analyze(
        self,
        market_snapshot: MarketSnapshot,
        earnings_history: pd.DataFrame,
        fundamentals: Mapping[str, Any],
        macro_regime: MacroRegime,
    ) -> AnalystSignal:
        """Analyze already-assembled market, company, and macro inputs."""
        context = self.build_context(
            market_snapshot,
            earnings_history,
            fundamentals,
            macro_regime,
        )
        signal = self.run(context)
        return self._apply_macro_confidence_gate(signal, macro_regime)

    def _apply_macro_confidence_gate(
        self,
        signal: AnalystSignal,
        macro_regime: MacroRegime,
    ) -> AnalystSignal:
        threshold = macro_regime.analyst_buy_threshold
        if signal.signal != "BUY" or signal.confidence >= threshold:
            return signal

        evidence = list(signal.supporting_evidence)
        evidence.append(
            AnalystEvidence(
                category="macro",
                observation=(
                    f"Analyst confidence {signal.confidence:.2f} is below the "
                    f"macro BUY threshold {threshold:.2f}."
                ),
                implication="The BUY is downgraded to HOLD.",
            )
        )
        return signal.model_copy(
            update={
                "signal": "HOLD",
                "thesis": (
                    f"Macro confidence gate blocked BUY: {signal.thesis}"
                ),
                "supporting_evidence": evidence,
            }
        )

    def analyze_symbol(
        self,
        symbol: str,
        ohlcv: pd.DataFrame,
        macro_regime: MacroRegime,
        earnings_history: pd.DataFrame | None = None,
        fundamentals: Mapping[str, Any] | None = None,
    ) -> AnalystSignal:
        """Compute/fetch inputs for live analysis, not historical backtests.

        Historical backtests should call analyze() with point-in-time data to avoid
        lookahead bias from current Yahoo fundamentals.
        """
        snapshot = compute_market_snapshot(symbol, ohlcv)
        if earnings_history is None:
            earnings_history = fetch_earnings(snapshot.symbol)
        if fundamentals is None:
            fundamentals = fetch_fundamentals(snapshot.symbol)
        return self.analyze(
            snapshot,
            earnings_history,
            fundamentals,
            macro_regime,
        )

    def build_context(
        self,
        market_snapshot: MarketSnapshot,
        earnings_history: pd.DataFrame,
        fundamentals: Mapping[str, Any],
        macro_regime: MacroRegime,
    ) -> str:
        """Build a deterministic, JSON context for the model."""
        if not isinstance(earnings_history, pd.DataFrame):
            raise TypeError("earnings_history must be a pandas DataFrame.")
        if not isinstance(fundamentals, Mapping):
            raise TypeError("fundamentals must be a mapping.")

        payload = {
            "task": (
                "Evaluate the instrument as of the market snapshot timestamp and "
                "return an AnalystSignal."
            ),
            "market_snapshot": market_snapshot.model_dump(mode="json"),
            "earnings_history": _earnings_records(
                earnings_history,
                self.earnings_limit,
            ),
            "fundamentals": dict(fundamentals),
            "macro_regime": macro_regime.model_dump(mode="json"),
        }
        return json.dumps(
            _to_jsonable(payload),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )


def _earnings_records(frame: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    if frame.empty:
        return []

    records: list[dict[str, Any]] = []
    for reported_at, row in frame.sort_index().tail(limit).iterrows():
        record = {"reported_at": reported_at}
        record.update(row.to_dict())
        records.append(record)
    return records


def _to_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, BaseModel):
        return _to_jsonable(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    missing = pd.isna(value)
    if isinstance(missing, bool) and missing:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        return _to_jsonable(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value
