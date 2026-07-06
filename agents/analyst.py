from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd
from agent_schema import (
    AnalystEvidence,
    AnalystSignal,
    MacroRegime,
    MarketSnapshot,
)
from analysis import compute_market_snapshot
from data.sqlite_cache import SQLiteCache
from data.yfinance_fetcher import fetch_earnings, get_fundamentals_cached

from .base_agent import BaseAgent
from .context import dumps_context
from .prompts import ANALYST_SYSTEM_PROMPT


@dataclass(frozen=True)
class OpenPositionContext:
    """The Analyst's prior call for a currently open position."""

    entry_date: str
    entry_price: float
    original_thesis: str
    original_catalyst: str
    invalidation_condition: str
    days_held: int


class AnalystAgent(BaseAgent[AnalystSignal]):
    """Hybrid technical and fundamental analyst with typed model output."""

    def __init__(
        self,
        client: Any | None = None,
        earnings_limit: int = 8,
    ) -> None:
        if earnings_limit < 1:
            raise ValueError("earnings_limit must be at least 1.")
        super().__init__(
            output_model=AnalystSignal,
            system_prompt=ANALYST_SYSTEM_PROMPT,
            client=client,
        )
        self.earnings_limit = earnings_limit

    def analyze(
        self,
        market_snapshot: MarketSnapshot,
        earnings_history: pd.DataFrame,
        fundamentals: Mapping[str, Any],
        macro_regime: MacroRegime,
        open_position: OpenPositionContext | None = None,
    ) -> AnalystSignal:
        """Analyze already-assembled market, company, and macro inputs."""
        context = self.build_context(
            market_snapshot,
            earnings_history,
            fundamentals,
            macro_regime,
            open_position,
        )
        signal = self.run(context)
        return self._apply_macro_confidence_gate(signal, macro_regime)

    def _apply_macro_confidence_gate(
        self,
        signal: AnalystSignal,
        macro_regime: MacroRegime,
    ) -> AnalystSignal:
        threshold = macro_regime.analyst_buy_threshold
        if signal.signal != "BUY" or signal.confidence > threshold:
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
        cache: SQLiteCache | None = None,
        open_position: OpenPositionContext | None = None,
    ) -> AnalystSignal:
        """Compute/fetch inputs for live analysis, not historical backtests.

        Historical backtests should call analyze() with point-in-time data to avoid
        lookahead bias from current Yahoo fundamentals.
        """
        snapshot = compute_market_snapshot(symbol, ohlcv)
        if earnings_history is None:
            earnings_history = fetch_earnings(snapshot.symbol)
        if fundamentals is None:
            fundamentals = get_fundamentals_cached(snapshot.symbol, cache=cache)
        return self.analyze(
            snapshot,
            earnings_history,
            fundamentals,
            macro_regime,
            open_position,
        )

    def build_context(
        self,
        market_snapshot: MarketSnapshot,
        earnings_history: pd.DataFrame,
        fundamentals: Mapping[str, Any],
        macro_regime: MacroRegime,
        open_position: OpenPositionContext | None = None,
    ) -> str:
        """Build a deterministic, JSON context for the model."""
        if not isinstance(earnings_history, pd.DataFrame):
            raise TypeError("earnings_history must be a pandas DataFrame.")
        if not isinstance(fundamentals, Mapping):
            raise TypeError("fundamentals must be a mapping.")

        payload = {
            "task": (
                "Evaluate the instrument as of the market snapshot timestamp and "
                "return an AnalystSignal. If open_position is not null, you "
                "currently hold this position; test the original thesis, catalyst, "
                "and invalidation condition before forming a fresh entry view."
            ),
            "market_snapshot": market_snapshot.model_dump(mode="json", exclude_none=True),
            "earnings_history": _earnings_records(
                earnings_history,
                self.earnings_limit,
            ),
            "fundamentals": dict(fundamentals),
            "macro_regime": macro_regime.model_dump(mode="json", exclude_none=True),
            "open_position": (
                asdict(open_position) if open_position is not None else None
            ),
        }
        return dumps_context(payload)


def _earnings_records(frame: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    if frame.empty:
        return []

    records: list[dict[str, Any]] = []
    for reported_at, row in frame.sort_index().tail(limit).iterrows():
        record = {"reported_at": reported_at}
        record.update(row.to_dict())
        records.append(record)
    return records

