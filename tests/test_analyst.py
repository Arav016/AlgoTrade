from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from agent_schema import AnalystSignal, MacroRegime
from agents import AnalystAgent


class _FakeResponses:
    def __init__(self) -> None:
        self.request: dict | None = None

    def parse(self, **kwargs):
        self.request = kwargs
        return SimpleNamespace(
            output_parsed={
                "signal": "HOLD",
                "confidence": 0.64,
                "thesis": "Trend and macro context conflict.",
                "catalyst": "A confirmed earnings beat.",
                "invalidation_condition": "Price closes below the 50-day EMA.",
                "target_price": None,
                "timeframe_days": 30,
                "supporting_evidence": [
                    {
                        "category": "technical",
                        "observation": "Price is above the 50-day EMA.",
                        "implication": "The trend is constructive.",
                    },
                    {
                        "category": "macro",
                        "observation": "The regime is RISK_OFF.",
                        "implication": "A long entry needs stronger confirmation.",
                    },
                ],
            }
        )


class _FakeClient:
    def __init__(self) -> None:
        self.responses = _FakeResponses()


class AnalystAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        index = pd.bdate_range("2024-01-01", periods=60)
        close = pd.Series(np.linspace(100, 115, 60), index=index)
        self.ohlcv = pd.DataFrame(
            {
                "open": close - 0.5,
                "high": close + 1,
                "low": close - 1,
                "close": close,
                "adj_close": close,
                "volume": np.linspace(1_000_000, 1_200_000, 60),
            },
            index=index,
        )
        self.earnings = pd.DataFrame(
            {
                "eps_estimate": [1.0, 1.1],
                "eps_actual": [1.05, pd.NA],
                "surprise_pct": [5.0, np.nan],
            },
            index=pd.to_datetime(["2023-10-20", "2024-01-20"]),
        )
        self.macro = MacroRegime(
            regime="RISK_OFF",
            confidence=0.8,
            reasoning="Tight financial conditions.",
            sectors_to_favor=["utilities"],
            sectors_to_avoid=["technology"],
        )

    def test_analyze_symbol_builds_context_and_returns_typed_signal(self) -> None:
        client = _FakeClient()
        agent = AnalystAgent(client=client, model="test-model")

        signal = agent.analyze_symbol(
            "aapl",
            self.ohlcv,
            self.macro,
            earnings_history=self.earnings,
            fundamentals={"pe_ratio": 28.0, "earnings_in_days": 3},
        )

        self.assertIsInstance(signal, AnalystSignal)
        self.assertEqual(signal.signal, "HOLD")
        self.assertIsNotNone(agent.last_latency_ms)
        assert client.responses.request is not None
        self.assertIs(client.responses.request["text_format"], AnalystSignal)
        context = json.loads(client.responses.request["input"][1]["content"])
        self.assertEqual(context["market_snapshot"]["symbol"], "AAPL")
        self.assertEqual(context["macro_regime"]["regime"], "RISK_OFF")
        self.assertIsNone(context["earnings_history"][-1]["eps_actual"])

    def test_earnings_limit_rejects_non_positive_values(self) -> None:
        with self.assertRaises(ValueError):
            AnalystAgent(client=_FakeClient(), earnings_limit=0)


if __name__ == "__main__":
    unittest.main()
