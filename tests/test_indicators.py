from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from agent_schema import MarketSnapshot
from analysis import compute_market_snapshot, compute_market_snapshots


class IndicatorComputationTests(unittest.TestCase):
    def test_returns_one_typed_snapshot_per_fully_warmed_bar(self) -> None:
        frame = _ohlcv_frame(60)

        snapshots = compute_market_snapshots("aapl", frame)

        self.assertEqual(len(snapshots), 11)
        self.assertTrue(all(isinstance(item, MarketSnapshot) for item in snapshots))
        self.assertEqual(snapshots[0].timestamp, frame.index[49].to_pydatetime())
        self.assertEqual(snapshots[-1], compute_market_snapshot("AAPL", frame))
        self.assertEqual(snapshots[-1].symbol, "AAPL")

    def test_secondary_signals_and_returns_are_computed(self) -> None:
        frame = _ohlcv_frame(60)
        snapshot = compute_market_snapshot("AAPL", frame)
        expected_volume_ratio = (
            frame["volume"].iloc[-1] / frame["volume"].tail(20).mean()
        )

        self.assertAlmostEqual(
            snapshot.indicators.volume_ratio,
            expected_volume_ratio,
        )
        self.assertTrue(math.isfinite(snapshot.indicators.bb_pct))
        self.assertAlmostEqual(
            snapshot.return_1d,
            frame["close"].pct_change(fill_method=None).iloc[-1],
        )
        self.assertAlmostEqual(
            snapshot.return_5d,
            frame["close"].pct_change(5, fill_method=None).iloc[-1],
        )

    def test_rolling_nan_and_zero_width_cases_do_not_reach_snapshots(self) -> None:
        index = pd.bdate_range("2024-01-01", periods=60)
        close = pd.Series(100.0, index=index)
        frame = pd.DataFrame(
            {
                "open": close,
                "high": close + 1,
                "low": close - 1,
                "close": close,
                "volume": 1_000_000.0,
            },
            index=index,
        )

        snapshots = compute_market_snapshots("FLAT", frame)

        self.assertEqual(len(snapshots), 11)
        for snapshot in snapshots:
            values = snapshot.indicators.model_dump().values()
            self.assertTrue(all(math.isfinite(value) for value in values))
            self.assertEqual(snapshot.indicators.rsi_14, 50.0)
            self.assertEqual(snapshot.indicators.bb_pct, 0.5)
            self.assertEqual(snapshot.indicators.volume_ratio, 1.0)
            self.assertEqual(snapshot.return_1d, 0.0)
            self.assertEqual(snapshot.return_5d, 0.0)


def _ohlcv_frame(length: int) -> pd.DataFrame:
    index = pd.bdate_range("2024-01-01", periods=length)
    close = pd.Series(
        100 + np.linspace(0, 15, length) + np.sin(np.arange(length) / 3),
        index=index,
    )
    return pd.DataFrame(
        {
            "open": close - 0.4,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "adj_close": close,
            "volume": np.linspace(1_000_000, 1_300_000, length),
        },
        index=index,
    )


if __name__ == "__main__":
    unittest.main()
